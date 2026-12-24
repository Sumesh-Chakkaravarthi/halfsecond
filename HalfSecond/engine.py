"""HalfSecond. CPU benchmark for single-window acquisition, with separate evaluator.
Only the degraded-view features enter inference. No microphone or network access.
"""
from __future__ import annotations
import argparse
import json
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.special import softmax
from scipy.signal import resample_poly
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from threadpoolctl import threadpool_limits

SR, SIZE = 8000, 4000  # fixed 500 ms budget in the controlled task


@dataclass
class Observed:
    probs: np.ndarray     # [calls, 6, 10] recognizer output on received digits
    lost: np.ndarray      # [calls, 6] fraction of each window missing
    center: np.ndarray    # [calls, 6] fraction of central 200 ms missing


@dataclass
class Hidden:
    reference: np.ndarray    # [calls, 6] human digit labels
    original_pred: np.ndarray  # same frozen recognizer on sender windows


def simulated(n, rng):
    """Scores only. Toy relationships are assumed and have no empirical force."""
    y = rng.integers(10, size=(n, 6))
    # Some difficult source material remains difficult even after retransmission.
    margin = rng.normal(3.95, 1.45, size=(n, 6, 1))
    z = rng.normal(size=(n, 6, 10)) + np.eye(10)[y] * margin
    lost = rng.uniform(.08, .86, (n, 6)) * (rng.random((n, 6)) < .48)
    center = np.minimum(lost * rng.uniform(.3, 2, lost.shape), 1.)
    rate = (.56 * lost + .44 * center)[..., None]
    degraded = (1 - rate) * z + rate * rng.normal(0, 2.6, z.shape)
    return Observed(softmax(degraded, axis=-1), lost, center), Hidden(y, z.argmax(-1))


def read_digit(path):
    rate, x = wavfile.read(path)
    if rate != SR or x.ndim != 1 or not len(x):
        raise ValueError(f'Expected nonempty 8 kHz mono WAV: {path}')
    x = x.astype(np.float32)
    x -= x.mean()
    compressed = len(x) > SIZE
    if compressed:
        # A toy alignment convention. No clipping of the last phoneme.
        x = resample_poly(x, SIZE, len(x))[:SIZE]
    x /= max(float(np.abs(x).max()), 1.e-6)
    pad = SIZE - len(x)
    return np.pad(x, (pad // 2, pad - pad // 2)), int(compressed)


def load_fsdd(directory):
    """Group by speaker before any corruption or code construction."""
    groups, digest, squeezed = {}, hashlib.sha256(), 0
    for p in sorted(Path(directory).glob('*.wav')):
        digit, speaker, ix = p.stem.split('_')
        if not (len(digit) == 1 and digit.isdigit() and ix.isdigit()):
            raise ValueError(p)
        x, short = read_digit(p)
        groups.setdefault(speaker, []).append((x, int(digit)))
        squeezed += short
        digest.update(p.name.encode())
        digest.update(p.read_bytes())
    if len(groups) != 6 or any(len(g) != 500 for g in groups.values()):
        raise ValueError('Expected exactly 6 speakers × 500 WAV files in recordings/.')
    data = {}
    for key, items in groups.items():
        xx, yy = zip(*items)
        if not np.array_equal(np.bincount(yy, minlength=10), np.full(10, 50)):
            raise ValueError('Expected 50 examples per digit per speaker')
        data[key] = np.stack(xx), np.array(yy)
    return data, dict(corpus_sha256=digest.hexdigest(), compressed_to_fit=squeezed)


def split_roles(keys, fold):
    if len(keys) != 6 or not 0 <= fold < 6:
        raise ValueError('Choose fold 0 through 5 for a six-speaker corpus')
    k = sorted(keys)
    k = k[fold:] + k[:fold]
    return dict(asr=k[:2], policy=k[2:4], dev=k[4:5], test=k[5:])


def spectra(x):
    """Log-power buckets at five temporal positions. No fitted normalization."""
    frames = np.lib.stride_tricks.sliding_window_view(x, 240, axis=-1)[:, ::100]
    power = abs(np.fft.rfft(frames * np.hanning(240), axis=-1)[..., 1:])**2
    bands = np.log1p(power.reshape(len(x), len(frames[0]), 24, 5).mean(-1))
    return np.hstack([a.mean(1) for a in np.array_split(bands, 5, axis=1)] +
                     [bands.std(1), bands.max(1)]).astype(np.float32)


def channel(x, rng):
    """One contiguous zeroed burst per affected digit, aligned to 20 ms.
    A controlled stress test, not a simulation of Opus packet-loss concealment.
    """
    n = len(x)
    length = rng.integers(2, 19, size=n) * (rng.random(n) < .48)
    start = rng.integers(0, 26 - length)
    frame = np.arange(25)
    mask = (frame >= start[:, None]) & (frame < (start + length)[:, None])
    return (np.where(np.repeat(mask, 160, axis=1), 0., x),
            mask.mean(1), mask[:, 7:17].mean(1))


def train_recognizer(data, names, rng, seed):
    x, y = (np.concatenate(a) for a in zip(*(data[k] for k in names)))
    # Only the ASR speakers are used to fit this model.
    augmented = [x] + [channel(x, rng)[0] for _ in range(2)]
    return ExtraTreesClassifier(n_estimators=140, random_state=seed, n_jobs=1).fit(
        np.vstack([spectra(a) for a in augmented]), np.tile(y, len(augmented)))


def from_recordings(data, names, decoder, n, rng):
    parts = []
    for name in names:
        x, y = data[name]
        pred = decoder.predict(spectra(x))
        # Sample six digits from one speaker per example, with replacement.
        # The same recordings recur within this speaker. No cross-split reuse.
        pick = rng.integers(len(x), size=(n, 6))
        flat = pick.ravel()
        probs, loss, center = [], [], []
        for ids in np.array_split(flat, max(1, int(np.ceil(len(flat) / 400)))):
            damaged, a, b = channel(x[ids], rng)
            probs.append(decoder.predict_proba(spectra(damaged)))
            loss.append(a)
            center.append(b)
        parts.append((np.concatenate(probs).reshape(n, 6, 10),
                      np.concatenate(loss).reshape(n, 6), np.concatenate(center).reshape(n, 6),
                      y[pick], pred[pick]))
    probs, loss, center, y, pred = [np.concatenate(p) for p in zip(*parts)]
    return Observed(probs, loss, center), Hidden(y, pred)


def fields(a):
    """Order and gate are two three-digit fields. Adjacent rows share a call."""
    return a.reshape((-1, 3) + a.shape[2:])


def features(view):
    # Only information available at the receiver at decision time.
    p = np.sort(fields(view.probs), axis=-1)
    conf = p[:, :, -1]
    gap = conf - p[:, :, -2]
    entropy = -(p * np.log(p.clip(1e-9))).sum(-1)
    lost, center = fields(view.lost), fields(view.center)
    local = np.stack([conf, gap, entropy, lost, center, (1-conf)*lost], axis=-1)
    # Was the rest of the requested code decipherable?
    left, right = np.roll(local, 1, 1), np.roll(local, 2, 1)
    return np.concatenate([local, np.minimum(left, right), np.maximum(left, right)], -1)


def labels(view, hidden):
    correct = fields(view.probs.argmax(-1) == hidden.reference)
    sender = fields(hidden.original_pred == hidden.reference)
    before = correct.all(1)
    after = correct[:, None, :]
    # Each digit is decoded independently here, so replacing one digit leaves
    # the other two unchanged. A contextual decoder must rerun the whole phrase.
    patched = np.where(np.eye(3, dtype=bool)[None], sender[:, None, :], after)
    delta = patched.all(2).astype(int) - before[:, None].astype(int)
    return before, delta, sender.all(1)


def train_policy(train, seed):
    obs, truth = train
    x = features(obs)
    delta = labels(obs, truth)[1]
    return ExtraTreesRegressor(n_estimators=96, min_samples_leaf=28,
        random_state=seed, n_jobs=1).fit(x.reshape(-1, x.shape[-1]), delta.ravel())


def scores(model, obs, rng):
    x = features(obs)
    pred = model.predict(x.reshape(-1, x.shape[-1])).reshape(-1, 3)
    lost = x[..., 3]
    # An intact digit cannot change under this deterministic decoder.
    pred = np.where(lost > 0, pred, 0.)
    return {'random': rng.random(lost.shape), 'largest_loss': lost,
            'least_confident': 1 - x[..., 0], 'loss_x_uncertainty': x[..., 5],
            'uncertain_damaged': np.where(lost > 0, 1 - x[..., 0], -1.),
            'learned': pred}


def select(s, threshold=None):
    best = s.argmax(1)
    if threshold is None:
        return best
    return np.where(s.max(1) > threshold, best, -1)


def evaluate(before, delta, choice):
    change = np.where(choice < 0, 0, delta[np.arange(len(before)), choice])
    return dict(exact_match=float((before + change).mean()),
                fixed=int((change == 1).sum()), broken=int((change == -1).sum()),
                requests=int((choice >= 0).sum()), fields=len(before),
                mean_extra_ms=float(500 * (choice >= 0).mean()))


def experiment(train, dev, test, seed, cost=.025):
    model = train_policy(train, seed)
    rng = np.random.default_rng(seed + 101)
    dev_s = scores(model, dev[0], rng)
    b, d, _ = labels(*dev)
    # Equal maximum one-window rule. Thresholds are chosen on validation only.
    thresholds = {}
    for key, score in dev_s.items():
        grid = np.unique(np.quantile(score.max(1), np.linspace(0, 1, 41)))
        def utility(t):
            m = evaluate(b, d, select(score, t))
            return m['exact_match'] - cost*m['requests']/len(b), t
        thresholds[key] = float(max([-2., *grid], key=utility))
    s = scores(model, test[0], rng)
    forced = {k: select(v) for k, v in s.items()}
    optional = {k: select(v, thresholds[k]) for k, v in s.items()}
    # Predictions are locked before opening the test labels.
    b, d, full = labels(*test)
    result = {'seed':seed, 'cost_per_request':cost, 'thresholds':thresholds,
              'before':float(b.mean()), 'all_three_original':float(full.mean()),
              'oracle_optional':float((b + np.maximum(0, d.max(1))).mean()),
              'forced':{k:evaluate(b,d,v) for k,v in forced.items()},
              'optional':{k:evaluate(b,d,v) for k,v in optional.items()}}
    return result, dict(before=b, delta=d, original=full, **{f'forced_{k}':v for k,v in forced.items()},
                        **{f'optional_{k}':v for k,v in optional.items()}, predicted_gain=s['learned'])


def run(directory=None, seed=42, n=600, fold=0):
    rng = np.random.default_rng(seed)
    if directory is None:
        train, dev, test = [simulated(m, rng) for m in [2*n, n, n]]
        meta = {'mode':'SIMULATED SCORES ONLY. No speech or real ASR evidence.'}
    else:
        data, meta = load_fsdd(directory)
        roles = split_roles(data, fold)
        decoder = train_recognizer(data, roles['asr'], rng, seed)
        train, dev, test = [from_recordings(data, roles[k], decoder, n, rng)
                             for k in ['policy','dev','test']]
        meta.update(mode='FSDD isolated digits, synthetic alignment and erasures', roles=roles, fold=fold)
    result, arrays = experiment(train, dev, test, seed)
    result.update(meta)
    obs, hidden = test
    arrays.update(received=fields(obs.probs.argmax(-1)), lost=fields(obs.lost),
                  sender_prediction=fields(hidden.original_pred), reference=fields(hidden.reference))
    return result, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recordings', type=Path, help='FSDD recordings directory')
    parser.add_argument('--fold', type=int, choices=range(6), default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n', type=int, default=600, help='calls per held-out speaker')
    parser.add_argument('--out', type=Path, default=Path('run'))
    a = parser.parse_args()
    if a.n < 50:
        parser.error('Use at least 50 calls')
    with threadpool_limits(limits=1):
        m, arrays = run(a.recordings, a.seed, a.n, a.fold)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/'metrics.json').write_text(json.dumps(m, indent=2)+'\n', encoding='utf-8')
    np.savez_compressed(a.out/'cases.npz', **arrays)
    print(m['mode'])
    print('Test fields', len(arrays['before']))
    print('Before', round(m['before'],4), 'Optional oracle',round(m['oracle_optional'],4))
    print('One mandatory 500 ms window per field')
    for k,v in m['forced'].items():
        print(f"{k:>22}   {v['exact_match']:.3f}    fixed {v['fixed']:>4}    harmed {v['broken']:>4}")


if __name__ == '__main__':
    main()
