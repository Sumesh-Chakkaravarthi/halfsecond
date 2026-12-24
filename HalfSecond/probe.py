"""Natural-speech development probe. Requires local 16 kHz mono PCM16 consented WAVs.
The oracle and ground truth belong to the offline evaluator only.
"""
import argparse
from pathlib import Path
import csv
import re
import json
from functools import lru_cache
import numpy as np
from scipy.io import wavfile

SR = 16000
ONE = 'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split()
TENS = 'zero ten twenty thirty forty fifty sixty seventy eighty ninety'.split()
VALUES = {w:i for i,w in enumerate(ONE)}
for i in range(2,10):
    VALUES[TENS[i]] = i*10
    for j in range(1,10):
        VALUES[TENS[i]+' '+ONE[j]] = 10*i+j
NUMBER = r'(?:[0-9]{1,2}|'+'|'.join(sorted(VALUES,key=len,reverse=True))+r')'
PATTERNS = [re.compile(r'\b('+NUMBER+r') boxes\b'),re.compile(r'\bgate ('+NUMBER+r')\b')]


def parse(transcript):
    """Restricted development grammar. An absent/ambiguous field counts as wrong."""
    s = ' '.join(re.sub('[^a-z0-9 ]',' ',transcript.lower()).split())
    out = []
    for pattern in PATTERNS:
        hits = pattern.findall(s)
        if len(hits) != 1:
            out.append(None)
        else:
            out.append(int(hits[0]) if hits[0].isdigit() else VALUES[hits[0]])
    return out


def erase(source, spans):
    z = source.copy()
    missing = np.zeros(len(source), dtype=bool)
    for start_ms,end_ms in spans:
        if not 0 <= start_ms < end_ms <= len(source)/16:
            raise ValueError('Burst lies outside the recording')
        lo, hi = int(start_ms*16), int(end_ms*16)
        missing[lo:hi] = True
        z[lo:hi] = 0.
    return z, missing


def sweep(source, spans, targets, decode, window_ms=500, step_ms=100):
    if len(source) < window_ms*16:
        raise ValueError('Clip is shorter than the replay budget')
    received, mask = erase(source,spans)
    width = window_ms*16
    last = len(source)-width
    starts = list(range(0,last+1,step_ms*16))
    if starts[-1] != last:
        starts.append(last)
    first = decode(received)
    full = decode(source)
    def exact(pair): return [int(t == p) for t,p in zip(targets,pair)]
    b = exact(first)
    rows = []
    for lo in starts:
        sl = slice(lo,lo+width)
        lost = int(mask[sl].sum())
        if lost:
            x = received.copy()
            x[sl] = source[sl]
            val = decode(x)
        else:
            val = first
        rows.append(dict(start_sample=lo, missing_samples=lost,
                         gain=[v-u for u,v in zip(b,exact(val))]))
    gains = np.array([r['gain'] for r in rows])
    return dict(first=b, original=exact(full), windows=rows,
                largest=(np.array(b)+gains[np.argmax([r['missing_samples'] for r in rows])]).tolist(),
                oracle=(np.array(b)+gains.max(0).clip(min=0)).tolist())


@lru_cache(maxsize=1)
def load_model(revision):
    import torch
    from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
    model_id = 'facebook/wav2vec2-base-960h'
    processor = Wav2Vec2Processor.from_pretrained(model_id,revision=revision)
    model = Wav2Vec2ForCTC.from_pretrained(model_id,revision=revision).eval()
    @torch.inference_mode()
    def decode(samples):
        x = processor(samples, sampling_rate=SR, return_tensors='pt').input_values
        tokens = model(x).logits.argmax(dim=-1)
        return parse(processor.batch_decode(tokens)[0])
    return decode,getattr(model.config,'_commit_hash',None) or revision


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('manifest',type=Path)
    cli.add_argument('--revision',default='main',help='Use a pinned model revision for comparisons')
    cli.add_argument('--out',type=Path,default=Path('probe-results.json'))
    args = cli.parse_args()
    cases = []
    with args.manifest.open(encoding='utf-8-sig',newline='') as f:
        records = list(csv.DictReader(f))
    if not records:
        cli.error('Supply at least one row')
    for row in records:
        path = args.manifest.parent/row['file']
        rate, x = wavfile.read(path)
        if rate != SR or x.ndim != 1 or x.dtype != np.int16:
            raise ValueError('Use 16 kHz mono PCM16 WAV')
        spans = [tuple(map(int,s.split('-'))) for s in row['loss_ms'].split('|') if s.strip()]
        source = x.astype(np.float32)/32768
        targets = [int(row[k]) for k in ('boxes','gate')]
        if not all(0 <= t <= 99 for t in targets):
            raise ValueError('This pilot grammar supports values 0 to 99')
        decode, revision = load_model(args.revision)
        entry = sweep(source, spans, targets, decode)
        cases.append(dict(id=row['id'],**entry))
    summary = {k:float(np.mean([r[k] for r in cases])) for k in ['first','original','largest','oracle']}
    result = dict(model_revision=revision, fields=['boxes','gate'], window_ms=500, step_ms=100,
                  summary=summary, cases=cases)
    args.out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print('Development only. Hindsight oracle includes skip. Fields =', 2*len(cases))
    print(summary)


if __name__=='__main__':main()
