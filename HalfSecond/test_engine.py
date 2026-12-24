import unittest
import numpy as np
from unittest.mock import patch
import engine as h


class TestPolicy(unittest.TestCase):
    def test_signed_outcomes(self):
        raw = np.array([[1, 2, 3, 4, 5, 6]])
        view = h.Observed(np.eye(10)[raw], np.ones_like(raw), np.ones_like(raw))
        hidden = h.Hidden(np.array([[1, 0, 3, 4, 5, 6]]), np.array([[1, 0, 3, 7, 5, 6]]))
        b, d, full = h.labels(view, hidden)
        np.testing.assert_array_equal(b, [False, True])
        np.testing.assert_array_equal(d, [[0, 1, 0], [-1, 0, 0]])
        np.testing.assert_array_equal(full, [True, False])
        self.assertEqual(h.evaluate(b, d, np.array([1,-1]))['exact_match'], 1.)
        self.assertEqual(h.evaluate(b, d, np.array([1,0]))['broken'], 1)

    def test_two_errors_can_be_irreparable(self):
        o = np.zeros((1,6), int)
        r = o.copy()
        r[0,:2] = 1
        b, d, full = h.labels(h.Observed(np.eye(10)[o], o, o), h.Hidden(r, r))
        self.assertTrue(full.all())
        self.assertTrue((d == 0).all())
        self.assertFalse(b[0])

    def test_features_ignore_hidden_and_other_field(self):
        obs, golden = h.simulated(12, np.random.default_rng(13))
        a = h.features(obs)
        golden.reference.fill(4)
        golden.original_pred.fill(6)
        np.testing.assert_array_equal(a,h.features(obs))
        obs.probs[:,3:] = 0.1
        np.testing.assert_array_equal(a[::2],h.features(obs)[::2])

    def test_no_loss_no_replay(self):
        obs, golden = h.simulated(9, np.random.default_rng(5))
        obs.lost.fill(0)
        class High:
            def predict(self, x): return np.ones(len(x))
        est = h.scores(High(), obs, np.random.default_rng(0))['learned']
        self.assertTrue((h.select(est, 0.) == -1).all())

    def test_roles(self):
        keys = 'abcdef'
        tested = []
        for f in range(6):
            roles = h.split_roles(keys, f)
            self.assertEqual(sorted(sum(roles.values(), [])), list(keys))
            tested.extend(roles['test'])
        self.assertEqual(sorted(tested), list(keys))

    def test_audio_arrays(self):
        rng = np.random.default_rng(0)
        for length in [2200, 4000, 5117]:
            with patch('engine.wavfile.read',return_value=(8000,rng.normal(size=length))):
                x, short = h.read_digit('fixture.wav')
                self.assertEqual(len(x),4000)
                self.assertEqual(short,int(length > 4000))
        raw = np.ones((50,4000))
        y, loss, cent = h.channel(raw,rng)
        np.testing.assert_allclose((y==0).mean(1), loss)
        self.assertTrue((cent<=1.).all())
        self.assertTrue(np.isfinite(h.spectra(y)).all())

    def test_audio_path_with_non_speech_arrays(self):
        rng = np.random.default_rng(7)
        fake = {key:(rng.normal(size=(30,4000)), np.tile(np.arange(10),3)) for key in 'abcdef'}
        dec = h.train_recognizer(fake,['a','b'],rng,8)
        pieces = [h.from_recordings(fake, list(names), dec, 40, rng) for names in ['cd','e','f']]
        m, arrays = h.experiment(*pieces, 8)
        self.assertEqual(arrays['delta'].shape,(80,3))
        self.assertGreaterEqual(m['oracle_optional'],m['before'])

    def test_end_to_end(self):
        m, a = h.run(seed=29, n=100)
        for mode in ['forced','optional']:
            for k,v in m[mode].items():
                self.assertGreaterEqual(m['oracle_optional']+1.e-10, v['exact_match'])
                self.assertAlmostEqual(m['before']+(v['fixed']-v['broken'])/200, v['exact_match'])
                self.assertTrue(np.isin(a[mode+'_'+k], [-1,0,1,2]).all())
                if mode=='forced': self.assertEqual(v['mean_extra_ms'], 500.)


if __name__ == '__main__':
    unittest.main()
