import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.signal import fftconvolve

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from global_candidates import height_yaw_hypotheses
from target_fft_cache import TargetFFTCache


def candidates_json(value):
    return json.dumps(value,sort_keys=True,allow_nan=False,
                      default=lambda a:a.tolist(),separators=(',',':'))


class TargetFFTTests(unittest.TestCase):
    def assert_bits_equal(self,actual,expected):
        self.assertEqual(actual.dtype,expected.dtype)
        self.assertEqual(actual.shape,expected.shape)
        self.assertEqual(actual.tobytes(),expected.tobytes())

    def test_full_convolution_and_cache_hits_bitwise(self):
        rng=np.random.default_rng(31)
        for dtype in (np.float32,np.float64):
            for target_shape,source_shapes in [
                ((11,13),[(17,19),(17,19),(18,20),(29,31),(17,19)]),
                ((1,13),[(7,11),(1,11)]),((11,1),[(9,7),(9,1)]),
                ((1,1),[(9,7),(1,1)]),((11,13),[(1,7),(9,1),(1,1)])]:
                target=rng.normal(size=(4,*target_shape)).astype(dtype)
                cache=TargetFFTCache(target)
                for shape in source_shapes:
                    source=rng.normal(size=shape).astype(dtype)[::-1,::-1]
                    for channel in range(4):
                        with self.subTest(dtype=dtype,target=target_shape,source=shape,channel=channel):
                            self.assert_bits_equal(cache.convolve(channel,source),
                                fftconvolve(target[channel],source,mode='full'))
                if target_shape==(11,13) and source_shapes[0]==(17,19):
                    self.assertGreater(cache.stats['hits'],0)

    def test_sparse_binary_channels_and_equal_score_plateaus(self):
        target=np.zeros((4,64,64),np.float32);target[:,:,::8]=1.
        source=np.zeros((63,61),np.float32);source[::7,:]=1.
        cache=TargetFFTCache(target)
        expected=sum(fftconvolve(t,source[::-1,::-1],mode='full') for t in target)
        actual=sum(cache.convolve(i,source[::-1,::-1]) for i in range(4))
        self.assert_bits_equal(actual,expected)
        self.assertEqual(np.argmax(actual),np.argmax(expected))

    def test_mixed_float_dtypes_do_not_reuse_wrong_spectrum_type(self):
        rng=np.random.default_rng(13)
        cache=TargetFFTCache(rng.normal(size=(1,9,7)).astype(np.float32))
        for dtype in (np.float64,np.float32,np.float64):
            source=rng.normal(size=(8,6)).astype(dtype)
            self.assert_bits_equal(cache.convolve(0,source),
                                  fftconvolve(cache.target[0],source,mode='full'))

    def test_lru_bound_and_oversized_entry(self):
        target=np.ones((4,10,10),np.float32);cache=TargetFFTCache(target,maximum_bytes=2048)
        for shape in ((11,11),(31,31),(11,11)):
            source=np.ones(shape,np.float32)
            for channel in range(4):
                self.assert_bits_equal(cache.convolve(channel,source),
                    fftconvolve(target[channel],source,mode='full'))
                self.assertLessEqual(cache.describe()['retained_spectrum_bytes'],2048)
        self.assertGreater(cache.stats['evictions'],0)
        self.assertGreater(cache.stats['oversized_spectra_not_retained'],0)

    def test_snapshot_owns_target_and_result_mutation_does_not_corrupt_cache(self):
        target=np.ones((1,10,10),np.float32);frozen=target.copy()
        cache=TargetFFTCache(target);source=np.ones((10,10),np.float32)
        first=cache.convolve(0,source);target[:]=0;first[:]=-1.
        self.assert_bits_equal(cache.convolve(0,source),fftconvolve(frozen[0],source,mode='full'))

    def test_zero_budget_and_unverified_version_use_reference(self):
        target=np.ones((1,5,7),np.float32);source=np.ones((6,8),np.float32)
        for version in (False,True):
            cache=TargetFFTCache(target,maximum_bytes=1024 if version else 0)
            with patch('target_fft_cache.VERIFIED_SCIPY_VERSIONS',frozenset()):
                self.assert_bits_equal(cache.convolve(0,source),fftconvolve(target[0],source,mode='full'))
            self.assertEqual(cache.stats['reference_fallbacks'],1)
            self.assertEqual(cache.describe()['retained_spectrum_bytes'],0)

    def test_complete_candidates_transform_score_order_exact(self):
        rng=np.random.default_rng(6)
        points=np.column_stack((rng.uniform(-10,10,240),rng.uniform(-8,8,240),
                                rng.choice([0.,.5,2.,4.],240)))
        for translation in ((2.,1.,.2),(-3.,2.,-.1)):
            source=points-np.asarray(translation)
            expected=height_yaw_hypotheses(source,points,yaw_step_deg=30.,fft_backend='reference')
            diagnostics={}
            actual=height_yaw_hypotheses(source,points,yaw_step_deg=30.,
                fft_backend='cached-target',fft_diagnostics=diagnostics)
            self.assertTrue(expected)
            self.assertEqual(candidates_json(actual),candidates_json(expected))
            self.assertEqual(candidates_json(height_yaw_hypotheses(source,points,yaw_step_deg=30.)),
                             candidates_json(expected))
            self.assertEqual(set(diagnostics),{'all_heights','elevated_structure'})

    def test_invalid_cache_budget_and_backend(self):
        for value in (-1,1.5,True):
            with self.assertRaises(ValueError):TargetFFTCache(np.ones((1,2,2)),maximum_bytes=value)
        with self.assertRaises(ValueError):
            height_yaw_hypotheses(np.ones((30,3)),np.ones((30,3)),fft_backend='unknown')


if __name__=='__main__':
    unittest.main()
