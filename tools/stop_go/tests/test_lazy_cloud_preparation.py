from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import register_stations as reg
from hdmap_common.pcd_io import make_structured, write_pcd


class LazyPreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'station.pcd'
        self.points = np.random.default_rng(42).uniform([-12,-10,-2],[25,20,6],(2200,3)).astype('float32')
        write_pcd(self.path, make_structured({key:self.points[:,i] for i,key in enumerate('xyz')}))

    def test_descriptor_does_not_compute_normals_fpfh_fine_or_cuda(self):
        cache = reg.CloudCache(.4, .15, 2)
        cache.mapping_backend = SimpleNamespace(fine_normals=lambda *a: self.fail('CUDA forbidden'))
        with patch.object(cache, 'normals', side_effect=AssertionError('normals forbidden')), \
             patch.object(cache, '_feature', side_effect=AssertionError('FPFH forbidden')):
            actual = cache.descriptor(self.path)
            self.assertIs(cache.descriptor(self.path), actual)
        full = reg.o3d.geometry.PointCloud(reg.o3d.utility.Vector3dVector(self.points.astype(float)))
        expected = reg.scan_context(np.asarray(full.voxel_down_sample(.4).points))
        np.testing.assert_array_equal(actual.heights, expected.heights)
        np.testing.assert_array_equal(actual.observed, expected.observed)
        self.assertEqual(cache.preparation_stats['pcd_reads'], 1)
        self.assertEqual(cache.preparation_stats['fpfh_calls'], 0)
        self.assertEqual(cache.preparation_stats['fine_voxelizations'], 0)

    def test_coarse_feature_reused_in_full_preparation_and_reverse_order(self):
        for coarse_first in (True, False):
            cache = reg.CloudCache(.4, .15, 2)
            descriptor = cache.descriptor(self.path)
            if coarse_first:
                coarse, feature, _ = cache.get_coarse(self.path)
                full = cache.get(self.path)
            else:
                full = cache.get(self.path)
                coarse, feature, _ = cache.get_coarse(self.path)
            self.assertIs(coarse, full[0]); self.assertIs(feature, full[2])
            self.assertIs(descriptor, full[3])
            self.assertEqual(cache.preparation_stats['coarse_voxelizations'], 1)
            self.assertEqual(cache.preparation_stats['coarse_normal_calls'], 1)
            self.assertEqual(cache.preparation_stats['fpfh_calls'], 1)
            self.assertEqual(cache.preparation_stats['fine_normal_calls'], 1)

    def test_lazy_preparation_preserves_exact_coarse_normals_and_fpfh(self):
        cache = reg.CloudCache(.4, .15, 2)
        cache.descriptor(self.path)
        actual = cache.get(self.path)
        full = reg.o3d.geometry.PointCloud(reg.o3d.utility.Vector3dVector(self.points.astype(float)))
        coarse = full.voxel_down_sample(.4); fine = full.voxel_down_sample(.15)
        reg.CloudCache.normals(coarse,.4); reg.CloudCache.normals(fine,.15)
        fpfh = reg.o3d.pipelines.registration.compute_fpfh_feature(coarse,
            reg.o3d.geometry.KDTreeSearchParamHybrid(radius=2., max_nn=100))
        for a,b in ((actual[0].points,coarse.points),(actual[0].normals,coarse.normals),
                    (actual[1].points,fine.points),(actual[1].normals,fine.normals),
                    (actual[2].data,fpfh.data)):
            np.testing.assert_array_equal(np.asarray(a),np.asarray(b))

    def test_temporary_coarse_geometry_is_lru_bounded(self):
        cache = reg.CloudCache(.4,.15,1)
        cache.descriptor(self.path)
        other = self.path.with_name('another.pcd');other.write_bytes(self.path.read_bytes())
        cache.descriptor(other)
        self.assertEqual(list(cache.coarse_geometry),[other])
        self.assertEqual(len(cache.descriptors),2)
        cache.get_coarse(other)
        self.assertEqual(len(cache.coarse_geometry),0)


if __name__ == '__main__': unittest.main()
