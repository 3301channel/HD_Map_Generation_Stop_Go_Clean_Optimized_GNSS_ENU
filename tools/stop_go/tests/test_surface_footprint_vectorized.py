"""Exact reference comparison for finite union-boundary vectorization."""
from pathlib import Path
import importlib.util
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import final_surface_visibility as candidate

REFERENCE=Path(__file__).resolve().parent/'fixtures/final_surface_visibility_reference.py'
spec=importlib.util.spec_from_file_location('frozen_surface_reference',REFERENCE)
reference=importlib.util.module_from_spec(spec);spec.loader.exec_module(reference)


def grid(step=.04):
    y,z=np.meshgrid(np.arange(-.4,.4001,step),np.arange(-.4,.4001,step))
    return np.column_stack((np.full(y.size,8.),y.ravel(),z.ravel()))


class VectorizedFootprintTests(unittest.TestCase):
    def compare(self,a,b,queries):
        for x,y in zip(a._footprint(queries),b._footprint(queries),strict=True):
            np.testing.assert_array_equal(x,y)
        if a._boundary_segments is not None:
            np.testing.assert_array_equal(a._boundary_segments,b._boundary_segments)
            self.assertEqual(a._boundary_search,b._boundary_search)

    def test_randomized_disconnected_face_masks_exact(self):
        rng=np.random.default_rng(917)
        for _ in range(12):
            p=grid();p[:,1:]+=rng.normal(0.,.002,(len(p),2))
            a=reference._LocalPatch(p);b=candidate._LocalPatch(p)
            self.assertIsNone(a.reason);self.assertEqual(a.details,b.details)
            keep=rng.random(len(a.valid))>.18
            a.valid&=keep;b.valid&=keep
            queries=np.vstack((rng.uniform(-.6,.6,(3000,2)),a.xy))
            self.compare(a,b,queries)
            # Force rebuilt boundaries after additional observed-hole faces.
            a.valid[::7]=False;b.valid[::7]=False
            a._boundary_segments=None;b._boundary_segments=None
            self.compare(a,b,queries)

    def test_inclusive_uncertainty_boundary_and_neighbors_exact(self):
        a=reference._LocalPatch(grid());b=candidate._LocalPatch(grid())
        self.compare(a,b,np.array([[0.,0.]]))
        segments=a._boundary_segments
        vectors=segments[:,1]-segments[:,0]
        normals=np.column_stack((-vectors[:,1],vectors[:,0]))
        normals/=np.linalg.norm(normals,axis=1)[:,None]
        mid=segments.mean(axis=1)
        queries=[]
        for distance in (0.,np.nextafter(a.uncertainty,0.),a.uncertainty,
                         np.nextafter(a.uncertainty,np.inf)):
            queries.extend((mid+distance*normals,mid-distance*normals))
        self.compare(a,b,np.vstack(queries))

    def test_observed_holes_rebuild_and_raw_rays_exact(self):
        p=grid();a=reference._LocalPatch(p);b=candidate._LocalPatch(p)
        own=p[(np.abs(p[:,1])<.12)&(np.abs(p[:,2])<.12)]*7.5
        observations=[(np.zeros(3),own)]
        a.exclude_observed_holes(observations);b.exclude_observed_holes(observations)
        self.assertEqual(a.reason,b.reason);self.assertEqual(a.self_hole_triangles,b.self_hole_triangles)
        np.testing.assert_array_equal(a.valid,b.valid)
        for returns in (p,p*7.5,np.empty((0,3))):
            x=a.rays(returns,np.zeros(3));y=b.rays(returns,np.zeros(3))
            for key in x:np.testing.assert_array_equal(x[key],y[key])
        self.compare(a,b,a.xy)

    def test_flattened_incidences_cross_batch_limit_exact(self):
        a=reference._LocalPatch(grid());b=candidate._LocalPatch(grid())
        self.compare(a,b,np.array([[0.,0.]]))
        # Repeat a point near a corner so boundary incidences exceed 65536,
        # exercising chunk boundaries and repeated row assignments.
        point=a._boundary_segments[0].mean(axis=0)
        queries=np.repeat(point[None,:],33000,axis=0)
        count=sum(len(x) for x in a._boundary_tree.query_ball_point(
            queries,np.nextafter(a._boundary_search,np.inf),workers=1))
        self.assertGreater(count,65536)
        self.compare(a,b,queries)


if __name__=='__main__':unittest.main()
