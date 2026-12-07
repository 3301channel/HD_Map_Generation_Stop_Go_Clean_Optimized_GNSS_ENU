import hashlib
import unittest
from unittest.mock import patch
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from visibility_evidence import TemporalRayEvidence
from ray_consistency import RayEvidence
import final_surface_visibility as final
def wall(azimuth,elevation,x):
    a,e=np.meshgrid(np.radians(azimuth),np.radians(elevation))
    return np.column_stack((np.full(a.size,x),x*np.tan(a).ravel(),(x*np.tan(e)/np.cos(a)).ravel()))


def plane_x(x,extent=.4,step=.04):
    y,z=np.meshgrid(np.arange(-extent,extent+.001,step),np.arange(-extent,extent+.001,step))
    return np.column_stack((np.full(y.size,x),y.ravel(),z.ravel()))


def temporal(points,frames=None):
    if frames is None:frames=[points+np.array([0.,0.,i*1e-6]) for i in range(5)]
    return TemporalRayEvidence(points,frames,frame_windows=list(range(5)),
        frame_digests=[hashlib.sha256(p.tobytes()).hexdigest() for p in frames])


class FinalSurfaceTests(unittest.TestCase):
    def setUp(self):
        az=np.arange(-.55,.551,.1);el=np.arange(-3.2,3.201,.1)
        self.frames=[wall(az+s,el,60.) for s in (-.002,-.001,0.,.001,.002)]
        self.target=temporal(self.frames[2],self.frames)
        self.geometry=wall(np.linspace(-.3,.3,25),np.linspace(-1.8,1.8,20),60.)
        self.source=temporal(self.geometry,self.frames)

    def test_real_plane_wrong_pose_keeps_rejection_and_original_point_denominator(self):
        transform=np.eye(4);transform[0,3]=-4
        angular=self.target.check(self.source.points,transform)
        result=final.final_direction_check(self.target,self.source,transform,angular_report=angular)
        self.assertTrue(result['rejected']);self.assertGreaterEqual(result['contradictions'],20)
        self.assertEqual(result['supported'],angular['supported'])
        self.assertLessEqual(result['contradictions'],angular['contradictions'])
        self.assertEqual(result['fraction'],result['contradictions']/angular['supported'])
        detail=result['surface_confirmation']
        self.assertEqual(detail['candidate_point_count'],angular['contradictions'])
        self.assertTrue(detail['all_candidate_points_examined']);self.assertFalse(detail['unknown_is_validation_pass'])

    def test_identity_never_enters_confirmation_mesh(self):
        with patch.object(final,'audit_query',side_effect=AssertionError('mesh must not run')):
            result=final.final_direction_check(self.target,self.source,np.eye(4))
        self.assertFalse(result['rejected']);self.assertFalse(result['surface_confirmation']['applied'])

    def test_thin_sliver_is_unknown_without_changing_source_support(self):
        y,z=np.meshgrid(np.linspace(-.002,.002,5),np.linspace(-.2,.2,5))
        sliver=np.column_stack((np.full(25,8.),y.ravel(),z.ravel()))
        background=wall(np.linspace(-.3,.3,20),np.linspace(-1.8,1.8,14),60.)
        source=temporal(np.vstack((sliver,background)))
        angular=self.target.check(source.points,np.eye(4));self.assertTrue(angular['rejected'])
        result=final.final_direction_check(self.target,source,np.eye(4),angular_report=angular)
        self.assertFalse(result['rejected']);self.assertEqual(result['status'],'unknown')
        self.assertEqual(result['supported'],305);self.assertEqual(result['contradictions'],0)
        self.assertEqual(result['surface_confirmation']['unconfirmed_conflicts_unknown'],25)

    def test_distinct_source_votes_required_even_with_many_target_rays(self):
        frames=[*self.frames[:2],*[p+np.array([40.,0.,0.]) for p in self.frames[2:]]]
        source=temporal(self.geometry,frames);transform=np.eye(4);transform[0,3]=-4
        result=final.final_direction_check(self.target,source,transform)
        self.assertFalse(result['rejected']);self.assertEqual(result['status'],'unknown')
        self.assertEqual(result['contradictions'],0)

    def test_invalid_transform_options_and_unbound_legacy_evidence_fail_closed(self):
        report=self.target.check(self.source.points,np.eye(4))
        for matrix,options in [(np.diag([2.,1.,1.,1.]),{}),(np.eye(4),{'minimum_support':0})]:
            with self.assertRaises(ValueError):final.final_direction_check(self.target,self.source,matrix,angular_report=report,**options)
        with self.assertRaises(ValueError):final.final_direction_check(RayEvidence(self.geometry),self.source,np.eye(4))
        bad=dict(report,maximum_fraction=.99)
        with self.assertRaises(ValueError):final.final_direction_check(self.target,self.source,np.eye(4),angular_report=bad)

    def test_p95_excludes_isolated_vertex_without_deleting_raw_input(self):
        points=plane_x(8.);points=np.vstack((points,[[8.1,.01,.01]]));before=points.copy()
        surface=final._LocalPatch(points)
        self.assertIsNone(surface.reason)
        self.assertGreater(surface.details['outlier_vertices_not_used_for_patch'],0)
        np.testing.assert_array_equal(points,before)

    def test_boundary_holes_and_true_road_height_step_remain_unknown(self):
        points=plane_x(8.,.4,.02);points=points[np.linalg.norm(points[:,1:],axis=1)>.2]
        surface=final._LocalPatch(points)
        self.assertFalse(surface.contains(np.array([8.,0.,0.])))
        self.assertEqual(int(surface.rays(np.array([[60.,0.,0.]]),np.zeros(3))['contradictions'].sum()),0)
        full=final._LocalPatch(plane_x(8.))
        self.assertFalse(full.contains(np.array([8.,.4,0.])))
        x,y=np.meshgrid(np.linspace(39.6,40.4,21),np.linspace(-.4,.4,21))
        step=np.column_stack((x.ravel(),y.ravel(),np.where(y.ravel()>0.,-1.3,-1.5)))
        self.assertIsNotNone(final._LocalPatch(step).reason)
        for side in (step[:,1]<-.04,step[:,1]>.04):
            surface=final._LocalPatch(step[side]);self.assertIsNone(surface.reason)
            self.assertEqual(int(surface.rays(step[side],np.zeros(3))['contradictions'].sum()),0)


if __name__=='__main__':unittest.main()
