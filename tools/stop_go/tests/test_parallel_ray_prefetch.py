import threading
import unittest
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ray_consistency import RayEvidence
from final_ray_model_validation import validate_pose_rays,summarize_ray_bounds
from test_ray_model_bounds import plane_layers

class ParallelPrefetchTests(unittest.TestCase):
    def run_case(self,ev,poses,workers,**extra):
        owner=threading.get_ident()
        def get(i):self.assertEqual(threading.get_ident(),owner);return ev[i]
        def points(i):self.assertEqual(threading.get_ident(),owner);return ev[i].points
        bounds={i:summarize_ray_bounds(e) for i,e in ev.items()}
        return validate_pose_rays(poses,get,{i:str(i) for i in ev},source_points_getter=points,
            evidence_type_getter=lambda i:type(ev[i]),bounds_getter=bounds.__getitem__,
            short_circuit_nonrejected=True,forward_workers=workers,**extra)

    def test_bidirectional_refutation_certificate_and_counts_equal(self):
        ev={i:RayEvidence(plane_layers(bool(i%2))) for i in range(6)}
        poses={i:np.eye(4) for i in ev}
        serial=self.run_case(ev,poses,1)
        self.assertFalse(serial['accepted'])
        parallel=self.run_case(ev,poses,12)
        self.assertEqual(serial,parallel)
        self.assertFalse(any(t.name.startswith('raw-ray') for t in threading.enumerate()))

    def test_different_target_limits_keep_identical_reports_and_unknowns(self):
        ev={i:RayEvidence(plane_layers(bool(i%2)),maximum_source_points=n)
            for i,n in enumerate([127,301,1109,8401])}
        poses={i:np.eye(4) for i in ev}
        self.assertEqual(self.run_case(ev,poses,1),self.run_case(ev,poses,12))

    def test_confirmation_stays_on_main_thread_with_exact_audit(self):
        owner=threading.get_ident()
        ev={i:RayEvidence(plane_layers(bool(i%2))) for i in range(4)}
        poses={i:np.eye(4) for i in ev}
        def confirmation(target,source,t,*,angular_report,**opts):
            self.assertEqual(threading.get_ident(),owner)
            n=angular_report['contradictions']
            return dict(angular_report,rejected=False,status='unknown',surface_confirmation={
                'candidate_point_count':n,'confirmed_contradictions':0,'unconfirmed_conflicts_unknown':n,
                'original_supported':angular_report['supported'],'original_contradictions':n,
                'categories':{'unknown':n},'point_evidence_sha256':'test'})
        self.assertEqual(self.run_case(ev,poses,1,direction_checker=confirmation),
                         self.run_case(ev,poses,12,direction_checker=confirmation))

    def test_worker_exception_propagates_and_pool_is_closed(self):
        ev={i:RayEvidence(plane_layers()) for i in range(3)};poses={i:np.eye(4) for i in ev}
        with patch.object(RayEvidence,'check',side_effect=RuntimeError('query failure')):
            with self.assertRaisesRegex(RuntimeError,'query failure'):self.run_case(ev,poses,12)
        self.assertFalse(any(t.name.startswith('raw-ray') for t in threading.enumerate()))

    def test_invalid_worker_count(self):
        for n in [0,17,1.5,True]:
            with self.assertRaises(ValueError):validate_pose_rays({},lambda i:None,{},forward_workers=n)

if __name__=='__main__':unittest.main()
