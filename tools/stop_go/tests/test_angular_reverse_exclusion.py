import unittest
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ray_consistency import RayEvidence
from final_ray_model_validation import validate_pose_rays
from test_ray_model_bounds import plane_layers


def confirmed(target,source,t,*,angular_report,**kwargs):
    n=angular_report['contradictions']
    return dict(angular_report,surface_confirmation={'candidate_point_count':n,
        'confirmed_contradictions':n,'unconfirmed_conflicts_unknown':0,
        'original_supported':angular_report['supported'],'original_contradictions':n,
        'categories':{'conditional_actual_beam_crossing':n},'point_evidence_sha256':'test'})

class ReverseAngularExclusionTests(unittest.TestCase):
    def check(self,ev,shortcut,checker=confirmed):
        poses={i:np.eye(4) for i in ev}
        return validate_pose_rays(poses,ev.__getitem__,{i:str(i) for i in ev},
            short_circuit_nonrejected=True,short_circuit_angular=shortcut,direction_checker=checker)

    def test_reverse_clear_proves_no_veto_without_surface_confirmation(self):
        p=plane_layers();p[:,0]=10.;q=p.copy();q[:,0]=8.
        ev={0:RayEvidence(p),1:RayEvidence(q)}
        old=self.check(ev,False)
        def forbidden(*args,**kwargs):self.fail('unnecessary surface confirmation')
        fast=self.check(ev,True,forbidden)
        self.assertEqual(old['accepted'],fast['accepted']);self.assertTrue(fast['accepted'])
        self.assertEqual(fast['angular_oneway_excluded_pairs'],1)
        self.assertEqual(fast['surface_confirmation_skipped_directions'],1)
        self.assertEqual(fast['surface_confirmation']['angular_rejected_directions'],0)
        self.assertEqual(fast['unknown_directions'],1)
        c=fast['angular_oneway_excluded_examples'][0]
        self.assertFalse(c['reverse_angular_rejected']);self.assertEqual(c['surface_confirmation'],'not_evaluated')
        self.assertFalse(fast['angular_exclusion_is_visibility_or_accuracy_evidence'])
        self.assertEqual(fast['assessed_pairs'],fast['checked_pairs']+fast['bounded_pairs']+fast['oneway_excluded_pairs']+fast['angular_oneway_excluded_pairs'])

    def test_independent_two_way_rejection_certificate_is_unchanged(self):
        ev={i:RayEvidence(plane_layers(bool(i%2))) for i in range(6)}
        old,fast=self.check(ev,False),self.check(ev,True)
        for key in ['accepted','status','assessed_pairs','bidirectional_conflicts','independent_contradiction_pairs']:
            self.assertEqual(old[key],fast[key],key)
        self.assertFalse(fast['accepted']);self.assertTrue(fast['independent_contradiction_pairs'])
        self.assertEqual(len(fast['angular_oneway_certificates_sha256']),64)

    def test_two_angular_rejections_still_require_actual_surface_confirmation(self):
        ev={i:RayEvidence(plane_layers(bool(i%2))) for i in range(4)};calls=[]
        def unknown(target,source,t,*,angular_report,**kwargs):
            calls.append(True);n=angular_report['contradictions']
            r=confirmed(target,source,t,angular_report=angular_report)
            r.update(rejected=False,status='unknown')
            r['surface_confirmation'].update(confirmed_contradictions=0,unconfirmed_conflicts_unknown=n)
            return r
        result=self.check(ev,True,unknown)
        self.assertTrue(calls);self.assertTrue(result['accepted'])
        self.assertEqual(result['angular_oneway_excluded_pairs'],0)
        self.assertGreater(result['angular_prechecked_reverse_directions'],0)

    def test_nonboolean_option_rejected(self):
        with self.assertRaises(ValueError):validate_pose_rays({},lambda i:None,{},short_circuit_angular=1)

if __name__=='__main__':unittest.main()
