"""Final traversal must preserve old outcomes before surface confirmation."""
import copy
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ray_consistency import RayEvidence
from ray_model_validation import validate_pose_rays as original
from final_ray_model_validation import validate_pose_rays, summarize_ray_bounds


class FinalTraversalTests(unittest.TestCase):
    def fixture(self):
        y,z=np.meshgrid(np.linspace(-2,2,31),np.linspace(-2,2,29))
        p=np.column_stack([np.full(y.size,10.),y.ravel(),z.ravel()])
        evidence={i:RayEvidence(p,maximum_source_points=limit) for i,limit in enumerate((127,301,811,900))}
        poses={i:np.eye(4) for i in evidence}
        return evidence,poses,{i:str(i) for i in evidence}

    def test_full_source_separation_preserves_heterogeneous_sampling(self):
        evidence,poses,ids=self.fixture()
        expected=original(poses,evidence.__getitem__,ids,short_circuit_nonrejected=True)
        loaded=[];updates=[]
        def get(i):loaded.append(i);return evidence[i]
        actual=validate_pose_rays(poses,get,ids,short_circuit_nonrejected=True,
            source_points_getter=lambda i:evidence[i].points,
            evidence_type_getter=lambda i:type(evidence[i]),progress_callback=lambda r:updates.append(copy.deepcopy(r)))
        self.assertEqual(actual,expected)
        self.assertEqual(len(loaded),actual['oneway_excluded_pairs'])
        self.assertTrue(updates)
        self.assertEqual(updates[-1],actual)

    def test_bounds_preserve_full_audit(self):
        evidence,poses,ids=self.fixture()
        for i in poses:poses[i][0,3]=i*1000
        bounds={i:summarize_ray_bounds(e) for i,e in evidence.items()}
        expected=original(poses,evidence.__getitem__,ids,bounds_getter=bounds.__getitem__,short_circuit_nonrejected=True)
        def forbidden(i):self.fail('a bounded pair loaded raw target/source')
        actual=validate_pose_rays(poses,forbidden,ids,bounds_getter=bounds.__getitem__,short_circuit_nonrejected=True,
            source_points_getter=lambda i:evidence[i].points,evidence_type_getter=lambda i:type(evidence[i]))
        self.assertEqual(actual,expected)

    def test_custom_evidence_retains_both_full_checks(self):
        class Custom:
            points=np.array([[1.,0.,0.]])
            def check(self,p,t,**kw):return {'rejected':False,'status':'unknown','n':len(p)}
        ev={i:Custom() for i in range(3)};poses={i:np.eye(4) for i in ev};ids={i:str(i) for i in ev}
        expected=original(poses,ev.__getitem__,ids,short_circuit_nonrejected=True)
        calls=[]
        def get(i):calls.append(i);return ev[i]
        def source(i):self.fail('custom evidence used unproven source shortcut')
        actual=validate_pose_rays(poses,get,ids,short_circuit_nonrejected=True,
            source_points_getter=source,evidence_type_getter=lambda i:Custom)
        self.assertEqual(actual,expected);self.assertEqual(len(calls),6)

    def test_source_getters_must_be_paired(self):
        with self.assertRaises(ValueError):validate_pose_rays({},lambda i:None,{},source_points_getter=lambda i:None)


class FinalConfirmationAccountingTests(unittest.TestCase):
    def test_unconfirmed_candidates_remain_unknown_and_keep_all_pair_accounting(self):
        class Evidence:
            points=np.array([[1.,0.,0.]])
            def check(self,p,t,**kw):return {'rejected':True,'status':'contradicted'}
        ev={i:Evidence() for i in range(4)}
        def confirm(target,source,t,*,angular_report,**kw):
            return {'rejected':False,'status':'unknown','surface_confirmation':{
                'candidate_point_count':25,'confirmed_contradictions':0,'unconfirmed_conflicts_unknown':25,
                'original_supported':300,'original_contradictions':25,'categories':{'unknown':25},'point_evidence_sha256':'test'}}
        report=validate_pose_rays({i:np.eye(4) for i in ev},ev.__getitem__,{i:str(i) for i in ev},
            short_circuit_nonrejected=True,direction_checker=confirm)
        summary=report['surface_confirmation']
        self.assertTrue(report['accepted']);self.assertTrue(report['all_pairs_assessed'])
        self.assertEqual(report['checked_pairs'],6);self.assertEqual(report['unknown_directions'],12)
        self.assertEqual(summary['angular_rejected_directions'],12)
        self.assertEqual(summary['unconfirmed_angular_directions'],12)
        self.assertEqual(summary['angular_candidate_points'],summary['unconfirmed_conflicts_unknown'])
        self.assertFalse(summary['unknown_is_validation_pass']);self.assertFalse(report['geometric_accuracy_certified'])

if __name__=='__main__':unittest.main()
