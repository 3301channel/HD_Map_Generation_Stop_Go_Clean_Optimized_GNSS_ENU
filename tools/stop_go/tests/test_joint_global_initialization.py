"""Bounded global proposals preserve all downstream ambiguity/evidence gates."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import joint_hypotheses as joint

def pose(x):
    result=np.eye(4);result[0,3]=x;return result

def fixture(sessions=3):
    nodes=[SimpleNamespace(index=i,session=f'run{i//3:02}',order_index=i%3,
                           physical_station_id=f'stop{i}') for i in range(sessions*3)]
    records=[]
    for a in range(len(nodes)):
        for b in range(a+1,len(nodes)):
            if a//3==b//3 or a%3==b%3:
                records.append({'target':a,'source':b,'kind':'test','metrics':{
                    'transform':pose(b%3-a%3),'accepted':True,'rejection_reasons':[], 'score':1.}})
    return nodes,records

def overflow_locals(original, repetitions=3, global_modes=None):
    def generate(indices,pairs,budget,translation,rotation,support_bound=False):
        # Both local and global generators now use the bound. Distinguish the
        # full-graph fallback by its node scope, not by a performance flag.
        assert support_bound
        all_nodes={node for pair in pairs for node in pair}
        if set(indices)==all_nodes:
            if global_modes is not None:
                return global_modes,{'status':'proposed','hypotheses':len(global_modes),'search_limited':False}
            return original(indices,pairs,budget,translation,rotation,support_bound=True)
        return [{i:pose(i%3) for i in indices} for _ in range(repetitions)], {'status':'controlled_local_modes'}
    return generate

class GlobalInitializationTests(unittest.TestCase):
    def test_partial_cartesian_overflow_uses_full_graph_then_refiner_and_raw_gate(self):
        nodes,records=fixture(); original=joint._session_models
        refine=Mock(side_effect=lambda poses, records: {'accepted':True,'poses':poses})
        validate=Mock(return_value={'accepted':True})
        with patch.object(joint,'_session_models',side_effect=overflow_locals(original)):
            poses,selected,report=joint.solve_joint(nodes,records,SimpleNamespace(joint_maximum_models=4),
                model_refiner=refine,pose_validator=validate)
        self.assertEqual(report['status'],'selected')
        self.assertEqual(len(poses),9);self.assertEqual(len(selected),len(records))
        self.assertGreater(refine.call_count,0);self.assertGreater(validate.call_count,0)
        fallback=report['global_tree_initialization']
        self.assertFalse(fallback['equivalent_to_cartesian_search'])
        self.assertTrue(fallback['all_node_and_session_identities_preserved'])
        self.assertEqual(len(report['cross_session_requirements']),2)
        self.assertEqual({n.physical_station_id for n in nodes},{f'stop{i}' for i in range(9)})
        self.assertLessEqual(fallback['search']['evaluated_trees'],4)

    def test_all_remaining_session_requirements_are_checked_before_refinement(self):
        nodes,records=fixture()
        records=[r for r in records if r['target']//3==r['source']//3 or r['source']<6]
        records.append({'target':0,'source':6,'kind':'single_bridge','metrics':{
            'transform':pose(0),'accepted':True,'rejection_reasons':[],'score':1.}})
        refine=Mock();original=joint._session_models
        with patch.object(joint,'_session_models',side_effect=overflow_locals(original)):
            poses,selected,report=joint.solve_joint(nodes,records,SimpleNamespace(joint_maximum_models=4),model_refiner=refine)
        self.assertIsNone(poses);self.assertEqual(selected,[])
        self.assertEqual(report['status'],'insufficient_cross_session_consensus')
        self.assertEqual(len(report['cross_session_requirements']),2)
        refine.assert_not_called()

    def test_observed_complete_global_competitors_cannot_be_replaced_by_fallback(self):
        nodes,records=fixture(2)
        intra=[r for r in records if r['target']//3==r['source']//3]
        for offset in range(6):
            for a in range(3):
                intra.append({'target':a,'source':a+3,'kind':'competing','metrics':{
                    'transform':pose(offset*10.),'accepted':True,'rejection_reasons':[],'score':1.}})
        original=joint._session_models
        def local(*args,**kwargs):
            self.assertTrue(kwargs.get('support_bound',False))
            return overflow_locals(original,repetitions=1)(*args,**kwargs)
        with patch.object(joint,'_session_models',side_effect=local):
            poses,selected,report=joint.solve_joint(nodes,intra,SimpleNamespace(joint_maximum_models=4))
        self.assertIsNone(poses);self.assertEqual(selected,[])
        self.assertEqual(report['status'],'hypothesis_budget_exceeded')
        self.assertEqual(report['global_tree_fallback_not_used'],'complete_global_modes_already_observed')

    def test_distinct_full_graph_modes_remain_ambiguous_after_fallback(self):
        nodes,records=fixture();alternative={i:pose(i%3+(10 if i//3==1 else 0)) for i in range(9)}
        for record in list(records):
            a,b=record['target'],record['source']
            measured=joint._inverse(alternative[a])@alternative[b]
            if not np.array_equal(measured,record['metrics']['transform']):
                records.append(dict(record,metrics=dict(record['metrics'],transform=measured)))
        modes=[{i:pose(i%3) for i in range(9)},alternative]
        original=joint._session_models;validate=Mock(return_value={'accepted':True})
        with patch.object(joint,'_session_models',side_effect=overflow_locals(original,global_modes=modes)):
            poses,selected,report=joint.solve_joint(nodes,records,SimpleNamespace(joint_maximum_models=4),
                model_refiner=lambda p,r:{'accepted':True,'poses':p},pose_validator=validate)
        self.assertIsNone(poses);self.assertEqual(selected,[])
        self.assertEqual(report['status'],'ambiguous_joint_consensus');self.assertEqual(validate.call_count,2)

    def test_global_search_budget_exhaustion_returns_no_partial_map(self):
        nodes,records=fixture();original=joint._session_models
        def generate(*args,**kwargs):
            if set(args[0])=={node for pair in args[1] for node in pair}:
                return [],{'status':'hypothesis_budget_exceeded','search_limited':True,'evaluated_trees':4}
            return overflow_locals(original)(*args,**kwargs)
        with patch.object(joint,'_session_models',side_effect=generate):
            poses,selected,report=joint.solve_joint(nodes,records,SimpleNamespace(joint_maximum_models=4))
        self.assertIsNone(poses);self.assertEqual(selected,[]);self.assertEqual(report['status'],'hypothesis_budget_exceeded')

    def test_bounded_generator_enforces_full_score_budget_without_partial_output(self):
        records=[{'target':a,'source':a+1,'metrics':{'transform':pose(step),'accepted':True}}
                 for a in range(3) for step in [4.,-.5]]
        pairs=joint._prepare(records,.5,5.)
        models,report=joint._session_models(list(range(4)),pairs,4,.3,1.5,support_bound=True)
        self.assertEqual(models,[]);self.assertEqual(report['status'],'hypothesis_budget_exceeded')
        self.assertTrue(report['search_limited'])
        self.assertLessEqual(report['evaluated_trees'],4)
        self.assertLessEqual(report['total_considered_trees'],128)
        self.assertEqual(report['maximum_full_tree_scores'],4)
        self.assertEqual(report['maximum_total_tree_proposals'],128)
        self.assertEqual(report['total_considered_trees'],report['evaluated_trees']+
                         report['bounded_trees']+report['unresolved_considered_trees'])

    def test_disconnected_sessions_are_not_invented_or_dropped(self):
        nodes,records=fixture();records=[r for r in records if r['target']//3==r['source']//3]
        poses,selected,report=joint.solve_joint(nodes,records,SimpleNamespace())
        self.assertIsNone(poses);self.assertEqual(selected,[]);self.assertEqual(report['status'],'sessions_disconnected')

    def test_refinement_numerical_failure_and_raw_rejection_still_block(self):
        nodes,records=fixture();original=joint._session_models
        cases=[(lambda p,r:{'accepted':False,'geometric_rejection':False},None,'model_refinement_failed'),
               (lambda p,r:{'accepted':True,'poses':p},lambda p:{'accepted':False},'best_pose_geometry_rejected')]
        for refine,validate,status in cases:
            with self.subTest(status=status),patch.object(joint,'_session_models',side_effect=overflow_locals(original)):
                poses,selected,report=joint.solve_joint(nodes,records,SimpleNamespace(joint_maximum_models=4),
                    model_refiner=refine,pose_validator=validate)
                self.assertIsNone(poses);self.assertEqual(selected,[]);self.assertEqual(report['status'],status)

    def test_translation_bound_counts_pairs_and_includes_threshold_borders(self):
        records=[{'target':0,'source':1,'metrics':{'transform':pose(1),'accepted':True}},
                 {'target':0,'source':1,'metrics':{'transform':pose(3),'accepted':True}}]
        pairs=joint._prepare(records,.01,.01);data=joint._translation_bound_data([0,1],pairs)
        for delta in [np.nextafter(.3,0.),.3,np.nextafter(.3,1.),.3+1e-10]:
            self.assertEqual(joint._translation_support_upper_bound({0:pose(0),1:pose(1+delta)},data,.3),1)


if __name__=='__main__':unittest.main()
