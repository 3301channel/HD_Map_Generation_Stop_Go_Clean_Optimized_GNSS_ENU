"""CPU-only orchestration checks; registration remains an injected collector."""
import argparse
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import auto_connectivity as planner
import auto_connectivity_runtime as runtime
import checkpoint_collection as checkpoint
import register_stations as registration
import joint_registration as joint
import joint_hypotheses as hypotheses
import test_candidate_recovery as recovery_fixtures
from candidate_recovery import load_recovery
from joint_registration import pair_random_seed


def metrics(seed, accepted=False, x=0.):
    transform = np.eye(4); transform[0, 3] = x
    return dict(pair_random_seed=seed, accepted=accepted,
                rejection_reasons=[] if accepted else ['reciprocal_translation'],
                transform=transform, information=np.eye(6), score=1., hypothesis='mock',
                candidate_diagnostics=[dict(accepted=accepted, raw_gate='unchanged')])


class AutoConnectivityRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(); self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        parser = argparse.ArgumentParser(); runtime.add_arguments(parser)
        self.args = parser.parse_args([])
        self.args.output_dir = self.root/'first'; self.args.output_dir.mkdir()
        self.args.candidate_checkpoint_dir = None
        self.args.resume_candidate_checkpoint = None
        self.args.height_yaw_candidates = 24; self.args.random_seed = 7
        self.args.minimum_fitness = .35; self.args.maximum_reciprocal_translation = .1
        self.args.ambiguity_translation = .5; self.args.ambiguity_rotation = 5.
        self.nodes = [NS(index=i,session='run',station_id=f'S{i}',physical_station_id=f'run/S{i}',
                         order_index=i,cloud=self.root/f'{i}.pcd',visibility_record={}) for i in range(4)]
        for node in self.nodes: node.cloud.write_bytes(str(node.index).encode())
        self.labels = {n.index:f'run/{n.station_id}' for n in self.nodes}
        self.cache = NS(descriptor=lambda path:str(path))
        self.reg = NS(descriptor_similarity=lambda a,b:.8,
                      select_hypotheses=registration.select_hypotheses,
                      attempt_record=lambda a,b,kind,value:dict(target=a.index,source=b.index,kind=kind,metrics=value))
        self.state = {'joint_selection':{'status':'collecting'},'attempts':[]}
        self.called = []; self.closed = 0; self.binding_calls = []
        self.binding_patch = patch.object(checkpoint,'make_binding',side_effect=self.binding)
        self.binding_patch.start(); self.addCleanup(self.binding_patch.stop)

    def binding(self,args,nodes,schedule,tasks,labels):
        self.binding_calls.append((args.candidate_checkpoint_dir,args.resume_candidate_checkpoint))
        return dict(parameters=dict(minimum_fitness=args.minimum_fitness,
                     maximum_reciprocal_translation=args.maximum_reciprocal_translation), tasks=tasks,
                    labels=labels,phase='automatic repair')

    def collector(self,reg,cache,args,tasks):
        try:
            for task in tasks:
                self.called.append(dict(task))
                self.assertIs(reg,self.reg); self.assertIs(cache,self.cache)
                self.assertEqual(args.minimum_fitness,.35)
                self.assertEqual(args.maximum_reciprocal_translation,.1)
                yield metrics(task['seed'])
        finally:
            self.closed += 1

    def planned(self,pairs):
        def plan(nodes,rows,args,*,max_pairs,attempted_pairs,**unused):
            chosen=[key for key in pairs if key not in attempted_pairs][:max_pairs]
            old={(r['target'],r['source']) for r in rows}
            return dict(status='planned' if chosen else 'no_eligible_pairs',deficient_units=['unit'],
                capacity_is_only_a_necessary_condition=True,full_joint_and_final_checks_required=True,
                pairs=[dict(target=a,source=b,action='retry' if (a,b) in old else 'add',
                            height_yaw_candidates=96) for a,b in chosen])
        return plan

    def run_repair(self,rows=None,args=None,collector=None,state=None):
        return runtime.repair_connectivity(self.reg,self.nodes,self.cache,{},self.labels,args or self.args,
            state or self.state,[] if rows is None else rows,collector or self.collector)

    def audit(self,args=None):
        return json.loads(((args or self.args).output_dir/'auto_connectivity.json').read_text())

    def test_default_switch_and_parameter_bounds(self):
        self.assertTrue(self.args.auto_connectivity)
        self.assertEqual((self.args.auto_connectivity_max_pairs,self.args.auto_connectivity_rounds),(64,2))
        parser=argparse.ArgumentParser();runtime.add_arguments(parser)
        self.assertFalse(parser.parse_args(['--no-auto-connectivity']).auto_connectivity)
        for key,values in [('auto_connectivity_max_pairs',(0,257)),('auto_connectivity_rounds',(0,5))]:
            for value in values:
                args=copy.copy(self.args);setattr(args,key,value)
                with self.subTest(key=key,value=value),self.assertRaises(ValueError):runtime.validate_arguments(args)
        args=copy.copy(self.args);args.auto_connectivity=False;rows=[]
        with patch.object(planner,'plan_connectivity_repairs',side_effect=AssertionError('disabled')):
            self.assertIs(self.run_repair(rows,args),rows)
        self.assertEqual(self.called,[])

    def test_budget_unique_original_collector_and_round_isolation(self):
        self.args.auto_connectivity_max_pairs=3;self.args.auto_connectivity_rounds=2
        with patch.object(planner,'plan_connectivity_repairs',side_effect=self.planned([(0,1),(1,2),(2,3),(0,3)])):
            rows=self.run_repair()
        self.assertEqual(len(self.called),3);self.assertEqual(len(rows),3)
        pairs=[(t['target'],t['source']) for t in self.called]
        self.assertEqual(len(set(pairs)),3)
        for task,row in zip(self.called,rows):
            self.assertEqual(task['seed'],pair_random_seed(7,self.labels[row['target']],self.labels[row['source']]))
            self.assertEqual(task['height_yaw_candidates'],96)
        paths=[item[0] for item in self.binding_calls]
        self.assertEqual(paths,[self.args.output_dir/'candidate_checkpoint/auto_connectivity/round_1',
                                self.args.output_dir/'candidate_checkpoint/auto_connectivity/round_2'])
        self.assertEqual(self.audit()['searches_completed'],3)
        self.assertTrue(self.audit()['budget_exhausted'])
        self.assertEqual([r['completed'] for r in self.audit()['rounds']],[2,1])

    def test_retry_keeps_old_accepted_alternatives_and_failed_evidence(self):
        old=metrics(11,accepted=True,x=2.);row=dict(target=0,source=1,kind='sequential',metrics=old)
        with patch.object(planner,'plan_connectivity_repairs',side_effect=self.planned([(0,1)])):
            rows=self.run_repair([row])
        self.assertEqual(len(rows),1);self.assertTrue(rows[0]['metrics']['accepted'])
        accepted=rows[0]['metrics']['_accepted_hypotheses']
        np.testing.assert_array_equal(accepted[0]['transform'],old['transform'])
        self.assertIs(rows[0]['metrics']['recovery_attempts'][0],old)
        self.assertFalse(rows[0]['metrics']['recovery_attempts'][1]['accepted'])
        self.assertEqual(rows[0]['metrics']['recovery_attempts'][1]['recovery_search']['height_yaw_candidates'],96)
        self.assertTrue(all(not a['metrics']['accepted'] for a in self.state['attempts']))

    def test_deficient_graph_is_not_reported_as_selected_or_accepted(self):
        with patch.object(planner,'plan_connectivity_repairs',side_effect=self.planned([])):
            rows=self.run_repair()
        self.assertEqual(rows,[]);self.assertEqual(self.called,[])
        audit=self.audit();self.assertTrue(audit['graph_acceptance_still_required'])
        self.assertEqual(audit['final_diagnosis']['deficient_units'],['unit'])
        self.assertNotIn('accepted',audit);self.assertNotIn('poses',audit)
        self.assertEqual(self.state['joint_selection']['status'],'collecting')

    def test_duplicate_planner_entry_fails_before_second_measurement(self):
        self.args.auto_connectivity_max_pairs=2;self.args.auto_connectivity_rounds=2
        repeated=dict(status='planned',pairs=[dict(target=0,source=1,action='add',height_yaw_candidates=96)])
        with patch.object(planner,'plan_connectivity_repairs',return_value=repeated), \
             self.assertRaisesRegex(ValueError,'twice'):
            self.run_repair()
        self.assertEqual(len(self.called),1);self.assertEqual(self.audit()['status'],'failed')

    def test_oversized_or_invalid_plan_fails_before_collector(self):
        self.args.auto_connectivity_max_pairs=1;self.args.auto_connectivity_rounds=1
        for pairs in [[(0,1),(1,2)],[(2,1)]]:
            plan=dict(status='planned',pairs=[dict(target=a,source=b,action='add',height_yaw_candidates=96)
                                            for a,b in pairs])
            with self.subTest(pairs=pairs),patch.object(planner,'plan_connectivity_repairs',return_value=plan), \
                 self.assertRaises(ValueError):
                self.run_repair()
        self.assertEqual(self.called,[])

    def test_unexpected_measured_pair_fails_closed(self):
        closed=[]
        def wrong(*unused):
            try:
                yield dict(target=1,source=2,kind='auto_connectivity',metrics=metrics(0))
            finally:
                closed.append(True)
        with patch.object(planner,'plan_connectivity_repairs',side_effect=self.planned([(0,1)])), \
             patch.object(checkpoint,'collect_checkpointed',side_effect=wrong), \
             self.assertRaisesRegex(ValueError,'order differs'):
            self.run_repair()
        self.assertEqual(closed,[True]);self.assertEqual(self.audit()['status'],'failed')
        self.assertEqual(self.state['attempts'],[])

    def test_collector_failure_is_preserved_and_prefix_can_resume(self):
        self.args.auto_connectivity_max_pairs=2;self.args.auto_connectivity_rounds=1
        def interrupted(reg,cache,args,tasks):
            self.called.append(dict(tasks[0]));yield metrics(tasks[0]['seed'])
            raise RuntimeError('collector interrupted')
        with patch.object(planner,'plan_connectivity_repairs',side_effect=self.planned([(0,1),(1,2)])), \
             self.assertRaisesRegex(RuntimeError,'collector interrupted'):
            self.run_repair(collector=interrupted)
        self.assertEqual(self.audit()['status'],'failed');self.assertEqual(self.audit()['searches_completed'],1)
        source=self.args.output_dir/'candidate_checkpoint'
        before={str(p.relative_to(source)):(p.read_bytes(),p.stat().st_mtime_ns) for p in source.rglob('*') if p.is_file()}
        resumed=copy.copy(self.args);resumed.output_dir=self.root/'resumed';resumed.output_dir.mkdir()
        resumed.resume_candidate_checkpoint=source
        state={'joint_selection':{'status':'collecting'},'attempts':[]}
        with patch.object(planner,'plan_connectivity_repairs',side_effect=self.planned([(0,1),(1,2)])):
            rows=self.run_repair(args=resumed,state=state)
        self.assertEqual(len(rows),2);self.assertEqual(len(self.called),2)
        self.assertEqual(self.binding_calls[-1][1],source/'auto_connectivity/round_1')
        self.assertEqual(self.audit(resumed)['rounds'][0]['checkpoint']['cached_pairs'],1)
        self.assertEqual(before,{str(p.relative_to(source)):(p.read_bytes(),p.stat().st_mtime_ns) for p in source.rglob('*') if p.is_file()})

    def test_short_collector_fails_closed(self):
        def short(*unused):
            yield from ()
        with patch.object(planner,'plan_connectivity_repairs',side_effect=self.planned([(0,1)])), \
             self.assertRaisesRegex(ValueError,'incomplete'):
            self.run_repair(collector=short)
        self.assertEqual(self.audit()['status'],'failed')
        self.assertEqual(self.audit()['searches_completed'],0)

    def test_joint_added_pair_count_is_accepted_by_strict_cached_recovery(self):
        fixture=recovery_fixtures.RecoveryTests();fixture.setUp();self.addCleanup(fixture.doCleanups)
        self.nodes,self.labels=fixture.nodes,fixture.labels
        self.args.output_dir=fixture.output/'registration'
        self.args.session=[('run01',fixture.manifest)]
        self.args.auto_connectivity_max_pairs=1;self.args.auto_connectivity_rounds=1
        schedule=[(self.nodes[a],self.nodes[b],'sequential',.8) for a,b in [(0,1),(1,2)]]
        with patch.object(joint,'pair_schedule',return_value=schedule), \
             patch.object(joint,'collect_pair_metrics',side_effect=self.collector), \
             patch.object(joint,'make_model_refiner',return_value=None), \
             patch.object(planner,'plan_connectivity_repairs',side_effect=self.planned([(0,2)])), \
             patch.object(hypotheses,'solve_joint',return_value=(None,[],{'status':'insufficient_cross_session_consensus'})):
            poses,edges=joint.collect_and_select(self.reg,self.nodes,{}, {},self.cache,{},
                                                 self.labels,self.args,self.state)
        self.assertIsNone(poses);self.assertEqual(edges,[])
        audit=json.loads(fixture.audit_path.read_text())
        selection=self.state['joint_selection']
        self.assertEqual(selection['initial_scheduled_pairs'],2)
        self.assertEqual(selection['scheduled_pairs'],len(audit['pair_results']))
        self.assertEqual(len(audit['pair_results']),3)
        failure=json.loads(fixture.failure_path.read_text())
        failure['joint_selection'].update(candidate_audit_sha256=recovery_fixtures.sha(fixture.audit_path),
                                          scheduled_pairs=selection['scheduled_pairs'])
        failure_hash=recovery_fixtures.write_json(fixture.failure_path,failure)
        resume=copy.copy(self.args);resume.output_dir=self.root/'resume_count_check'
        resume.resume_candidates=fixture.audit_path;resume.resume_build_report=fixture.build_path
        resume.resume_build_report_sha256=recovery_fixtures.sha(fixture.build_path)
        resume.resume_failure_report_sha256=failure_hash
        restored,searches,_=load_recovery(resume,fixture.nodes,fixture.labels,fixture.new_tools)
        self.assertEqual(len(restored),3);self.assertEqual(searches,[])


if __name__=='__main__':unittest.main()
