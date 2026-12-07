"""Graph-only source upgrades must retain every exact measurement and all gates."""
import argparse
import contextlib
import copy
import io
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import graph_upgrade_candidate_cache as upgrade
import incremental_candidate_cache as incremental
import candidate_cache_migration as migration
import joint_registration as joint
import register_stations as reg
from candidate_journal import CandidateJournal, exact_json
from validation_provenance import digest
import test_incremental_candidate_cache as append_fixture
from test_candidate_cache_migration import write, metrics


class GraphUpgradeTests(unittest.TestCase):
    def setUp(self):
        self.fixture = append_fixture.IncrementalCacheTests(methodName='runTest')
        self.fixture.setUp(); self.addCleanup(self.fixture.doCleanups)
        f = self.fixture; self.root = f.root; self.baseline = f.project
        graph = self.baseline / 'tools/stop_go/pose_graph_optimizer.py'
        graph.write_text('def graph():\n    return 1\n')
        policy = json.loads(f.policy.read_text()); policy['current_source_sha256'] = migration.source_map(self.baseline)
        write(f.policy, policy)
        self.incremental_path = f.prepare()
        self.inc, self.args, self.nodes, self.labels = f.runtime(self.incremental_path)
        self.failed = self.root / 'failed-build'
        self.directory = self.failed / 'stages/registration/attempt_000/registration'
        self.checkpoint = self.directory / 'candidate_checkpoint'
        segment_path = self.failed / 'capture_segments.json'
        segment_data = dict(stations=[dict(session=n.session, station_id=n.station_id,
            planning_segment_id=n.session+':segment_1') for n in self.nodes])
        self.segment = {'path': str(segment_path), 'sha256': write(segment_path, segment_data)}
        for node in self.nodes: node.capture_segment_id = node.session+':segment_1'
        self.args.capture_segments = segment_path
        self.args.capture_segments_sha256 = self.segment['sha256']
        self.args._capture_segments_binding = self.segment
        self.args.output_dir = self.directory
        parameters = incremental._normal(vars(self.args))
        for key in ('output_dir','candidate_checkpoint_dir','resume_candidate_checkpoint'):
            parameters.pop(key, None)
        identities = [dict(index=i,label=self.labels[i],cloud=str(n.cloud),
                          capture_segment_id=n.capture_segment_id,record=n.visibility_record)
                      for i,n in enumerate(self.nodes)]
        files = dict(self.inc['station_manifest_sha256'])
        for station in self.inc['stations']:
            files[station['cloud']] = station['cloud_sha256']
            files[station['visibility']['manifest']] = station['visibility']['sha256']
        schedule = []; self.new_rows = []
        for a,b in [(0,3),(3,4)]:
            seed = joint.pair_random_seed(0,self.labels[a],self.labels[b])
            task = dict(target=str(self.nodes[a].cloud),source=str(self.nodes[b].cloud),seed=seed,similarity=.5,motion_prior=None)
            schedule.append(dict(target=a,source=b,kind='fixture',task=task))
            self.new_rows.append(dict(target=a,source=b,kind='fixture',target_label=self.labels[a],
                source_label=self.labels[b],metrics=metrics(seed,x=11,accepted=b==3)))
        self.binding = dict(schema_version=1,parameters=parameters,source_sha256=migration.source_map(self.baseline),
            station_identities=identities,input_files_sha256=files,schedule=schedule,
            environment=self.fixture.fixture.environment)
        with CandidateJournal(self.checkpoint,self.binding) as journal:
            for i,row in enumerate(self.new_rows): journal.append(i,row)
            binding_sha = journal.binding_sha256
        self.failure = dict(status='failed',station_poses_exported=False,
            station_manifest_sha256=self.inc['station_manifest_sha256'],
            joint_selection=dict(status='model_refinement_failed',cached_pairs=3,additional_searches=2,
                scheduled_pairs=5,initial_scheduled_pairs=5,
                new_candidate_checkpoint=dict(candidate_checkpoint=str(self.checkpoint),checkpoint_complete=True,
                    checkpointed_pairs=2,checkpoint_binding_sha256=binding_sha),
                incremental_candidate_cache=dict(manifest=str(self.incremental_path),manifest_sha256=digest(self.incremental_path)),
                auto_connectivity=dict(status='search_complete',searches_completed=0,final_pair_count=5,
                    rounds=[dict(completed=0,plan=dict(pairs=[]))],final_diagnosis=dict(pairs=[],status='fixture'))))
        write(self.directory / 'registration_failure.json',self.failure)
        def artifact(name,value):
            path=self.failed/name
            return dict(path=str(path),sha256=write(path,value))
        anchors=artifact('anchors.json',{'stations':[]}); config=artifact('gnss_config.json',{'datum':'CGCS2000'})
        datum=artifact('datum.json',{'confirmed':True})
        self.build = dict(status='failed',stage='registration',output=str(self.failed),gnss_used_for_registration=False,
            parent_build=self.inc['parent_build_report'],parameters=self.fixture.fixture.build['parameters'],
            incremental_candidate_cache=dict(path=str(self.incremental_path),sha256=digest(self.incremental_path)),
            import_report=str(self.fixture.combined),import_report_sha256=digest(self.fixture.combined),
            source_manifest_sha256=self.inc['station_manifest_sha256'],capture_segments=self.segment,
            source_sha256={str(Path(k).relative_to('tools')):v for k,v in self.binding['source_sha256'].items()},
            gnss=dict(anchors=anchors['path'],anchors_sha256=anchors['sha256'],config=config['path'],config_sha256=config['sha256']),
            incremental_build=dict(datum_reclassification=datum),
            commands=[['python','-B','-u',str(self.baseline/'tools/stop_go/register_stations.py'),'--output-dir',str(self.directory)]])
        stage_results={'import_new':{'path':str(self.fixture.combined)},
            'merge_import':{'path':str(self.fixture.combined)},'gnss_anchors':{'path':anchors['path']},
            'capture_segments':{'path':self.segment['path']},'candidate_cache':{'path':str(self.incremental_path)}}
        stages={name:dict(status='complete',inputs={},outputs={result['path']:digest(result['path'])},result=result)
                for name,result in stage_results.items()}
        stages['registration']=dict(status='failed',attempts=[str(self.directory.parent)])
        self.state=dict(schema='stop_go_incremental_build_v1',parent=json.loads(Path(self.build['parent_build']['path']).read_text()),
            input_bindings={self.build['parent_build']['path']:self.build['parent_build']['sha256']},
            source_bindings={str(self.baseline/name):sha for name,sha in self.binding['source_sha256'].items()},stages=stages)
        self.failed_path=self.failed/'build_report.json'
        write(self.failed_path,self.build);write(self.failed/'incremental_state.json',self.state)
        self.project=self.root/'graph-project';shutil.copytree(self.baseline,self.project)
        (self.project/'tools/stop_go/pose_graph_optimizer.py').write_text('def graph():\n    return 2\n')
        (self.project/'tools/stop_go/graph_upgrade_candidate_cache.py').write_text('"""Approved adapter."""\n')
        self.policy=self.root/'graph-policy.json'
        self.write_policy()
        patcher=patch.object(upgrade,'PROJECT',self.project);patcher.start();self.addCleanup(patcher.stop)

    def write_policy(self):
        old,new=migration.source_map(self.baseline),migration.source_map(self.project)
        changed={name:dict(before=old.get(name),after=new.get(name),reason='test approved graph-only change')
                 for name in set(old)|set(new) if old.get(name)!=new.get(name)}
        write(self.policy,dict(schema=upgrade.POLICY_SCHEMA,parent_source_project=str(self.baseline),
            parent_source_sha256=old,current_source_sha256=new,approved_changed_sources=changed))

    def prepare(self):
        return upgrade.prepare_graph_upgrade_cache(self.failed_path,self.root/'upgrade',self.policy)

    def runtime(self,path):
        args=copy.copy(self.args)
        del args.incremental_candidate_cache;del args.incremental_candidate_cache_sha256
        args.output_dir=self.root/'graph-registration'
        args.graph_upgrade_candidate_cache=path;args.graph_upgrade_candidate_cache_sha256=digest(path)
        return args

    def test_prepare_and_exact_readonly_restore_all_old_and_new_rows(self):
        watched=[self.checkpoint/'metadata.json',self.checkpoint/'candidates.jsonl',self.checkpoint/'lock',self.failed_path]
        before={p:(digest(p),p.stat().st_mtime_ns) for p in watched}
        path=self.prepare();manifest=upgrade.verify_graph_upgrade_cache(path,digest(path))
        self.assertEqual((manifest['old_pair_count'],manifest['new_pair_count'],manifest['total_pair_count']),(3,2,5))
        self.assertEqual(manifest['registration_parameters'],self.binding['parameters'])
        args=self.runtime(path);state={'joint_selection':{}}
        with patch.object(upgrade,'_runtime_environment',return_value=self.fixture.fixture.environment), \
             patch.object(incremental,'_runtime_environment',return_value=self.fixture.fixture.environment):
            rows=upgrade.load_graph_upgrade_pairs(reg,self.nodes,self.labels,args,state,NS(verify_visibility=lambda:None))
        self.assertEqual(exact_json(rows[-2:]),exact_json(self.new_rows))
        self.assertEqual(rows[-2]['metrics']['transform'].dtype,np.dtype('float32'))
        self.assertTrue(np.signbit(rows[-2]['metrics']['transform'][1,3]))
        self.assertFalse(rows[-1]['metrics']['accepted'])
        self.assertEqual(len(rows[0]['metrics']['_accepted_hypotheses']),2)
        self.assertEqual(state['joint_selection']['graph_upgrade_candidate_cache']['new_searches'],0)
        self.assertEqual(before,{p:(digest(p),p.stat().st_mtime_ns) for p in watched})

    def test_source_policy_rejects_pair_algorithm_change_even_with_approval(self):
        (self.project/'tools/stop_go/candidate_recovery.py').write_text('changed pair retry\n')
        self.write_policy()
        with self.assertRaisesRegex(ValueError,'pair measurement or unrelated'):
            self.prepare()

    def test_policy_requires_complete_before_after_diff(self):
        policy=json.loads(self.policy.read_text());policy['approved_changed_sources'].pop('tools/stop_go/pose_graph_optimizer.py')
        write(self.policy,policy)
        with self.assertRaisesRegex(ValueError,'complete source diff'):self.prepare()

    def test_adapter_cannot_modify_existing_measurement_function(self):
        old=self.baseline/'tools/stop_go/register_stations.py';new=self.project/'tools/stop_go/register_stations.py'
        text='def main():\n    return 1\ndef measure():\n    return 2\n'
        old.write_text(text);new.write_text(text.replace('return 2','return 3'))
        self.write_policy()
        with self.assertRaisesRegex(ValueError,'outside its entry point'):
            upgrade._policy(self.policy,self.project)

    def test_adapter_entrypoint_change_preserves_other_code(self):
        old=self.baseline/'tools/stop_go/register_stations.py';new=self.project/'tools/stop_go/register_stations.py'
        text='def main():\n    return 1\ndef measure():\n    return 2\n'
        old.write_text(text);new.write_text(text.replace('return 1','return 3'))
        self.write_policy();upgrade._policy(self.policy,self.project)

    def test_incomplete_native_checkpoint_rejected(self):
        lines=(self.checkpoint/'candidates.jsonl').read_bytes().splitlines(keepends=True)
        (self.checkpoint/'candidates.jsonl').write_bytes(lines[0])
        with self.assertRaisesRegex(ValueError,'complete untorn'):self.prepare()

    def test_torn_native_tail_rejected(self):
        with (self.checkpoint/'candidates.jsonl').open('ab') as stream:stream.write(b'{torn')
        with self.assertRaisesRegex(ValueError,'complete untorn'):self.prepare()

    def test_native_schedule_identity_seed_and_old_only_pairs_rejected(self):
        for corruption in ('seed','target_label','old_only'):
            with self.subTest(corruption=corruption):
                altered=copy.deepcopy(self.new_rows)
                if corruption=='seed':altered[0]['metrics']['pair_random_seed']+=1
                elif corruption=='target_label':altered[0]['target_label']='wrong'
                else:altered[0]['target']=0;altered[0]['source']=1
                path=self.root/('invalid-native-'+corruption)
                with CandidateJournal(path,self.binding) as journal:
                    for i,row in enumerate(altered):journal.append(i,row)
                    sha=journal.binding_sha256
                with self.assertRaises(ValueError):
                    upgrade._scan_native(path,sha,self.inc['stations'],3,2)

    def test_runtime_rejects_threshold_capture_and_environment_changes(self):
        path=self.prepare();manifest=json.loads(path.read_text());args=self.runtime(path)
        with patch.object(upgrade,'_runtime_environment',return_value=self.fixture.fixture.environment), \
             patch.object(incremental,'_runtime_environment',return_value=self.fixture.fixture.environment):
            upgrade._check_runtime(manifest,self.inc,args,self.nodes,self.labels)
            args.minimum_fitness=.34
            with self.assertRaisesRegex(ValueError,'minimum_fitness'):
                upgrade._check_runtime(manifest,self.inc,args,self.nodes,self.labels)
            args.minimum_fitness=.35;self.nodes[-1].capture_segment_id='changed'
            with self.assertRaisesRegex(ValueError,'capture segment'):
                upgrade._check_runtime(manifest,self.inc,args,self.nodes,self.labels)
        with patch.object(upgrade,'_runtime_environment',return_value={}):
            with self.assertRaisesRegex(ValueError,'environment'):
                upgrade._check_runtime(manifest,self.inc,args,self.nodes,self.labels)

    def test_changed_journal_or_upstream_artifact_rejected(self):
        path=self.prepare()
        for target in (self.checkpoint/'candidates.jsonl',Path(self.build['gnss']['anchors'])):
            data=target.read_bytes();target.write_bytes(data+b' ')
            with self.assertRaises(ValueError):upgrade.verify_graph_upgrade_cache(path,digest(path))
            target.write_bytes(data)

    def test_parent_command_authority_cannot_be_replaced(self):
        self.state['parent']['commands']=[['fabricated']]
        write(self.failed/'incremental_state.json',self.state)
        with self.assertRaisesRegex(ValueError,'authoritative parent'):self.prepare()

    def test_automatic_measurement_history_not_silently_omitted(self):
        self.failure['joint_selection']['auto_connectivity']['searches_completed']=1
        write(self.directory/'registration_failure.json',self.failure)
        with self.assertRaisesRegex(ValueError,'zero additional'):self.prepare()

    def test_connectivity_must_prove_identical_empty_plan(self):
        path=self.prepare();manifest=json.loads(path.read_text());state={'joint_selection':{},'_graph_upgrade_cache_manifest':manifest}
        args=NS(auto_connectivity=True,height_yaw_candidates=24)
        expected=manifest['original_auto_connectivity']['final_diagnosis']
        with patch('auto_connectivity.plan_connectivity_repairs',return_value=expected):
            upgrade.check_cached_connectivity(self.nodes,[],args,state)
        self.assertTrue(state['joint_selection']['auto_connectivity']['no_new_measurements_verified'])
        with patch('auto_connectivity.plan_connectivity_repairs',return_value={'pairs':[{'target':0,'source':4}]}):
            with self.assertRaisesRegex(ValueError,'new or changed'):
                upgrade.check_cached_connectivity(self.nodes,[],args,state)


class GraphUpgradeAdapterTests(unittest.TestCase):
    def test_joint_dispatch_cannot_search_and_keeps_raw_graph_rejection(self):
        nodes=[NS(index=i,session='run',station_id=str(i),cloud=Path(str(i))) for i in range(2)]
        row=dict(target=0,source=1,kind='fixture',metrics=metrics(0))
        args=NS(graph_upgrade_candidate_cache=Path('cache'),registration_workers=1,coarse_workers=0,
                auto_connectivity=True,output_dir=None,stable_structure_constraints=False,ray_consistency=True)
        state={'attempts':[]}
        def load(*unused):state['joint_selection'].update(scheduled_pairs=1);return [row]
        with patch.object(upgrade,'load_graph_upgrade_pairs',side_effect=load), \
             patch.object(upgrade,'check_cached_connectivity') as check, \
             patch.object(joint,'collect_pair_metrics') as collector, \
             patch('auto_connectivity_runtime.repair_connectivity') as repair, \
             patch.object(joint,'make_model_refiner',return_value='refiner'), \
             patch.object(joint,'make_ray_pose_validator',return_value='raw'), \
             patch('joint_hypotheses.solve_joint',return_value=(None,[],{'status':'raw_rejected'})) as solver:
            result=joint.collect_and_select(NS(attempt_record=lambda *a:{}),nodes,{}, {}, NS(),{},
                {0:'run/0',1:'run/1'},args,state)
        self.assertEqual(result,(None,[]));collector.assert_not_called();repair.assert_not_called();check.assert_called_once()
        self.assertEqual(solver.call_args.kwargs['pose_validator'],'raw')

    def test_cli_requires_bound_package_and_no_parallel_recovery(self):
        base=['register_stations.py','--session','run=/missing','--output-dir','/tmp/unused-graph-upgrade',
              '--graph-upgrade-candidate-cache','/missing']
        valid=['--graph-upgrade-candidate-cache-sha256','0'*64,'--graph-selection','joint','--initialization','overlap',
               '--visibility-source','raw-frames','--ray-consistency']
        for extra,message in [([], 'manifest and SHA256'),(valid+['--no-ray-consistency'],'raw-frame ray'),
                              (valid+['--resume-candidate-checkpoint','/source'],'other recovery modes'),
                              (valid+['--incremental-candidate-cache','/source'],'other recovery modes')]:
            with self.subTest(message=message),patch.object(sys,'argv',base+extra):
                errors=io.StringIO()
                with contextlib.redirect_stderr(errors),self.assertRaises(SystemExit):reg.main()
                self.assertIn(message,errors.getvalue())


if __name__=='__main__':unittest.main()
