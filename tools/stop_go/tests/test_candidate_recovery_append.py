"""Complete-component projection plus separately bound new-session import."""
import copy
import contextlib
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import test_candidate_recovery as fixture
import candidate_recovery as recovery
import joint_registration as joint
from visibility_evidence import object_sha256


class AppendRecoveryTests(unittest.TestCase):
    def station(self, session, name):
        f = self.case
        cloud = f.root/'clouds'/session/(name+'.pcd')
        cloud.parent.mkdir(parents=True, exist_ok=True)
        cloud.write_bytes((session+'/'+name+' unique synthetic geometry').encode())
        source = {'schema_version':1, 'bag':str(f.root/'capture'/session/name),
                  'storage_files_sha256':[{'sha256':fixture.sha(cloud)}],
                  'pointcloud_frame_sha256':[fixture.sha(cloud)],
                  'bag_content_sha256':fixture.sha(cloud),
                  'frame_hash_scope':'all_lidar_messages_before_trimming'}
        station = {'station_id':name, 'physical_station_id':session+'/'+name,
                   'cloud':str(cloud), 'cloud_sha256':fixture.sha(cloud), 'source_provenance':source}
        directory = f.root/'raw'/session/name
        directory.mkdir(parents=True)
        frames=[]
        for index in range(5):
            path=directory/f'frame_{index}.npy'
            np.save(path,np.array([[1.,float(index),.1]]))
            frames.append({'file':path.name,'sha256':fixture.sha(path)})
        sidecar=directory/'visibility.json'
        checksum=fixture.write_json(sidecar,{'schema':'stop_go_raw_visibility_v1',
            'identity':{'session':session,'station_id':name,'physical_station_id':session+'/'+name},
            'geometry_sha256':station['cloud_sha256'], 'source_provenance_sha256':object_sha256(source),
            'bag_content_sha256':source['bag_content_sha256'],'frame_count':5,'frames':frames})
        station['visibility']={'manifest':str(sidecar),'sha256':checksum}
        return station

    def pin_plan(self):
        self.case.args.resume_append_plan_sha256=fixture.write_json(self.plan_path,self.plan)

    def repin_parent(self, audit):
        f=self.case
        failure=json.loads(f.failure_path.read_text())
        failure['joint_selection']['candidate_audit_sha256']=fixture.write_json(f.audit_path,audit)
        failure['joint_selection']['scheduled_pairs']=len(audit['pair_results'])
        f.args.resume_failure_report_sha256=fixture.write_json(f.failure_path,failure)
        self.plan['parent'].update(failure_report_sha256=f.args.resume_failure_report_sha256,
                                  candidate_audit_sha256=fixture.sha(f.audit_path))
        self.pin_plan()

    def setUp(self):
        self.case=fixture.RecoveryTests()
        self.case.setUp()
        self.addCleanup(self.case.doCleanups)
        f=self.case
        self.old_stations=[self.station('run01',f'S{i:04d}') for i in range(4)]
        f.nodes=[SimpleNamespace(index=i,session='run01',station_id=s['station_id'],
                  physical_station_id=s['physical_station_id'],cloud=Path(s['cloud']),order_index=i)
                 for i,s in enumerate(self.old_stations)]
        f.labels={i:'run01/'+s['station_id'] for i,s in enumerate(self.old_stations)}
        original_manifest={'session':'run01','stations':self.old_stations}
        original_hash=fixture.write_json(f.manifest,original_manifest)
        f.args.stable_structure_constraints=True
        f.args.random_seed=17
        f.args.local_neighbor_span=1
        f.args.closed=False
        f.args.minimum_loop_separation=2
        f.args.descriptor_top_k=1
        f.args.descriptor_minimum_similarity=.1
        f.args.bootstrap_top_k=1
        f.args.joint_exhaustive_cross_pairs=100
        f.args.visibility_source='raw-frames'
        f.args._station_manifest_sha256={str(f.manifest):original_hash}
        rows=[]
        for a,b,accepted in [(0,2,True),(2,3,True),(0,3,False),(0,1,False)]:
            metric=fixture.metric(float(a+b))
            metric.update(accepted=accepted,rejection_reasons=[] if accepted else ['fitness'],
                pair_random_seed=joint.pair_random_seed(17,f.labels[a],f.labels[b]))
            if accepted: metric['_accepted_hypotheses']=[fixture.metric(float(a+b)),fixture.metric(float(a+b)+.1)]
            rows.append({'target':a,'source':b,'kind':'sequential','target_label':f.labels[a],
                         'source_label':f.labels[b],'metrics':metric})
        audit={'schema_version':1,'uses_ground_truth':False,'random_seed':17,
               'parameters':recovery._normal(vars(f.args)), 'labels':f.labels,'pair_results':rows,'records':[]}
        audit_hash=fixture.write_json(f.audit_path,audit)
        failure_hash=fixture.write_json(f.failure_path,{'status':'failed','station_poses_exported':False,
            'joint_selection':{'candidate_audit':str(f.audit_path),'candidate_audit_sha256':audit_hash,'scheduled_pairs':4}})
        import_hash=fixture.write_json(f.import_path,{'status':'complete','sessions':[
            {'session':'run01','manifest':str(f.manifest),'stations':4}]})
        build=json.loads(f.build_path.read_text())
        build.update(import_report_sha256=import_hash,source_manifest_sha256={str(f.manifest):original_hash})
        f.args.resume_build_report_sha256=fixture.write_json(f.build_path,build)
        f.args.resume_failure_report_sha256=failure_hash
        self.subset=f.component([0,2,3])
        self.new_stations=[self.station('run03_01',f'S{i:04d}') for i in range(2)]
        self.new_manifest=f.root/'new_import/station_clouds.json'
        new_hash=fixture.write_json(self.new_manifest,{'session':'run03_01','stations':self.new_stations,
            'station_order':[s['station_id'] for s in self.new_stations]})
        self.new_import=f.root/'new_import/import_report.json'
        new_report={'status':'complete','failures':[],'expected_stations':2,'completed_stations':2,'successful_stations':2,
            'sessions':[{'session':'run03_01','manifest':str(self.new_manifest),'stations':2}],
            'bags':[{'session':'run03_01','station_id':s['station_id'],'physical_station_id':s['physical_station_id'],
                     'source_provenance':s['source_provenance'],'processing':{'source_provenance':s['source_provenance']}}
                    for s in self.new_stations]}
        import_hash=fixture.write_json(self.new_import,new_report)
        f.args.session.append(('run03_01',self.new_manifest))
        for station in self.new_stations:
            index=len(f.nodes)
            f.nodes.append(SimpleNamespace(index=index,session='run03_01',station_id=station['station_id'],
                physical_station_id=station['physical_station_id'],cloud=Path(station['cloud']),order_index=index-3))
            f.labels[index]='run03_01/'+station['station_id']
        f.args.stable_structure_constraints=False
        f.args._station_manifest_sha256={str(self.subset):fixture.sha(self.subset),str(self.new_manifest):new_hash}
        self.plan_path=f.root/'append_plan.json'
        self.plan={'schema_version':1,'operation':'append_complete_sessions_to_cached_component',
            'component_anchor':f.args.resume_component,
            'parent':{'build_report_sha256':f.args.resume_build_report_sha256,
                      'failure_report_sha256':failure_hash,'candidate_audit_sha256':audit_hash},
            'append_import':{'report':str(self.new_import),'sha256':import_hash,'sessions':[
                {'session':'run03_01','manifest':str(self.new_manifest),'sha256':new_hash,'station_count':2}]},
            'expected_old_station_count':3,'expected_cached_pair_count':3,'expected_combined_station_count':5,
            'graph_only_changes':{'stable_structure_constraints':{'from':True,'to':False,
                  'reason':'Real roads have different heights; physical surface identity remains unverified.'}}}
        f.args.resume_append_plan=self.plan_path
        self.pin_plan()

    def load(self):
        return self.case.load()

    def test_exact_projection_keeps_rejected_rows_alternatives_seed_and_source(self):
        rows,plans,p=self.load()
        self.assertEqual(plans,[])
        self.assertEqual([(r['target'],r['source']) for r in rows],[(0,1),(1,2),(0,2)])
        self.assertFalse(rows[2]['metrics']['accepted'])
        self.assertEqual(rows[2]['metrics']['rejection_reasons'],['fitness'])
        self.assertEqual(len(rows[0]['metrics']['_accepted_hypotheses']),2)
        self.assertEqual(rows[0]['metrics']['pair_random_seed'],joint.pair_random_seed(17,'run01/S0000','run01/S0002'))
        self.assertEqual(p['component']['excluded_labels'],['run01/S0001'])
        self.assertEqual(p['append']['cached_pair_lineage'][0]['original_indices'],[0,2])
        self.assertEqual(p['append']['cached_pair_lineage'][0]['current_indices'],[0,1])
        self.assertEqual(p['append']['new_station_count'],2)
        self.assertEqual(p['component']['runtime_station_manifest_binding']['combined'],self.case.args._station_manifest_sha256)
        original=json.loads(self.case.audit_path.read_text())['pair_results'][:3]
        for row,old in zip(rows,original):
            self.assertEqual(joint._json_safe(row['metrics']),old['metrics'])
            self.assertEqual(row['kind'],old['kind'])
        recovery.verify_append_inputs(p)

    def test_modified_excluded_original_raw_frame_is_rejected(self):
        path=self.case.root/'raw/run01/S0001/frame_0.npy'
        path.write_bytes(b'changed excluded evidence')
        with self.assertRaises(ValueError): self.load()

    def test_runtime_missing_old_new_or_extra_manifest_is_rejected(self):
        original=copy.deepcopy(self.case.args._station_manifest_sha256)
        for changed in [{str(self.subset):fixture.sha(self.subset)},
                        {str(self.new_manifest):fixture.sha(self.new_manifest)},
                        dict(original,extra='a'*64)]:
            self.case.args._station_manifest_sha256=changed
            with self.assertRaises(ValueError): self.load()
        self.case.args._station_manifest_sha256=original

    def test_append_plan_missing_or_wrong_sha_is_rejected(self):
        for value in [None,'','bad','0'*64]:
            self.case.args.resume_append_plan_sha256=value
            with self.assertRaises(ValueError): self.load()

    def test_new_session_order_or_node_identity_change_is_rejected(self):
        f=self.case
        f.labels[3],f.labels[4]=f.labels[4],f.labels[3]
        with self.assertRaises(ValueError): self.load()

    def test_complete_old_component_cannot_drop_one_more_station(self):
        self.plan['expected_old_station_count']=2
        self.pin_plan()
        with self.assertRaises(ValueError): self.load()

    def test_incomplete_import_or_wrong_count_is_rejected(self):
        report=json.loads(self.new_import.read_text());report['completed_stations']=1
        self.plan['append_import']['sha256']=fixture.write_json(self.new_import,report)
        self.pin_plan()
        with self.assertRaises(ValueError): self.load()

    def test_import_bag_provenance_cannot_differ_from_bound_station(self):
        report=json.loads(self.new_import.read_text());report['bags'][0]['source_provenance']['bag']='/different'
        self.plan['append_import']['sha256']=fixture.write_json(self.new_import,report)
        self.pin_plan()
        with self.assertRaises(ValueError): self.load()

    def test_cached_pair_seed_tampering_rejected_even_after_repin(self):
        audit=json.loads(self.case.audit_path.read_text())
        audit['pair_results'][0]['metrics']['pair_random_seed']+=1
        self.repin_parent(audit)
        with self.assertRaisesRegex(ValueError,'seed differs'): self.load()

    def test_cached_rejection_cannot_be_omitted(self):
        audit=json.loads(self.case.audit_path.read_text());audit['pair_results'].pop(2)
        self.repin_parent(audit)
        with self.assertRaisesRegex(ValueError,'cache counts'): self.load()

    def test_only_explicit_true_to_false_graph_switch_is_allowed(self):
        f=self.case
        original=copy.deepcopy(self.plan['graph_only_changes'])
        for change in [{}, {'maximum_post_translation':{'from':.3,'to':1}},
                       {'stable_structure_constraints':{'from':True,'to':False,'reason':''}}]:
            self.plan['graph_only_changes']=change;self.pin_plan()
            with self.assertRaises(ValueError): self.load()
        self.plan['graph_only_changes']=original;self.pin_plan()
        f.args.minimum_fitness=.1
        with self.assertRaisesRegex(ValueError,'parameters differ'): self.load()

    def test_arbitrary_retry_plan_forbidden_with_append(self):
        self.case.plan([])
        with self.assertRaisesRegex(ValueError,'forbids arbitrary'): self.load()

    def test_numerical_source_change_is_rejected(self):
        (self.case.new_tools/'stop_go/global_candidates.py').write_text('def numerical(): return 8\n')
        with self.assertRaises(ValueError): self.load()

    def test_preverified_old_launcher_and_adapter_are_rechecked_at_final_gate(self):
        f=self.case
        build=json.loads(f.build_path.read_text())
        source=recovery.verify_source_binding(build,f.new_tools)
        helpers=[f.root/'registration_checkpoint_launcher.py',f.root/'run_registration_resource_stage.py']
        for path in helpers: path.write_text('# immutable old execution helper\n')
        source['registration_execution_binding']={'execution_helpers_sha256':{str(path):fixture.sha(path) for path in helpers}}
        # Wrapper-source tests separately verify this initial binding. Here the
        # supplied verified result isolates its required final-gate propagation.
        with patch.object(recovery,'verify_source_binding',return_value=source):
            _,_,provenance=self.load()
        for path in helpers:
            original=path.read_bytes()
            path.write_bytes(original+b'# mutation during new searches\n')
            with self.assertRaises(ValueError): recovery.verify_append_inputs(provenance)
            path.write_bytes(original)

    def execution(self, collector):
        rows,_,p=self.load()
        originals=list(rows)
        cache=SimpleNamespace(descriptor=lambda path:np.array([1.]),verify_visibility=lambda:None)
        reg=SimpleNamespace(descriptor_similarity=lambda left,right:.8)
        state={'joint_selection':{}}
        with patch.object(joint,'collect_pair_metrics',side_effect=collector),contextlib.redirect_stdout(io.StringIO()):
            result=joint.append_session_pair_results(reg,self.case.nodes,cache,{},self.case.labels,
                                                    self.case.args,state,rows,p)
        self.assertIs(result,rows)
        for old,new in zip(originals,result):
            self.assertIs(old,new)
        return result,state,cache

    def test_fake_collector_only_computes_new_pairs_and_preserves_old_objects(self):
        seen=[]
        def collector(reg,cache,args,tasks):
            seen.extend(tasks)
            for task in tasks:
                yield {'accepted':False,'rejection_reasons':['synthetic'],'pair_random_seed':task['seed']}
        result,state,cache=self.execution(collector)
        self.assertEqual(len(seen),7)  # one new within-session plus 3x2 cross pairs
        self.assertEqual(len(result),10)
        self.assertFalse(result[2]['metrics']['accepted'])
        for task in seen:
            self.assertTrue('run03_01' in task['target'] or 'run03_01' in task['source'])
        self.assertEqual(state['joint_selection']['cached_pairs'],3)
        self.assertEqual(state['stable_structure_constraints']['validation'],'not_run')
        self.assertFalse(state['stable_structure_constraints']['applied'])
        self.assertEqual([r['kind'] for r in result[3:]],['sequential']+['cross_session_global']*6)
        # The final visibility hook also protects original excluded evidence.
        (self.case.root/'raw/run01/S0001/frame_0.npy').write_bytes(b'changed after new pairs')
        with self.assertRaises(ValueError): cache.verify_visibility()

    def test_short_long_or_exceptional_collectors_cannot_complete(self):
        def short(reg,cache,args,tasks): return iter([])
        def long(reg,cache,args,tasks): return iter([{}]*(len(tasks)+1))
        def error(reg,cache,args,tasks): raise RuntimeError('collector failed')
        for collector in (short,long,error):
            with self.subTest(collector=collector.__name__),self.assertRaises((ValueError,RuntimeError)):
                self.execution(collector)

    def test_actual_parser_rejects_unbound_append_before_creating_output(self):
        f=self.case
        options=['--session','run01='+str(f.manifest),'--output-dir',str(f.root/'must_not_exist'),
                 '--graph-selection','joint','--initialization','overlap']
        for extra in [['--resume-append-plan',str(self.plan_path)],
                      ['--resume-append-plan-sha256','a'*64],
                      ['--resume-append-plan',str(self.plan_path),'--resume-append-plan-sha256','a'*64]]:
            with patch.object(sys,'argv',['register_stations.py',*options,*extra]),\
                    contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit) as error:
                fixture.reg.main()
            self.assertEqual(error.exception.code,2)
            self.assertFalse((f.root/'must_not_exist').exists())

    def test_actual_parser_main_and_runtime_manifest_union_reach_strict_recovery(self):
        f=self.case
        common=['--graph-selection','joint','--initialization','overlap','--random-seed','17',
                '--ray-consistency','--visibility-source','raw-frames']
        captured=[]
        def capture(args,output,state):
            self.assertTrue(output.is_dir())
            captured.append(args)
            return 0
        with patch.object(sys,'argv',['register_stations.py','--session','run01='+str(f.manifest),
                '--output-dir',str(f.root/'capture_parser'),'--stable-structure-constraints',*common]),\
                patch.object(fixture.reg,'run_registration',side_effect=capture):
            self.assertEqual(fixture.reg.main(),0)
        audit=json.loads(f.audit_path.read_text())
        audit['parameters']=recovery._normal(vars(captured[0]))
        audit['parameters']['_station_manifest_sha256']={str(f.manifest):fixture.sha(f.manifest)}
        # The geometry stub has no thread_policy; run_registration binds {}.
        audit['parameters']['_registration_thread_policy']={}
        self.repin_parent(audit)
        reached=[]
        class StopBeforeNumericalWork(Exception): pass
        def collect(reg,nodes,sessions,physical,cache,priors,labels,args,state):
            reached.append(recovery.load_recovery(args,nodes,labels,f.new_tools))
            self.assertEqual(args._station_manifest_sha256,
                {str(self.subset):fixture.sha(self.subset),str(self.new_manifest):fixture.sha(self.new_manifest)})
            raise StopBeforeNumericalWork('fixture stops before graph')
        # Real main owns its output, then real run_registration populates the
        # runtime union and calls the unchanged joint entry. Only geometry/cache
        # and the graph entry are stubbed; parser/provenance/projection are real.
        argv=['register_stations.py','--session','run01='+str(self.subset),
              '--session','run03_01='+str(self.new_manifest),'--output-dir',str(f.root/'actual_main'),
              '--no-stable-structure-constraints',*common,
              '--resume-candidates',str(f.audit_path),'--resume-build-report',str(f.build_path),
              '--resume-build-report-sha256',f.args.resume_build_report_sha256,
              '--resume-failure-report-sha256',f.args.resume_failure_report_sha256,
              '--resume-component',f.args.resume_component,
              '--resume-append-plan',str(self.plan_path),'--resume-append-plan-sha256',f.args.resume_append_plan_sha256]
        with patch.object(sys,'argv',argv),patch.object(fixture.reg,'CloudCache',return_value=SimpleNamespace()),\
                patch.object(joint,'collect_and_select',side_effect=collect),contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(fixture.reg.main(),1)
        self.assertEqual(len(reached),1)
        self.assertEqual(len(reached[0][0]),3)
        failure=json.loads((f.root/'actual_main/registration_failure.json').read_text())
        self.assertIn('fixture stops',failure['error'])
        self.assertFalse(failure['station_poses_exported'])


if __name__=='__main__':
    unittest.main()
