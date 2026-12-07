import contextlib
import copy
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_graph_recovery as recovery
common = recovery.common


class GraphRecoveryBuildTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name); self.old = self.root/'failed'; self.old.mkdir()
        self.output = self.root/'recovered'; self.policy = self.root/'policy.json'
        common.write_json(self.policy, {'parent_source_project': str(self.root/'archive')})
        self.marker = self.root/'current_source.py'; self.marker.write_text('current graph implementation')
        self.source_patch = patch.object(recovery, 'source_bindings', side_effect=lambda: common.bindings([self.marker]))
        self.source_patch.start(); self.addCleanup(self.source_patch.stop)
        self.rows = [dict(session='old', station_id='S0000', physical_station_id='old/S0000'),
                     dict(session='old', station_id='S0002', physical_station_id='old/S0002'),
                     dict(session='new', station_id='S0000', physical_station_id='new/S0000')]
        self.manifest = self.old/'station_manifest.json'; common.write_json(self.manifest, {'stations': self.rows})
        self.import_path = self.old/'import_report.json'
        common.write_json(self.import_path, {'bags': self.rows, 'sessions': [{'session': 'old'}, {'session': 'new'}]})
        self.config = self.old/'gnss_config.json'; common.write_json(self.config, {'datum':'CGCS2000','datum_reference_epoch':2000.0})
        self.anchors = self.old/'anchors.json'; common.write_json(self.anchors, {'datum':'CGCS2000','stations':[]})
        self.segments = self.old/'segments.json'; common.write_json(self.segments, {'segments':'unchanged'})
        self.datum = self.old/'datum_reclassification.json'
        common.write_json(self.datum, {'original_datum':'WGS84','new_datum':'CGCS2000','physical_conversion':False})
        self.base = self.root/'base.json'; common.write_json(self.base, {'authority':'original completed parent'})
        self.cache = self.old/'incremental_cache.json'; common.write_json(self.cache, {'old':'binding'})
        self.parent = {'station_poses':'/parent/registration/poses.csv', 'map_report':'/parent/maps/map_report.json',
            'commands': [['python','fuse_station_map.py','/parent/registration/poses.csv',
                          '--output-dir','/parent/maps','--minimum-physical-stations','2',
                          '--maximum-static-spread','0.05']]}
        self.geographic = dict(lever_arm=[-2.1,-.32,-.2],maximum_horizontal_rmse=.30,maximum_horizontal_error=.50,
                              maximum_vertical_rmse=.30,maximum_vertical_error=.75)
        self.old_state = dict(schema='stop_go_incremental_build_v1', parent=self.parent,
            request=dict(self.geographic,new_bag_root=str(self.root/'newbags')),
            stages={name:{'status':'complete','producer':'original'} for name in
                    ('import_new','merge_import','gnss_anchors','capture_segments','candidate_cache')})
        self.state_path = self.old/'incremental_state.json'; common.write_json(self.state_path,self.old_state)
        self.failed = dict(status='failed',stage='registration',parameters={'backend':'gpu','output_dir':str(self.old)},
            source_sha256={'stop_go/graph.py':'old_source_hash'}, parent_build=common.bind(self.base),
            incremental_build={'datum_reclassification':common.bind(self.datum)}, import_report=str(self.import_path),
            import_report_sha256=common.build.digest(self.import_path), source_manifest_sha256=common.bindings([self.manifest]),
            capture_segments=common.bind(self.segments), incremental_candidate_cache=common.bind(self.cache),
            gnss={'config':str(self.config),'config_sha256':common.build.digest(self.config),
                  'anchors':str(self.anchors),'anchors_sha256':common.build.digest(self.anchors)},
            validation_backend={'backend':'gpu'}, gnss_used_for_candidate_screening=True)
        self.failed_path=self.old/'build_report.json';common.write_json(self.failed_path,self.failed)
        self.args=SimpleNamespace(failed_build_report=self.failed_path,output_dir=self.output,
                                  compatibility_policy=self.policy,resume=False)
        self.state,self.report=recovery.prepare_state(self.args,self.failed,self.old_state,self.state_path)
        self.runner=recovery.RecoveryRunner(self.output,self.state,self.report,execute=self.execute)
        self.runner.save();self.called=[];self.fail_script=None;self.new_searches=0;self.bad_fusion=False
        self.source_before=common.bindings([p for p in self.old.rglob('*') if p.is_file()])

    def package(self):
        return dict(source_failed_build=common.bind(self.failed_path),failed_state=common.bind(self.state_path),
            upstream_artifacts=dict(import_report=common.bind(self.import_path),capture_segments=common.bind(self.segments),
                gnss_anchors=common.bind(self.anchors),gnss_config=common.bind(self.config),datum_reclassification=common.bind(self.datum)),
            station_manifest_sha256=common.bindings([self.manifest]),old_pair_count=1,new_pair_count=2,total_pair_count=3,
            labels=[common.label(row) for row in self.rows], native_checkpoint={'path':'/original/checkpoint','records':2},
            reused_stages=copy.deepcopy(self.old_state['stages']),
            registration_command=['/usr/bin/python3','-B','-u','/original/register_stations.py',
                '--output-dir',str(self.old/'registration'),'--session','old='+str(self.manifest),
                '--incremental-candidate-cache',str(self.cache),'--incremental-candidate-cache-sha256',common.build.digest(self.cache),
                '--backend','gpu','--validation-backend','cuda-f64','--minimum-fitness','0.35',
                '--maximum-rmse','0.25','--level-prior-deg','0','--graph-selection','joint',
                '--require-cross-session-redundancy'])

    def prepare_cache(self, failed, directory, policy):
        common.verify_bindings(self.source_before)
        directory.mkdir();path=directory/'manifest.json';common.write_json(path,self.package());return path

    def verify_cache(self,path,expected_sha256=None,current_project=None):
        self.assertEqual(expected_sha256,common.build.digest(path));common.verify_bindings(self.source_before)
        return recovery.read(path)

    def run_pipeline(self):
        module=SimpleNamespace(prepare_graph_upgrade_cache=self.prepare_cache,verify_graph_upgrade_cache=self.verify_cache)
        with patch.dict(sys.modules,{'graph_upgrade_candidate_cache':module}),contextlib.redirect_stdout(io.StringIO()):
            recovery.execute_pipeline(self.args,self.state,self.report,self.runner)

    def execute(self,command,log):
        script=Path(command[3]).name;self.called.append(script);args=command[4:];log.write_text('mock execution')
        def get(flag):return args[args.index(flag)+1]
        if self.fail_script==script:
            Path(get('--output-dir') if '--output-dir' in args else get('--output')).parent.mkdir(parents=True,exist_ok=True)
            return 1
        if script=='register_stations.py':
            self.assertNotIn('--incremental-candidate-cache',args);self.assertNotIn('--resume-candidate-checkpoint',args)
            self.assertIn('--graph-upgrade-candidate-cache',args);self.assertIn('--require-cross-session-redundancy',args)
            self.assertEqual(get('--backend'),'gpu');self.assertEqual(get('--validation-backend'),'cuda-f64')
            self.assertEqual(get('--minimum-fitness'),'0.35');self.assertEqual(get('--maximum-rmse'),'0.25')
            target=Path(get('--output-dir'));target.mkdir(exist_ok=False)
            common.write_json(target/'registration_report.json',dict(optimizer_success=True,nodes=3,
                station_manifest_sha256=self.failed['source_manifest_sha256'],
                joint_selection={'graph_upgrade_candidate_cache':dict(total_pair_count=3,restored_pair_count=3,new_searches=self.new_searches)}))
            with (target/'station_poses.csv').open('w') as stream:
                writer=csv.DictWriter(stream,fieldnames=['node_id','session','station_id','physical_station_id']);writer.writeheader()
                for i,row in enumerate(self.rows):writer.writerow(dict(node_id=i,**row))
        elif script=='fuse_station_map.py':
            self.assertEqual(get('--maximum-static-spread'),'0.05');self.assertEqual(get('--minimum-physical-stations'),'2')
            target=Path(get('--output-dir'));target.mkdir();cloud=target/'static.pcd';cloud.write_text('new recovered map')
            common.write_json(target/'map_report.json',dict(status='complete',quality_passed=not self.bad_fusion,
                station_poses=args[0],station_poses_sha256=common.build.digest(args[0]),files={'static_map':str(cloud)}))
        elif script=='gnss_georeference.py':
            self.assertEqual(get('--anchors'),str(self.anchors))
            self.assertEqual(args[args.index('--lever-arm')+1:args.index('--lever-arm')+4],['-2.1','-0.32','-0.2'])
            self.assertEqual(get('--maximum-horizontal-rmse'),'0.3');self.assertEqual(get('--maximum-horizontal-error'),'0.5')
            self.assertEqual(get('--maximum-vertical-rmse'),'0.3');self.assertEqual(get('--maximum-vertical-error'),'0.75')
            target=Path(get('--output'));common.write_json(target,dict(accepted=True,status='accepted',datum='CGCS2000',
                bindings={'station_poses':common.bind(get('--poses')),'anchors':common.bind(self.anchors),'static_map':common.bind(get('--map-file'))}))
            common.write_json(target.with_name('georeference_report.json'),{})
        else:self.fail('unexpected script '+script)
        return 0

    def test_full_chain_reuses_original_upstream_and_preserves_producer(self):
        self.run_pipeline();self.assertEqual(self.called,['register_stations.py','fuse_station_map.py','gnss_georeference.py'])
        self.assertEqual(self.report['status'],'georeferenced_candidate_map_complete');self.assertEqual(self.report['stage'],'complete')
        self.assertEqual(self.report['gnss'],self.failed['gnss']);self.assertEqual(self.report['recovered_source_sha256'],self.failed['source_sha256'])
        self.assertEqual(self.report['reused_upstream_stages'],self.old_state['stages'])
        self.assertNotIn('import_new',self.state['stages']);self.assertFalse((self.output/'incremental_state.json').exists())
        self.assertFalse(self.report['release_approved']);self.assertEqual(self.report['independent_validation'],'not_run')
        self.assertFalse(self.report['gnss_used_for_registration']);common.verify_bindings(self.source_before)

    def test_completed_stages_resume_without_any_child_rerun(self):
        self.run_pipeline();self.run_pipeline();self.assertEqual(len(self.called),3)

    def test_registration_failure_blocks_remaining_stages_and_gets_new_output(self):
        self.fail_script='register_stations.py'
        with self.assertRaisesRegex(RuntimeError,'registration failed'):self.run_pipeline()
        self.assertEqual(self.called,['register_stations.py'])
        self.fail_script=None;self.run_pipeline()
        attempts=self.state['stages']['registration']['attempts'];self.assertEqual(len(attempts),2)
        self.assertNotEqual(attempts[0],attempts[1]);common.verify_bindings(self.source_before)

    def test_any_new_search_claim_blocks_fusion(self):
        self.new_searches=1
        with self.assertRaisesRegex(ValueError,'zero new searches'):self.run_pipeline()
        self.assertEqual(self.called,['register_stations.py'])

    def test_fusion_failure_blocks_geo_and_resumes_only_fusion(self):
        self.bad_fusion=True
        with self.assertRaisesRegex(ValueError,'fusion quality gates failed'):self.run_pipeline()
        self.assertNotIn('gnss_georeference.py',self.called)
        self.bad_fusion=False;self.run_pipeline();self.assertEqual(self.called.count('register_stations.py'),1)
        self.assertEqual(len(self.state['stages']['fusion']['attempts']),2)

    def test_source_anchor_tamper_refuses_cached_stage_resume(self):
        self.run_pipeline();self.anchors.write_text('{}')
        with self.assertRaisesRegex(ValueError,'bound file changed'):self.run_pipeline()
        self.assertEqual(len(self.called),3)

    def test_same_source_resume_and_current_source_change_refusal(self):
        self.args.resume=True
        restored,unused=recovery.prepare_state(self.args,self.failed,self.old_state,self.state_path)
        self.assertEqual(restored['schema'],recovery.SCHEMA)
        self.marker.write_text('another source')
        with self.assertRaisesRegex(ValueError,'sources changed'):
            recovery.prepare_state(self.args,self.failed,self.old_state,self.state_path)

    def test_different_geographic_lineage_binding_refused(self):
        data=self.package();data['upstream_artifacts']['gnss_config']['sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'gnss_config'):
            recovery.check_manifest_lineage(data,self.args,self.state,self.report)

    def test_source_must_be_registration_failure_with_completed_upstream(self):
        self.failed['stage']='fusion';common.write_json(self.failed_path,self.failed)
        with self.assertRaisesRegex(ValueError,'registration failure'):recovery.failed_inputs(self.args)


if __name__=='__main__':
    unittest.main()
