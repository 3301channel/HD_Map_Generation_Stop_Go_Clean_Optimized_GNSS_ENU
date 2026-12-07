import argparse
import csv
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_incremental_map as inc


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.input = self.root / 'input'; self.input.write_text('original')
        self.state = {'stages': {}}; self.report = {'commands': []}
        self.runner = inc.StageRunner(self.root, self.state, self.report)

    def action(self, work):
        p = work / 'result'; p.write_text('complete')
        return {'path': str(p)}, [p]

    def test_completed_reused_only_when_inputs_and_outputs_match(self):
        result = self.runner.phase('one', [self.input], self.action)
        self.assertEqual(result, self.runner.phase('one', [self.input], lambda p: self.fail('reran')))
        Path(result['path']).write_text('tampered')
        with self.assertRaisesRegex(ValueError, 'bound file changed'):
            self.runner.phase('one', [self.input], self.action)

    def test_input_change_rejected_before_rerun(self):
        self.runner.phase('one', [self.input], self.action)
        self.input.write_text('changed')
        with self.assertRaisesRegex(ValueError, 'input binding changed'):
            self.runner.phase('one', [self.input], self.action)

    def test_failed_stage_retains_previous_attempt(self):
        workspaces = []
        def failed(work):
            workspaces.append(work); (work/'checkpoint').write_text('exact pairs')
            raise RuntimeError('interrupt')
        with self.assertRaises(RuntimeError):
            self.runner.phase('registration', [self.input], failed)
        def resumed(work):
            self.assertNotEqual(work, workspaces[0]); self.assertEqual((workspaces[0]/'checkpoint').read_text(), 'exact pairs')
            return self.action(work)
        self.runner.phase('registration', [self.input], resumed)
        self.assertEqual(len(self.state['stages']['registration']['attempts']), 2)

    def test_interrupted_fusion_uses_new_attempt_and_keeps_old(self):
        def failed(work):
            (work/'partial_cloud').write_text('partial'); raise RuntimeError('interrupt')
        with self.assertRaises(RuntimeError):
            self.runner.phase('fusion', [self.input], failed)
        self.runner.phase('fusion', [self.input], self.action)
        paths = self.state['stages']['fusion']['attempts']
        self.assertEqual(len(paths), 2); self.assertTrue((Path(paths[0])/'partial_cloud').is_file())

    def test_registration_repeated_attempt_logs_do_not_overwrite(self):
        work = self.root/'logs'; work.mkdir()
        self.runner.execute = lambda command, log: (log.write_text('ok') and 0)
        self.runner.run('registration', 'register_stations.py', [], work)
        self.runner.run('registration', 'register_stations.py', [], work)
        logs = self.report['stage_logs']['registration']
        self.assertEqual(len(set(logs)), 2)


class MergeTests(unittest.TestCase):
    def row(self, session, station, content):
        return dict(session=session, station_id=station, physical_station_id=session+'/'+station,
                    bag='/source/'+session+'/'+station, lidar_topic='/points',
                    source_provenance={'bag_content_sha256': content})

    def test_append_keeps_gapped_old_ids_and_manifest_paths(self):
        with tempfile.TemporaryDirectory() as root:
            old = dict(bags=[self.row('old','S0000','a'),self.row('old','S0002','b')],
                       sessions=[{'session':'old','manifest':'/immutable/old.json','stations':2}])
            new = dict(bags=[self.row('new','S0000','c')], sessions=[{'session':'new','manifest':'/new.json','stations':1}])
            path, capture = inc.merge_imports(old,new,Path(root))
            merged=json.loads(path.read_text())
            self.assertEqual(merged['bags'][:2],old['bags']);self.assertEqual(merged['sessions'][0],old['sessions'][0])
            self.assertEqual([r['station_id'] for r in merged['bags']],['S0000','S0002','S0000'])
            self.assertEqual(merged['capture_manifest'],inc.bind(capture))

    def test_duplicate_bag_content_rejected(self):
        old=dict(bags=[self.row('old','S0000','same')],sessions=[{'session':'old'}])
        new=dict(bags=[self.row('new','S0000','same')],sessions=[{'session':'new'}])
        with self.assertRaisesRegex(ValueError,'duplicate bag contents'):
            inc.merge_imports(old,new,Path('/unused'))

    def test_replay_keeps_gates_and_removes_old_cache(self):
        old=['--session','old=/old.json','--minimum-fitness','.35','--migrated-candidate-cache','/old',
             '--migrated-candidate-cache-sha256','hash','--require-cross-session-redundancy']
        changed=inc.replace_arguments(old,{'--session':['old=/old.json','new=/new.json']},
            remove=('--migrated-candidate-cache','--migrated-candidate-cache-sha256'))
        self.assertIn('--require-cross-session-redundancy',changed)
        self.assertEqual(changed[changed.index('--minimum-fitness')+1],'.35')
        self.assertEqual(changed.count('--session'),2);self.assertNotIn('/old',changed)

    def test_command_selection_uses_final_output_and_deduplicates_resume(self):
        good=['python','register_stations.py','--output-dir','/done/registration','--minimum-fitness','.35']
        old=['python','register_stations.py','--output-dir','/failed/registration','--minimum-fitness','.35']
        parent={'station_poses':'/done/registration/station_poses.csv','commands':[old,good,good]}
        self.assertEqual(inc.recorded_arguments(parent,'register_stations.py'),good[2:])

    def test_output_overlap_refused_before_lock_or_directory_write(self):
        with tempfile.TemporaryDirectory() as root:
            root=Path(root);parent=root/'parent';parent.mkdir()
            imported=parent/'import.json'
            inc.write_json(imported,{'bags':[{'bag':str(root/'raw')}],'sessions':[{'manifest':str(parent/'stations.json')}]})
            report=parent/'build_report.json';inc.write_json(report,{'import_report':str(imported),'files':{},'gnss':{}})
            args=SimpleNamespace(output_dir=parent/'nested'/'result',parent_build_report=report,new_bag_root=root/'newraw')
            before=set(parent.iterdir())
            with self.assertRaisesRegex(ValueError,'overlaps'):
                inc.validate_output_location(args)
            self.assertEqual(before,set(parent.iterdir()))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.output=self.root/'new';self.output.mkdir()
        self.old=self.root/'old';self.old.mkdir()
        self.old_rows=[self.row('old','S0000','a'),self.row('old','S0002','b')]
        self.new_rows=[self.row('new','S0000','c')]
        self.old_manifest=self.old/'stations.json';inc.write_json(self.old_manifest,{})
        self.parent_import=self.old/'import_report.json'
        inc.write_json(self.parent_import,dict(status='complete',bags=self.old_rows,
            sessions=[dict(session='old',manifest=str(self.old_manifest),stations=2)]))
        self.parent_path=self.old/'build_report.json';inc.write_json(self.parent_path,{})
        self.policy=self.root/'policy.json';inc.write_json(self.policy,{})
        config=self.output/'config.json';inc.write_json(config,dict(datum='CGCS2000'))
        capture=self.output/'capture.json';inc.write_json(capture,{})
        params=vars(inc.build.parser().parse_args(['--output-dir','/unused']))
        params={k:str(v) if isinstance(v,Path) else v for k,v in params.items()}
        params.update(backend='cpu')
        self.parent=dict(parameters=params,import_report=str(self.parent_import),
            station_poses='/old/registration/poses.csv',commands=[
                ['/usr/bin/python3','register_stations.py','--session','old='+str(self.old_manifest),
                 '--output-dir','/old/registration','--graph-selection','joint','--minimum-fitness','0.35',
                 '--migrated-candidate-cache','/old/cache','--migrated-candidate-cache-sha256','oldhash'],
                ['/usr/bin/python3','fuse_station_map.py','/old/registration/poses.csv','--output-dir','/old/maps',
                 '--minimum-physical-stations','2']])
        self.state=dict(parent=self.parent,new_records=[],new_capture_manifest=str(capture),gnss_config=str(config),
                        stages={},input_bindings={},source_bindings={})
        self.report=dict(commands=[],parameters={},gnss=dict(config=str(config),config_sha256=inc.build.digest(config)),
                         incremental_build={},validation_stages={},stage_reuse={},release_approved=False,independent_validation='not_run')
        self.args=SimpleNamespace(output_dir=self.output,parent_build_report=self.parent_path,compatibility_policy=self.policy,
            lever_arm=[-2.1,-.32,-.2],maximum_horizontal_rmse=.30,maximum_horizontal_error=.50,
            maximum_vertical_rmse=.30,maximum_vertical_error=.75)
        self.called=[];self.fail=None;self.bad_fusion=False
        self.runner=inc.StageRunner(self.output,self.state,self.report,execute=self.fake_execute)

    def row(self,session,station,content):
        return dict(session=session,station_id=station,physical_station_id=session+'/'+station,bag='/bag/'+session+'/'+station,
                    lidar_topic='/points',source_file_snapshot={},source_provenance={'bag_content_sha256':content})

    def fake_execute(self,command,log):
        script=Path(command[3]).name;self.called.append(script);log.write_text('mock subprocess')
        args=command[4:]
        def get(flag):return args[args.index(flag)+1]
        if self.fail==script:
            if script=='register_stations.py':
                checkpoint=Path(get('--output-dir'))/'candidate_checkpoint';checkpoint.mkdir(parents=True)
                for name in ('metadata.json','candidates.jsonl','lock'):(checkpoint/name).write_text('native test evidence')
            return 1
        if script=='import_vehicle_bags.py':
            target=Path(get('--output-dir'));target.mkdir();manifest=target/'manifest.json';inc.write_json(manifest,{})
            inc.write_json(target/'import_report.json',dict(status='complete',bags=self.new_rows,
                sessions=[dict(session='new',manifest=str(manifest),stations=1)]))
        elif script=='gnss_station_anchors.py':
            target=Path(get('--output-dir'));target.mkdir();imported=json.loads(Path(get('--import-report')).read_text())
            inc.write_json(target/'anchors.json',dict(stations=[dict(row,eligible=True) for row in imported['bags']],
                import_report_sha256=inc.build.digest(get('--import-report')),config_sha256=inc.build.digest(get('--config')),
                datum='CGCS2000'))
        elif script=='capture_segments.py':
            inc.write_json(Path(get('--output')),dict(bindings={'import_report':inc.bind(get('--import-report'))}))
        elif script=='register_stations.py':
            target=Path(get('--output-dir'));target.mkdir(exist_ok=False)
            if self.called.count('register_stations.py')>1:
                checkpoint=Path(get('--resume-candidate-checkpoint'))
                self.assertIn('attempt_000',str(checkpoint));self.assertIn('attempt_001',str(target))
                self.assertEqual((checkpoint/'candidates.jsonl').read_text(),'native test evidence')
            self.assertNotIn('--migrated-candidate-cache',args)
            self.assertEqual(get('--minimum-fitness'),'0.35')
            inc.write_json(target/'registration_report.json',dict(optimizer_success=True,nodes=3,
                station_manifest_sha256=self.report['source_manifest_sha256']))
            with (target/'station_poses.csv').open('w') as f:
                writer=csv.DictWriter(f,fieldnames=['node_id','session','station_id','physical_station_id']);writer.writeheader()
                for i,row in enumerate(self.old_rows+self.new_rows):writer.writerow(dict(node_id=i,**{k:row[k] for k in writer.fieldnames[1:]}))
        elif script=='fuse_station_map.py':
            target=Path(get('--output-dir'));target.mkdir();cloud=target/'map.pcd';cloud.write_text('new map')
            inc.write_json(target/'map_report.json',dict(status='complete',quality_passed=not self.bad_fusion,
                station_poses=args[0],station_poses_sha256=inc.build.digest(args[0]),files={'static_map':str(cloud)}))
        elif script=='gnss_georeference.py':
            self.assertEqual(get('--maximum-horizontal-rmse'),'0.3');self.assertEqual(get('--maximum-horizontal-error'),'0.5')
            self.assertEqual(args[args.index('--lever-arm')+1:args.index('--lever-arm')+4],['-2.1','-0.32','-0.2'])
            p=Path(get('--output'));inc.write_json(p,dict(accepted=True,status='accepted',datum='CGCS2000',
                bindings={'station_poses':inc.bind(get('--poses')),'anchors':inc.bind(get('--anchors')),'static_map':inc.bind(get('--map-file'))}))
            inc.write_json(p.with_name('georeference_report.json'),{})
        else:self.fail('unexpected script '+script)
        return 0

    def run_pipeline(self):
        def evidence(path):
            data=json.loads(Path(path).read_text())
            return data,inc.bindings([path,*[s['manifest'] for s in data['sessions']]])
        def cache(parent,imported,target,policy):
            target.mkdir();p=target/'manifest.json';inc.write_json(p,{});return p
        with patch.object(inc,'imported_evidence',side_effect=evidence),patch.object(inc,'check_snapshots'),\
             patch.dict(sys.modules,{'incremental_candidate_cache':SimpleNamespace(prepare_incremental_cache=cache)}):
            inc.execute_pipeline(self.args,self.state,self.report,self.runner)

    def test_complete_chain_old_inputs_unchanged_then_exact_stage_resume(self):
        before=inc.bindings([self.parent_import,self.old_manifest,self.parent_path])
        self.run_pipeline()
        self.assertEqual(self.report['stage'],'complete');self.assertEqual(self.report['status'],'georeferenced_candidate_map_complete')
        self.assertFalse(self.report['release_approved']);self.assertEqual(self.report['independent_validation'],'not_run')
        self.assertIn('CGCS2000',self.report['coordinate_frame']);self.assertEqual(len(self.called),6)
        self.run_pipeline();self.assertEqual(len(self.called),6);inc.verify_bindings(before)

    def test_registration_failure_blocks_fusion_and_georeference(self):
        self.fail='register_stations.py'
        with self.assertRaisesRegex(RuntimeError,'registration failed'):self.run_pipeline()
        self.assertNotIn('fuse_station_map.py',self.called);self.assertNotIn('gnss_georeference.py',self.called)
        self.fail=None;self.run_pipeline()
        self.assertEqual(self.called.count('import_vehicle_bags.py'),1)
        self.assertEqual(len(self.state['stages']['registration']['attempts']),2)

    def test_fusion_gate_failure_blocks_geographic_acceptance(self):
        self.bad_fusion=True
        with self.assertRaisesRegex(ValueError,'fusion quality gates failed'):self.run_pipeline()
        self.assertNotIn('gnss_georeference.py',self.called)
        self.bad_fusion=False;self.run_pipeline()
        self.assertEqual(self.called.count('register_stations.py'),1)
        self.assertEqual(len(self.state['stages']['fusion']['attempts']),2)


if __name__=='__main__':
    unittest.main()
