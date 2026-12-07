"""Exact old-pair retention plus durable, append-only new candidate searches."""
import argparse
import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import incremental_candidate_cache as inc
import candidate_cache_migration as migration
import checkpoint_collection as checkpoint
import joint_registration as joint
import register_stations as reg
from candidate_journal import exact_json
from validation_provenance import digest
from visibility_evidence import object_sha256
import test_candidate_cache_migration as migration_fixture
from test_candidate_cache_migration import write, metrics
from test_auto_connectivity import nodes as planner_nodes, row as planner_row
from auto_connectivity import plan_connectivity_repairs


class IncrementalCacheTests(unittest.TestCase):
    def setUp(self):
        self.fixture = migration_fixture.MigrationTests(methodName='runTest')
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        f = self.fixture
        self.root = f.root
        self.old_path = f.prepare()
        self.old = json.loads(self.old_path.read_text())
        self.project = self.root / 'new-project'
        code = self.project / 'tools/stop_go/register_stations.py'
        code.parent.mkdir(parents=True)
        code.write_text('approved new adapter\n')
        self.policy = self.root / 'incremental-policy.json'
        write(self.policy, dict(schema=inc.POLICY_SCHEMA,
            current_source_sha256=migration.source_map(self.project), parent_source_sha256=f.sources,
            parent_source_project=str(f.project), approved_changes=['append-only candidate adapter']))
        registration = self.root / 'completed/registration.json'
        registration_sha = write(registration, dict(optimizer_success=True, nodes=3,
            station_manifest_sha256=self.old['station_manifest_sha256'],
            joint_selection=dict(cached_pairs=3, scheduled_pairs=3, additional_searches=0,
                cache_migration=dict(manifest=str(self.old_path), manifest_sha256=digest(self.old_path)),
                auto_connectivity=dict(searches_completed=0))))
        self.parent = self.root / 'completed/build_report.json'
        self.parent_value = dict(stage='complete', status='georeferenced_candidate_map_complete', stations=3,
            cache_migration=dict(path=str(self.old_path), sha256=digest(self.old_path)),
            source_sha256=f.build['source_sha256'],
            import_report=self.old['filtered_import_report']['path'],
            import_report_sha256=self.old['filtered_import_report']['sha256'],
            source_manifest_sha256=self.old['station_manifest_sha256'],
            registration_report=str(registration), registration_report_sha256=registration_sha)
        write(self.parent, self.parent_value)
        imported = json.loads(Path(self.parent_value['import_report']).read_text())
        added = []
        for number in range(2):
            station = copy.deepcopy(f.stations[1])
            sid = f'N{number:04}'
            station.update(station_id=sid, physical_station_id='new/' + sid)
            cloud = self.root / 'new' / (sid + '.pcd'); cloud.parent.mkdir(exist_ok=True)
            cloud.write_text('new unique cloud ' + sid)
            station.update(cloud=str(cloud), cloud_sha256=digest(cloud))
            provenance = station['source_provenance']
            provenance.update(bag=str(self.root / 'bags' / sid),
                bag_content_sha256=hashlib.sha256(sid.encode()).hexdigest())
            raw = json.loads(Path(station['visibility']['manifest']).read_text())
            raw.update(identity=dict(session='new', station_id=sid, physical_station_id='new/' + sid),
                       geometry_sha256=station['cloud_sha256'],
                       source_provenance_sha256=object_sha256(provenance),
                       bag_content_sha256=provenance['bag_content_sha256'])
            folder = self.root / 'new/visibility' / sid; folder.mkdir(parents=True)
            original_folder = Path(station['visibility']['manifest']).parent
            for frame in raw['frames']:
                (folder / frame['file']).write_bytes((original_folder / frame['file']).read_bytes())
            raw_path = folder / 'visibility.json'
            station['visibility'] = dict(manifest=str(raw_path), sha256=write(raw_path, raw))
            added.append(station)
            imported['bags'].append(dict(session='new', station_id=sid, physical_station_id='new/' + sid,
                bag=provenance['bag'], source_provenance=provenance, processing=dict(source_provenance=provenance)))
        new_manifest = self.root / 'new/stations.json'
        write(new_manifest, dict(session='new', stations=added, station_order=[s['station_id'] for s in added]))
        imported['sessions'].append(dict(session='new', manifest=str(new_manifest), stations=2))
        capture = self.root / 'combined/capture.json'
        capture_sha = write(capture, dict(bags=[{k: b[k] for k in ('bag','session','station_id','physical_station_id')}
                                              for b in imported['bags']]))
        imported['capture_manifest'] = dict(path=str(capture), sha256=capture_sha)
        self.combined = self.root / 'combined/import.json'
        write(self.combined, imported)
        self.patch_project = patch.object(inc, 'PROJECT', self.project)
        self.patch_project.start(); self.addCleanup(self.patch_project.stop)

    def prepare(self):
        return inc.prepare_incremental_cache(self.parent, self.combined, self.root / 'incremental', self.policy)

    def runtime(self, path):
        manifest = json.loads(path.read_text())
        args = argparse.Namespace(**copy.deepcopy(self.fixture.parameters))
        imported = json.loads(self.combined.read_text())
        args.session = [(s['session'], Path(s['manifest'])) for s in imported['sessions']]
        args._station_manifest_sha256 = manifest['station_manifest_sha256']
        args.incremental_candidate_cache = path
        args.incremental_candidate_cache_sha256 = digest(path)
        args.output_dir = self.root / 'search-first'
        args.candidate_checkpoint_dir = None
        args.resume_candidate_checkpoint = None
        nodes = [NS(index=i, session=s['session'], station_id=s['station_id'],
                 physical_station_id=s['physical_station_id'], cloud=Path(s['cloud']),
                 visibility_record={k:v for k,v in s.items() if k != 'session'},
                 manifest_dir=Path(s['cloud']).parent, order_index=i)
                 for i,s in enumerate(manifest['stations'])]
        return manifest, args, nodes, dict(enumerate(manifest['labels']))

    def test_prepare_keeps_old_prefix_and_read_only_journal_reference(self):
        before = {p: (p.stat().st_mtime_ns, digest(p)) for p in self.old_path.parent.rglob('*') if p.is_file()}
        path = self.prepare()
        manifest, old = inc.verify_incremental_cache(path, digest(path))
        self.assertEqual(manifest['stations'][:3], self.old['retained_stations'])
        self.assertEqual((manifest['old_station_count'], manifest['old_pair_count'], manifest['old_attempt_count']), (3,3,5))
        self.assertEqual(list(path.parent.iterdir()), [path])
        self.assertEqual(old['candidate_journal'], self.old['candidate_journal'])
        self.assertEqual(before, {p: (p.stat().st_mtime_ns, digest(p)) for p in before})

    def test_old_exact_failures_retries_preserved_new_only_checkpoint_resume(self):
        path = self.prepare()
        manifest, args, nodes, labels = self.runtime(path)
        full = [(nodes[a],nodes[b],'fixture',.5) for a,b in [(0,1),(1,2),(0,3),(3,4)]]
        measured = []
        def collector(registration, cache, runtime, tasks):
            for task in tasks:
                measured.append((task['target'],task['source']))
                yield metrics(task['seed'], x=9)
        binding = {'stable_test_binding': digest(path)}
        def collect(runtime, state):
            cache = NS(descriptor=lambda p: [1.], verify_visibility=lambda: None)
            return inc.collect_incremental_pairs(reg, nodes, {}, {}, cache, {}, labels, runtime, state, collector)
        with patch.object(inc, '_runtime_environment', return_value=self.fixture.environment), \
             patch.object(joint, 'pair_schedule', return_value=full), \
             patch.object(checkpoint, 'make_binding', return_value=binding):
            state = {'joint_selection': {}}
            stream = collect(args, state)
            original = [next(stream) for _ in range(4)]
            stream.close()
            self.assertEqual(len(measured), 1)
            source = args.output_dir / 'candidate_checkpoint'
            before = {p: (p.stat().st_mtime_ns, digest(p)) for p in source.iterdir()}
            resumed = copy.copy(args); resumed.output_dir = self.root / 'search-resumed'
            resumed.resume_candidate_checkpoint = source
            resumed_state = {'joint_selection': {}}
            rows = list(collect(resumed, resumed_state))
        self.assertEqual(len(measured), 2)
        self.assertEqual([(r['target'],r['source']) for r in rows], [(0,1),(0,2),(1,2),(0,3),(3,4)])
        self.assertEqual(exact_json(rows[:4]), exact_json(original))
        self.assertFalse(rows[1]['metrics']['accepted'])
        for candidate in rows[0]['metrics']['_accepted_hypotheses']:
            self.assertEqual(candidate['transform'].dtype, np.dtype('float32'))
            self.assertTrue(np.signbit(candidate['transform'][1,3]))
        self.assertEqual(resumed_state['joint_selection']['cached_pairs'],3)
        self.assertEqual(resumed_state['joint_selection']['new_candidate_checkpoint']['cached_pairs'],1)
        self.assertEqual(before, {p: (p.stat().st_mtime_ns, digest(p)) for p in before})

    def test_changed_cloud_raw_policy_or_parent_is_rejected(self):
        path = self.prepare()
        manifest = json.loads(path.read_text())
        for target in (Path(manifest['stations'][-1]['cloud']), self.parent, self.policy,
                       Path(manifest['stations'][-1]['visibility']['manifest'])):
            with self.subTest(path=target):
                data = target.read_bytes(); target.write_bytes(data+b' ')
                with self.assertRaises(ValueError):
                    inc.verify_incremental_cache(path, digest(path))
                target.write_bytes(data)

    def test_reordered_old_prefix_rejected(self):
        data = json.loads(self.combined.read_text())
        path = Path(data['sessions'][0]['manifest'])
        station = json.loads(path.read_text()); station['station_order'].reverse(); write(path,station)
        with self.assertRaises(ValueError): self.prepare()

    def test_policy_cannot_approve_unknown_current_code(self):
        (self.project / 'tools/stop_go/extra.py').write_text('unexpected source')
        with self.assertRaisesRegex(ValueError,'current sources'):
            inc.validate_parent_compatibility(self.parent,self.policy)

    def test_unknown_parent_or_additional_measurements_rejected_early(self):
        original = copy.deepcopy(self.parent_value)
        self.parent_value.pop('cache_migration'); write(self.parent,self.parent_value)
        with self.assertRaisesRegex(ValueError,'unsupported incremental parent'):
            inc.validate_parent_compatibility(self.parent,self.policy)
        report = Path(original['registration_report']); data=json.loads(report.read_text())
        data['joint_selection']['auto_connectivity']['searches_completed']=1
        original['registration_report_sha256']=write(report,data); write(self.parent,original)
        with self.assertRaisesRegex(ValueError,'additional measurements'):
            inc.validate_parent_compatibility(self.parent,self.policy)

    def test_runtime_rejects_threshold_and_environment_changes(self):
        path=self.prepare(); manifest,args,nodes,labels=self.runtime(path)
        with patch.object(inc,'_runtime_environment',return_value=self.fixture.environment):
            inc._check_runtime(manifest,args,nodes,labels)
            args.minimum_fitness=.34
            with self.assertRaisesRegex(ValueError,'minimum_fitness'): inc._check_runtime(manifest,args,nodes,labels)
        with patch.object(inc,'_runtime_environment',return_value={'different':True}):
            with self.assertRaisesRegex(ValueError,'environment'): inc._check_runtime(manifest,args,nodes,labels)


class IncrementalPlannerTests(unittest.TestCase):
    def test_auto_repairs_filter_before_budget_without_weakening_deficits(self):
        nodes = planner_nodes([('a',4),('b',1),('new',1)])
        rows = [planner_row(0,1),planner_row(1,2),planner_row(2,3),planner_row(1,4),planner_row(2,5)]
        args=NS(height_yaw_candidates=24,joint_minimum_cross_pairs=3,joint_minimum_cross_stations=2)
        full=plan_connectivity_repairs(nodes,rows,args,max_pairs=2)
        added=plan_connectivity_repairs(nodes,rows,args,max_pairs=2,eligible_nodes={5})
        self.assertEqual(added['requirements'],full['requirements'])
        self.assertEqual(len(added['pairs']),2)
        self.assertTrue(all(5 in (p['target'],p['source']) for p in added['pairs']))
        self.assertTrue(added['thresholds_unchanged'])

    def test_joint_adapter_still_runs_ray_and_full_graph_rejection(self):
        nodes = [NS(index=i, session='run', station_id=str(i), cloud=Path(str(i))) for i in range(2)]
        labels = {0:'run/0',1:'run/1'}
        row = dict(target=0,source=1,kind='fixture',metrics=metrics(0))
        state = {'attempts':[]}
        args = NS(incremental_candidate_cache=Path('manifest.json'),registration_workers=1,
                  coarse_workers=0,auto_connectivity=False,output_dir=None,
                  stable_structure_constraints=False,ray_consistency=True)
        def load(*unused):
            state['joint_selection'].update(scheduled_pairs=1,cached_pairs=1)
            return iter([row])
        with patch.object(inc,'collect_incremental_pairs',side_effect=load), \
             patch.object(joint,'make_model_refiner',return_value='refiner'), \
             patch.object(joint,'make_ray_pose_validator',return_value='raw_validator'), \
             patch('joint_hypotheses.solve_joint',return_value=(None,[],{'status':'rejected_by_raw'})) as solver:
            result=joint.collect_and_select(NS(attempt_record=lambda *a: {}),nodes,{}, {}, NS(),{},labels,args,state)
        self.assertEqual(result,(None,[]))
        self.assertEqual(solver.call_args.kwargs['pose_validator'],'raw_validator')
        self.assertEqual(state['joint_selection']['status'],'rejected_by_raw')

    def test_cli_allows_explicit_new_checkpoint_resume_with_incremental_cache(self):
        with tempfile.TemporaryDirectory() as root:
            arguments=['register_stations.py','--session','new=/missing','--output-dir',str(Path(root)/'out'),
                '--incremental-candidate-cache','/missing','--incremental-candidate-cache-sha256','0'*64,
                '--graph-selection','joint','--initialization','overlap','--visibility-source','raw-frames',
                '--ray-consistency','--resume-candidate-checkpoint','/previous/checkpoint']
            with patch.object(sys,'argv',arguments),patch.object(reg,'run_registration',return_value=0) as run:
                self.assertEqual(reg.main(),0)
            self.assertEqual(run.call_args.args[0].resume_candidate_checkpoint,Path('/previous/checkpoint'))

    def test_cli_rejects_unbound_or_mixed_cache_modes(self):
        base=['register_stations.py','--session','new=/missing','--output-dir','/tmp/unused',
              '--incremental-candidate-cache','/missing']
        valid=['--incremental-candidate-cache-sha256','0'*64,'--graph-selection','joint',
               '--initialization','overlap','--visibility-source','raw-frames','--ray-consistency']
        for extra,message in [([], 'manifest and SHA256'),
            (valid+['--no-ray-consistency'],'raw-frame ray consistency'),
            (valid+['--migrated-candidate-cache','/old'],'other recovery modes')]:
            with self.subTest(message=message), patch.object(sys,'argv',base+extra):
                error=io.StringIO()
                with contextlib.redirect_stderr(error),self.assertRaises(SystemExit): reg.main()
                self.assertIn(message,error.getvalue())


if __name__ == '__main__': unittest.main()
