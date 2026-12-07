"""CPU mocks plus bounded lightweight spawn; never initializes GPU runtimes."""
import copy
import json
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import signal
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import coarse_pipeline as pipeline
import registration_threads
import register_stations as reg


def tiny_worker(task):
    if task.get('started_file'):
        Path(task['started_file']).write_text(str(os.getpid()))
    if task.get('ignore_terminate'):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        Path(task['ready_file']).write_text(str(os.getpid()))
    time.sleep(task.get('delay',0.))
    if task.get('fail'):raise ValueError('deliberate preparation failure')
    return dict(value=task['value'],pid=os.getpid(),cuda=os.environ.get('CUDA_VISIBLE_DEVICES'),
                omp=os.environ.get('OMP_NUM_THREADS'),cupoch_loaded='cupoch' in sys.modules)


class FakeCache:
    coarse_voxel=.4
    def __init__(self):
        self.coarse=SimpleNamespace(points=np.arange(1800,dtype=float).reshape(600,3),
                                   normals=np.tile([0.,0.,1.],(600,1)))
        self.feature=SimpleNamespace(data=np.zeros((33,600)))
        self.descriptor=reg.ScanDescriptor(np.zeros((20,60),dtype=np.float32),np.zeros((20,60),dtype=bool))
    def get_coarse(self,path):return self.coarse,self.feature,self.descriptor
    def get(self,path):return self.coarse,self.coarse,self.feature,self.descriptor


class PreparedCandidatesTests(unittest.TestCase):
    def setUp(self):
        self.args=SimpleNamespace(backend='cpu',coarse_voxel=.4,fine_voxel=.15,
            coarse_max_correspondence=1.2,fine_max_correspondence=.4,global_search='height-yaw',
            height_yaw_candidates=24,random_seed=42,cache_size=12,ray_consistency=False,
            ambiguity_translation=.5,ambiguity_rotation=5.,ambiguity_score_margin=.05)
        self.cache=FakeCache()

    def make_payload(self):
        with mock.patch.object(reg,'fgr',return_value=np.eye(4)), \
             mock.patch.object(reg,'ransac',return_value=np.eye(4)), \
             mock.patch.object(reg,'height_yaw_hypotheses',return_value=[dict(hypothesis='h',proposal_type='translation',transform=np.eye(4))]):
            return reg.prepare_pair_candidates(self.cache,'target','source',self.args,pair_seed=73)

    def test_payload_is_small_picklable_and_methods_reset_rng_immediately(self):
        events=[]
        def proposal(name):
            def run(*args,**kwargs):events.append(name);return np.eye(4)
            return run
        with mock.patch.object(reg.o3d.utility.random,'seed',side_effect=lambda value:events.append(value)), \
             mock.patch.object(reg,'fgr',side_effect=proposal('fgr')), \
             mock.patch.object(reg,'ransac',side_effect=proposal('ransac')), \
             mock.patch.object(reg,'height_yaw_hypotheses',return_value=[]):
            payload=reg.prepare_pair_candidates(self.cache,'target','source',self.args,pair_seed=73)
        seeds=reg.candidate_method_seeds(self.args,73)
        self.assertEqual(events,[seeds['fpfh_fgr'],'fgr',seeds['fpfh_ransac'],'ransac'])
        self.assertEqual(payload,pickle.loads(pickle.dumps(payload)))
        self.assertLess(len(json.dumps(payload).encode()),65536)
        self.assertEqual(payload['binding']['seed_scheme'],reg.CANDIDATE_SEED_SCHEME)
        self.assertNotEqual(seeds,reg.candidate_method_seeds(self.args,74))

    def test_parent_rejects_changed_inputs_seed_and_nonfinite_payload(self):
        payload=self.make_payload()
        target=self.cache.get_coarse('target');source=self.cache.get_coarse('source')
        def validate(value=payload,seed=73):
            return reg._validated_prepared_candidates(value,self.cache,'target','source',self.args,True,seed,target,source)
        self.assertEqual(len(validate()[0]),3)
        with self.assertRaises(reg.PreparedCandidateError):validate(seed=74)
        self.cache.feature.data[0,0]=1.
        with self.assertRaises(reg.PreparedCandidateError):validate()
        self.cache.feature.data[0,0]=0.
        bad=copy.deepcopy(payload);bad['candidates'][0]['transform'][0][0]=float('nan')
        with self.assertRaises(reg.PreparedCandidateError):validate(bad)

    def test_legacy_no_pair_seed_preserves_external_rng(self):
        with mock.patch.object(reg.o3d.utility.random, 'seed') as seed, \
             mock.patch.object(reg, 'fgr', return_value=np.eye(4)), \
             mock.patch.object(reg, 'ransac', return_value=np.eye(4)), \
             mock.patch.object(reg, 'height_yaw_hypotheses', return_value=[]):
            payload = reg.prepare_pair_candidates(self.cache, 'target', 'source', self.args)
        seed.assert_not_called()
        self.assertEqual(reg.candidate_method_seeds(self.args), {})
        self.assertEqual(payload['binding']['seed_scheme'], 'caller-rng-legacy')
        self.assertEqual(payload['binding']['method_seeds'], {})

    def test_malformed_transform_remains_prepared_candidate_failure(self):
        payload = self.make_payload()
        target = self.cache.get_coarse('target')
        for invalid in ('not-a-number', [[1.], [1., 2.]], {'x': 1}):
            with self.subTest(transform=invalid):
                bad = copy.deepcopy(payload)
                bad['candidates'][0]['transform'] = invalid
                with self.assertRaises(reg.PreparedCandidateError):
                    reg._validated_prepared_candidates(bad, self.cache, 'target', 'source',
                                                       self.args, True, 73, target, target)

    def test_injection_skips_coarse_generation_and_reuses_identical_refinement(self):
        payload=self.make_payload();seen=[]
        def refine(source,target,distance,initial,**kwargs):
            seen.append((distance,initial.copy()))
            return SimpleNamespace(transformation=initial.copy(),fitness=.9,inlier_rmse=.01)
        def evaluate(source,target,result,args,name,similarity):
            return dict(transform=result.transformation,information=np.eye(6),accepted=True,
                        rejection_reasons=[],score=1.,hypothesis=name)
        with mock.patch.object(reg,'fgr',side_effect=AssertionError('must use prepared FGR')), \
             mock.patch.object(reg,'ransac',side_effect=AssertionError('must use prepared RANSAC')), \
             mock.patch.object(reg,'height_yaw_hypotheses',side_effect=AssertionError('must use prepared heights')), \
             mock.patch.object(reg,'refine',side_effect=refine), \
             mock.patch.object(reg,'evaluate_candidate',side_effect=evaluate):
            result=reg.register_pair(self.cache,'target','source',self.args,include_global=True,
                                     prepared_candidates=payload,pair_seed=73)
        self.assertTrue(result['accepted'])
        self.assertEqual([distance for distance,_ in seen],[1.2,.4]*3)
        self.assertEqual(len(result['candidate_diagnostics']),3)
        self.assertEqual([row['hypothesis'] for row in result['candidate_diagnostics']],
                         [item['hypothesis'] for item in payload['candidates']])
        self.assertEqual(result['candidate_method_seeds'],reg.candidate_method_seeds(self.args,73))

    def test_cpu_coarse_cache_does_not_use_full_cache_or_gpu(self):
        cache=reg.CloudCache(.4,.15,2)
        cache.mapping_backend=SimpleNamespace(fine_normals=mock.Mock(side_effect=AssertionError('GPU forbidden')))
        cache.values[Path('cached')]=(self.cache.coarse,object(),self.cache.feature,self.cache.descriptor)
        with mock.patch.object(cache,'get',side_effect=AssertionError('full preprocessing forbidden')):
            values=cache.get_coarse('cached')
        self.assertIs(values[0],self.cache.coarse)
        cache.mapping_backend.fine_normals.assert_not_called()

    def test_worker_options_force_cpu_and_never_initialize_parent_gpu_cache(self):
        self.args.backend='gpu';self.args.validation_backend='cuda-f64'
        options=pipeline._options(self.args,2)
        self.assertEqual(options['backend'],'cpu')
        self.assertEqual(options['validation_backend'],'cpu')
        fake=SimpleNamespace(__file__=reg.__file__,CloudCache=mock.Mock(return_value=object()),
                             get_backend=mock.Mock(side_effect=AssertionError('GPU runtime forbidden')))
        with mock.patch.object(pipeline.importlib,'import_module',return_value=fake):
            context=pipeline._new_context(options)
        fake.get_backend.assert_not_called();self.assertIs(context[0],fake)


class SpawnOrderingTests(unittest.TestCase):
    def test_worker_limits_tbb_before_preparation(self):
        setter = mock.Mock()
        fake_reg = SimpleNamespace(o3d=SimpleNamespace(
            utility=SimpleNamespace(set_max_threads=setter, get_max_threads=lambda: 1)))
        with mock.patch.object(pipeline, '_limit_child_resources'), \
             mock.patch.object(pipeline, '_new_context', return_value=(fake_reg, None, None)), \
             mock.patch.object(pipeline, '_WORKER', None), \
             mock.patch.object(pipeline, '_WORKER_ERROR', None):
            pipeline._initialize_worker({})
            self.assertIsNone(pipeline._WORKER_ERROR)
            setter.assert_called_once_with(1)

    def test_shutdown_uses_sentinels_without_racing_manager_waitpid(self):
        process = SimpleNamespace(pid=123, sentinel=99,
            terminate=mock.Mock(), kill=mock.Mock(),
            join=mock.Mock(side_effect=AssertionError('manager owns waitpid')),
            is_alive=mock.Mock(side_effect=AssertionError('manager owns poll')))
        manager = SimpleNamespace(join=mock.Mock(), is_alive=mock.Mock(return_value=False))
        result_queue = SimpleNamespace(close=mock.Mock())
        executor = SimpleNamespace(_processes={123: process}, _executor_manager_thread=manager,
                                   _result_queue=result_queue, shutdown=mock.Mock())
        future = SimpleNamespace(cancel=mock.Mock())
        with mock.patch.object(pipeline, 'wait_sentinels', side_effect=[[], [], [99]]):
            pipeline._shutdown(executor, [(None, future)], failed=True)
        executor.shutdown.assert_called_once_with(wait=False, cancel_futures=True)
        process.terminate.assert_called_once(); process.kill.assert_called_once()
        process.join.assert_not_called(); process.is_alive.assert_not_called()
        manager.join.assert_called_once_with(timeout=2.)
        result_queue.close.assert_called_once(); future.cancel.assert_called_once()

    def test_cleanup_failure_preserves_primary_pair_exception(self):
        future = SimpleNamespace(result=mock.Mock(side_effect=ValueError('original failure')))
        executor = SimpleNamespace(submit=mock.Mock(return_value=future))
        with mock.patch.object(pipeline, 'ProcessPoolExecutor', return_value=executor), \
             mock.patch.object(pipeline, '_shutdown', side_effect=RuntimeError('cleanup failure')):
            iterator = pipeline._ordered_spawn([dict(target='target', source='source')], tiny_worker,
                                                workers=1, max_pending=1)
            with self.assertRaisesRegex(pipeline.CoarsePreparationError, 'target <- source') as caught:
                next(iterator)
        self.assertIn('original failure', str(caught.exception))
        self.assertEqual(caught.exception.coarse_cleanup_error, 'cleanup failure')
        self.assertIsInstance(caught.exception.__cause__, ValueError)

    def test_refill_failure_preserves_completed_result_before_error(self):
        def source():
            yield dict(target='target', source='source')
            raise ValueError('input stream failure')
        future = SimpleNamespace(result=mock.Mock(return_value='prepared'))
        executor = SimpleNamespace(submit=mock.Mock(return_value=future))
        with mock.patch.object(pipeline, 'ProcessPoolExecutor', return_value=executor), \
             mock.patch.object(pipeline, '_shutdown') as shutdown:
            iterator = pipeline._ordered_spawn(source(), tiny_worker, workers=1, max_pending=1)
            task, payload = next(iterator)
            self.assertEqual(task, dict(target='target', source='source'))
            self.assertEqual(payload, 'prepared')
            with self.assertRaisesRegex(ValueError, 'input stream failure'):
                next(iterator)
        self.assertTrue(shutdown.call_args.kwargs['failed'])

    def test_true_spawn_is_ordered_bounded_and_restores_parent_environment(self):
        consumed=[]
        def source():
            for i in range(5):
                consumed.append(i)
                yield dict(value=i,target=f'T{i}',source=f'S{i}',delay=.05 if i==0 else 0.)
        with mock.patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'parent-visible'}):
            iterator=pipeline._ordered_spawn(source(),tiny_worker,workers=2,max_pending=2,
                                              initializer=pipeline._limit_child_resources)
            first=next(iterator)
            self.assertEqual(len(consumed),3)  # Current result plus two queued.
            self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'],'parent-visible')
            rows=[first,*iterator]
        self.assertEqual([task['value'] for task,_ in rows],list(range(5)))
        for _,result in rows:
            self.assertNotEqual(result['pid'],os.getpid())
            self.assertEqual(result['cuda'],'');self.assertEqual(result['omp'],'1')
            self.assertFalse(result['cupoch_loaded'])
        alive={p.pid for p in mp.active_children()}
        self.assertFalse(alive&{result['pid'] for _,result in rows})

    def test_single_slot_starts_next_job_while_consumer_holds_result(self):
        # A signal from the next worker task proves actual overlap without
        # timing CPU work against a mocked GPU or relying on speed thresholds.
        with tempfile.TemporaryDirectory() as directory:
            started = Path(directory) / 'next-task-started'
            consumed = []
            def source():
                for index in range(3):
                    consumed.append(index)
                    yield dict(value=index, target=f'T{index}', source=f'S{index}',
                               started_file=str(started) if index == 1 else None)
            iterator = pipeline._ordered_spawn(source(), tiny_worker, workers=1,
                max_pending=1, initializer=pipeline._limit_child_resources)
            try:
                first = next(iterator)
                self.assertEqual(first[0]['value'], 0)
                self.assertEqual(consumed, [0, 1])
                deadline = time.monotonic() + 5.
                while not started.exists() and time.monotonic() < deadline:
                    time.sleep(.01)
                self.assertTrue(started.exists(), 'next CPU job must start before consumer requests another result')
                self.assertEqual(consumed, [0, 1])
                rows = [first, *iterator]
                self.assertEqual([task['value'] for task, _ in rows], [0, 1, 2])
            finally:
                iterator.close()

    def test_cancel_terminates_only_owned_pending_workers(self):
        before={p.pid for p in mp.active_children()}
        tasks=[dict(value=0,target='T0',source='S0'),dict(value=1,target='T1',source='S1',delay=20.)]
        iterator=pipeline._ordered_spawn(tasks,tiny_worker,workers=2,max_pending=2,
                                         initializer=pipeline._limit_child_resources)
        next(iterator);owned={p.pid for p in mp.active_children()}-before
        started=time.monotonic();iterator.close()
        self.assertLess(time.monotonic()-started,10.)
        self.assertFalse(owned&{p.pid for p in mp.active_children()})

    def test_preparation_error_retains_pair_identity_and_reaps_workers(self):
        before={p.pid for p in mp.active_children()}
        tasks=[dict(value=0,target='broken-target',source='source-1',fail=True),
               dict(value=1,target='T1',source='S1',delay=20.)]
        iterator=pipeline._ordered_spawn(tasks,tiny_worker,workers=2,max_pending=2,
                                         initializer=pipeline._limit_child_resources)
        with self.assertRaisesRegex(pipeline.CoarsePreparationError,'broken-target <- source-1'):
            next(iterator)
        self.assertFalse({p.pid for p in mp.active_children()}-before)

    def test_cancel_kills_worker_that_ignores_terminate_before_shutdown(self):
        before = {p.pid for p in mp.active_children()}
        with tempfile.TemporaryDirectory() as directory:
            ready = Path(directory) / 'ready'
            tasks = [dict(value=0, target='T0', source='S0'),
                     dict(value=1, target='T1', source='S1', delay=30.,
                          ignore_terminate=True, ready_file=str(ready))]
            iterator = pipeline._ordered_spawn(tasks, tiny_worker, workers=2, max_pending=2,
                                                initializer=pipeline._limit_child_resources)
            next(iterator)
            deadline = time.monotonic() + 5.
            try:
                while not ready.exists() and time.monotonic() < deadline:
                    time.sleep(.01)
                self.assertTrue(ready.exists(), 'worker must install SIGTERM ignore before cancellation')
            finally:
                started = time.monotonic()
                iterator.close()
            self.assertLess(time.monotonic() - started, 6.)
        self.assertFalse({p.pid for p in mp.active_children()} - before)


class RegistrationThreadPolicyTests(unittest.TestCase):
    def fake_open3d(self, effective=1):
        return SimpleNamespace(__version__='0.20.0', utility=SimpleNamespace(
            set_max_threads=mock.Mock(), get_max_threads=lambda: effective))

    def test_explicit_one_thread_environment_controls_tbb(self):
        module = self.fake_open3d()
        with mock.patch.dict(os.environ, {'OMP_NUM_THREADS': '1'}):
            evidence = registration_threads.configure_registration_threads(module)
        module.utility.set_max_threads.assert_called_once_with(1)
        self.assertEqual(evidence['source'], 'OMP_NUM_THREADS')
        self.assertEqual(evidence['open3d_max_threads'], 1)
        self.assertTrue(evidence['applied'])
        json.dumps(evidence, allow_nan=False)

    def test_other_environment_does_not_change_caller_policy(self):
        module = self.fake_open3d(effective=8)
        with mock.patch.dict(os.environ, {'OMP_NUM_THREADS': '8'}):
            evidence = registration_threads.configure_registration_threads(module)
        module.utility.set_max_threads.assert_not_called()
        self.assertEqual(evidence['source'], 'unchanged')
        self.assertFalse(evidence['applied'])

    def test_explicit_worker_limit_and_legacy_open3d(self):
        module = SimpleNamespace(utility=SimpleNamespace())
        evidence = registration_threads.configure_registration_threads(module, limit=1)
        self.assertEqual(evidence['requested_threads'], 1)
        self.assertFalse(evidence['open3d_thread_control_available'])
        self.assertIsNone(evidence['open3d_max_threads'])

    def test_invalid_or_unapplied_limits_fail_closed(self):
        for limit in (True, 0, -1, 1.5, '1'):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                registration_threads.configure_registration_threads(self.fake_open3d(), limit)
        with self.assertRaisesRegex(RuntimeError, 'did not apply'):
            registration_threads.configure_registration_threads(self.fake_open3d(effective=4), 1)


if __name__=='__main__':unittest.main(verbosity=2)
