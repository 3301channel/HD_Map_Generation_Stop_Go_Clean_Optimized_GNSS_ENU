"""CPU-only durability, binding, corruption and exclusive-lock regressions."""
import copy
import json
import os
from pathlib import Path
import subprocess
import struct
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
from candidate_journal import CandidateJournal, CandidateJournalError, _encode, _hash, _json_safe, exact_json


class CandidateJournalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='candidate_journal_test_')
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)/'checkpoint'
        self.binding = dict(parameters=dict(voxel=.1, threshold=.2), schedule=[[0, 1], [1, 2]],
                            source_sha256={'registration.py': 'a'*64}, input_sha256={'station.pcd': 'b'*64})

    def create(self, count=2):
        with CandidateJournal(self.path, self.binding) as journal:
            for index in range(count):
                journal.append(index, {'pair': index, 'accepted': index == 0})

    def snapshot(self):
        return {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in self.path.iterdir()}

    def test_roundtrip_preserves_exact_types_nonfinite_bits_and_summary_normalization(self):
        row = {'array': np.array([1., np.inf, np.nan, -np.inf]), 'n': np.int64(7),
               'path': Path('local/point.pcd'), 'tuple': (True, np.float64(.5)),
               'float': struct.unpack('>d', bytes.fromhex('fff8000000001234'))[0]}
        with CandidateJournal(self.path, self.binding) as journal:
            journal.append(0, row)
            index, restored = list(journal.iter_cached())[0]
            self.assertEqual(index, 0)
            self.assertEqual(exact_json(restored), exact_json(row))
            self.assertIsInstance(restored['array'], np.ndarray)
            self.assertIsInstance(restored['n'], np.int64)
            self.assertIsInstance(restored['path'], Path)
            self.assertIsInstance(restored['tuple'], tuple)
            self.assertEqual(struct.pack('>d', restored['float']), struct.pack('>d', row['float']))
            self.assertEqual(_json_safe(restored), dict(array=[1., None, None, None],
                n=7, path='local/point.pcd', tuple=[True, .5], float=None))
            self.assertEqual(len(journal), 1)
        with CandidateJournal(self.path, self.binding, resume=True) as journal:
            journal.append(1, {'next': True})
            self.assertEqual([index for index, _ in journal.iter_cached()], [0, 1])

    def test_every_binding_dimension_must_match_and_source_stays_unchanged(self):
        self.create()
        before = self.snapshot()
        for key in self.binding:
            changed = copy.deepcopy(self.binding); changed[key] = {'changed': True}
            with self.subTest(key=key), self.assertRaisesRegex(CandidateJournalError, 'binding mismatch'):
                with CandidateJournal(self.path, changed, resume=True):
                    pass
            self.assertEqual(self.snapshot(), before)
        reordered = dict(reversed(list(self.binding.items())))
        with CandidateJournal(self.path, reordered, resume=True, read_only=True) as journal:
            self.assertEqual(journal.count, 2)

    def test_new_nonempty_directory_and_missing_resume_files_are_rejected(self):
        self.path.mkdir(); (self.path/'notes').write_text('must remain')
        with self.assertRaises(CandidateJournalError):
            with CandidateJournal(self.path, self.binding):
                pass
        self.assertEqual((self.path/'notes').read_text(), 'must remain')
        for missing in ('lock', 'metadata.json', 'candidates.jsonl'):
            with self.subTest(missing=missing), tempfile.TemporaryDirectory() as folder:
                path = Path(folder)/'checkpoint'
                with CandidateJournal(path, self.binding):
                    pass
                (path/missing).unlink()
                before = sorted(p.name for p in path.iterdir())
                with self.assertRaisesRegex(CandidateJournalError, 'missing or unsafe'):
                    with CandidateJournal(path, self.binding, resume=True):
                        pass
                self.assertEqual(sorted(p.name for p in path.iterdir()), before)

    def test_valid_empty_journal_can_resume(self):
        self.create(0)
        with CandidateJournal(self.path, self.binding, resume=True) as journal:
            self.assertEqual(list(journal.iter_cached()), [])
            journal.append(0, {})

    def test_readonly_torn_tail_reports_complete_prefix_without_mutation(self):
        self.create()
        tail = b'{"index":2,"row":{"part":"\xe4\xb8'
        with (self.path/'candidates.jsonl').open('ab') as stream:
            stream.write(tail)
        before = self.snapshot()
        with CandidateJournal(self.path, self.binding, resume=True, read_only=True) as journal:
            self.assertEqual([i for i, _ in journal.iter_cached()], [0, 1])
            self.assertEqual(journal.recovery['tail_bytes'], len(tail))
            self.assertFalse(journal.recovery['tail_removed'])
            with self.assertRaisesRegex(CandidateJournalError, 'read-only'):
                journal.append(2, {})
        self.assertEqual(self.snapshot(), before)

    def test_writable_torn_tail_is_backed_up_audited_then_truncated(self):
        self.create()
        tail = b'{"unfinished": true'
        with (self.path/'candidates.jsonl').open('ab') as stream:
            stream.write(tail)
        with CandidateJournal(self.path, self.binding, resume=True) as journal:
            self.assertEqual(journal.count, 2)
            recovery = dict(journal.recovery)
            self.assertTrue(recovery['tail_removed'])
            self.assertEqual((self.path/recovery['backup']).read_bytes(), tail)
            self.assertEqual(json.loads((self.path/recovery['audit']).read_text()), recovery)
            journal.append(2, {'recovered': True})
        with CandidateJournal(self.path, self.binding, resume=True, read_only=True) as journal:
            self.assertEqual(journal.count, 3)
            self.assertEqual(journal.recovery['tail_bytes'], 0)

    def test_valid_json_without_newline_is_an_uncommitted_tail(self):
        self.create()
        log = self.path/'candidates.jsonl'
        log.write_bytes(log.read_bytes().removesuffix(b'\n'))
        with CandidateJournal(self.path, self.binding, resume=True, read_only=True) as journal:
            self.assertEqual(journal.count, 1)
            self.assertGreater(journal.recovery['tail_bytes'], 0)

    def test_complete_middle_and_last_corruption_fail_closed_without_truncation(self):
        for line_index in (0, 1):
            with self.subTest(line_index=line_index), tempfile.TemporaryDirectory() as folder:
                path = Path(folder)/'checkpoint'
                with CandidateJournal(path, self.binding) as journal:
                    journal.append(0, {'good': 1}); journal.append(1, {'good': 2})
                log = path/'candidates.jsonl'; lines = log.read_bytes().splitlines(keepends=True)
                lines[line_index] = b'{bad complete json}\n'; log.write_bytes(b''.join(lines))
                before = log.read_bytes()
                with self.assertRaisesRegex(CandidateJournalError, 'invalid complete journal record'):
                    with CandidateJournal(path, self.binding, resume=True):
                        pass
                self.assertEqual(log.read_bytes(), before)

    def test_duplicate_index_is_rejected_even_with_recomputed_checksum(self):
        self.create()
        log = self.path/'candidates.jsonl'; lines = log.read_bytes().splitlines(keepends=True)
        value = json.loads(lines[1]); value['index'] = 0
        value['sha256'] = _hash({key: value[key] for key in ('index', 'row', 'previous_sha256')})
        lines[1] = _encode(value)+b'\n'; log.write_bytes(b''.join(lines))
        with self.assertRaisesRegex(CandidateJournalError, 'nonconsecutive index'):
            with CandidateJournal(self.path, self.binding, resume=True):
                pass

    def test_payload_tamper_and_duplicate_json_keys_are_rejected(self):
        self.create()
        log = self.path/'candidates.jsonl'; original = log.read_bytes()
        for changed in (original.replace(b'"accepted":true', b'"accepted":false', 1),
                        original.replace(b'"index":0', b'"index":0,"index":0', 1)):
            log.write_bytes(changed)
            with self.assertRaises(CandidateJournalError):
                with CandidateJournal(self.path, self.binding, resume=True):
                    pass

    def test_append_indices_must_be_consecutive_and_cached_rows_do_not_alias(self):
        with CandidateJournal(self.path, self.binding) as journal:
            for wrong in (True, -1, 1, 0.0):
                with self.subTest(index=wrong), self.assertRaises(CandidateJournalError):
                    journal.append(wrong, {})
            journal.append(0, {'mutable': [1]})
            with self.assertRaises(CandidateJournalError):
                journal.append(0, {})
            list(journal.iter_cached())[0][1]['mutable'].append(2)
            self.assertEqual(list(journal.iter_cached())[0][1], {'mutable': [1]})

    def test_binding_type_differences_are_not_silently_normalized(self):
        binding = {'task': (1, np.float32(.5)), 'bad_score': np.inf}
        with CandidateJournal(self.path, binding):
            pass
        for changed in ({'task': [1, .5], 'bad_score': np.inf},
                        {'task': (1, np.float32(.5)), 'bad_score': None}):
            with self.assertRaisesRegex(CandidateJournalError, 'binding mismatch'):
                with CandidateJournal(self.path, changed, resume=True):
                    pass

    def test_exact_codec_preserves_mapping_keys_reserved_tags_and_noncontiguous_arrays(self):
        row = {'__checkpoint_type__': 'ordinary user data', 7: {'array': np.arange(12, dtype='>f8').reshape(3, 4)[:, ::2]}}
        with CandidateJournal(self.path, self.binding) as journal:
            journal.append(0, row)
            restored = list(journal.iter_cached())[0][1]
            self.assertEqual(exact_json(restored), exact_json(row))
            self.assertEqual(restored[7]['array'].dtype, row[7]['array'].dtype)

    def test_unsafe_or_lossy_numpy_dtypes_are_rejected_before_writing(self):
        with CandidateJournal(self.path, self.binding) as journal:
            for value in (np.array([object()]), np.array([(1,)], dtype=[('field', 'i4')])):
                with self.assertRaises(TypeError):
                    journal.append(0, {'array': value})
                self.assertEqual(journal.count, 0)
                self.assertEqual((self.path/'candidates.jsonl').read_bytes(), b'')

    def test_exclusive_lock_blocks_another_process_until_context_closes(self):
        code = ('import sys;sys.path.insert(0,sys.argv[1]);from candidate_journal import CandidateJournal;'
                'import json;\nwith CandidateJournal(sys.argv[2],json.loads(sys.argv[3]),resume=True,read_only=True): pass')
        command = [sys.executable, '-B', '-c', code, str(TOOLS), str(self.path), json.dumps(self.binding)]
        with CandidateJournal(self.path, self.binding):
            result = subprocess.run(command, capture_output=True, text=True, timeout=20)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('journal is locked', result.stderr)
        result = subprocess.run(command, capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_every_acknowledged_append_fsyncs_and_sync_failure_poison_writer(self):
        with CandidateJournal(self.path, self.binding) as journal:
            with mock.patch('candidate_journal.os.fsync', wraps=os.fsync) as sync:
                journal.append(0, {})
                self.assertGreaterEqual(sync.call_count, 1)
            with mock.patch('candidate_journal.os.fsync', side_effect=OSError('disk sync failed')):
                with self.assertRaisesRegex(CandidateJournalError, 'append failed'):
                    journal.append(1, {})
            with self.assertRaisesRegex(CandidateJournalError, 'previously failed'):
                journal.append(1, {})
        # The failed acknowledgement may still leave a complete line; validate
        # and reuse it on resume, never silently overwrite an existing index.
        with CandidateJournal(self.path, self.binding, resume=True) as journal:
            self.assertEqual(journal.count, 2)

    def test_binding_checksum_corruption_fails_before_record_recovery(self):
        self.create()
        metadata = self.path/'metadata.json'; value = json.loads(metadata.read_text())
        value['binding_sha256'] = '0'*64; metadata.write_text(json.dumps(value))
        before = self.snapshot()
        with self.assertRaisesRegex(CandidateJournalError, 'binding checksum mismatch'):
            with CandidateJournal(self.path, self.binding, resume=True):
                pass
        self.assertEqual(self.snapshot(), before)

    def test_closed_context_and_invalid_readonly_mode_reject_operations(self):
        with self.assertRaises(CandidateJournalError):
            CandidateJournal(self.path, self.binding, read_only=True)
        with CandidateJournal(self.path, self.binding) as journal:
            pass
        with self.assertRaises(CandidateJournalError):
            journal.append(0, {})
        with self.assertRaises(CandidateJournalError):
            list(journal.iter_cached())


if __name__ == '__main__':
    unittest.main()
