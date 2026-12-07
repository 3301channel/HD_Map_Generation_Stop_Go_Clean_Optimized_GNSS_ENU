"""Moves only tiny disposable synthetic captures; never accesses real raw data."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import quarantine
from policy import EvidenceError
from test_policy import FailureFixture


class QuarantineTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="exclusion-quarantine-")
        self.base = Path(self.directory.name)
        self.fixture = FailureFixture(self.base)
        self.selection = self.fixture.plan()["selection"]
        self.source = Path(self.selection["bag"])
        self.excluded = self.base / "excluded"

    def tearDown(self):
        self.directory.cleanup()

    def move(self):
        return quarantine.quarantine_station(self.selection, root=self.fixture.raw_root,
                                             excluded_root=self.excluded)

    def test_exact_bag_moved_once_with_reversible_durable_receipt(self):
        before = {path.name: path.read_bytes() for path in self.source.iterdir()}
        receipt = self.move()
        self.assertFalse(self.source.exists())
        self.assertTrue(receipt["reversible"])
        self.assertFalse(receipt["raw_data_deleted"])
        self.assertEqual({path.name: path.read_bytes() for path in Path(receipt["destination"]).iterdir()}, before)
        self.assertEqual(json.loads(Path(receipt["receipt_path"]).read_text())["status"], "quarantined")
        again = self.move()
        self.assertTrue(again["idempotent"])
        self.assertEqual(receipt["destination"], again["destination"])
        self.assertTrue((self.fixture.raw_root / "runA/capture_0").exists())

    def test_changed_raw_bytes_are_not_moved(self):
        (self.source / "capture.mcap").write_bytes(b"modified")
        with self.assertRaisesRegex(EvidenceError, "content changed"):
            self.move()
        self.assertTrue(self.source.exists())

    def test_unknown_file_prevents_moving_wider_capture(self):
        (self.source / "unexpected.txt").write_text("do not move")
        with self.assertRaisesRegex(EvidenceError, "unknown files"):
            self.move()
        self.assertTrue(self.source.exists())

    def test_symlink_storage_and_symlink_bag_are_rejected(self):
        storage = self.source / "capture.mcap"
        copied = self.base / "copy.mcap"
        storage.rename(copied)
        storage.symlink_to(copied)
        with self.assertRaisesRegex(EvidenceError, "without links"):
            self.move()
        storage.unlink()
        copied.rename(storage)
        renamed = self.base / "moved-capture"
        self.source.rename(renamed)
        self.source.symlink_to(renamed, target_is_directory=True)
        with self.assertRaisesRegex(EvidenceError, "symlink"):
            self.move()

    def test_outside_raw_root_and_nested_excluded_root_rejected(self):
        with self.assertRaisesRegex(EvidenceError, "outside"):
            quarantine.quarantine_station(self.selection, root=self.base / "build", excluded_root=self.excluded)
        with self.assertRaisesRegex(EvidenceError, "separate"):
            quarantine.quarantine_station(self.selection, root=self.fixture.raw_root,
                                          excluded_root=self.fixture.raw_root / "excluded")

    def test_bound_pcd_changed_after_plan_is_rejected(self):
        Path(self.selection["pcd"]).write_bytes(b"changed after planning")
        with self.assertRaisesRegex(EvidenceError, "PCD content changed"):
            self.move()
        self.assertTrue(self.source.exists())

    def test_failure_evidence_changed_after_plan_is_rejected(self):
        self.fixture.failure_path.write_text("{}")
        with self.assertRaisesRegex(EvidenceError, "SHA-256 mismatch"):
            self.move()
        self.assertTrue(self.source.exists())

    def test_decision_changed_during_raw_verification_is_rejected(self):
        inventory = quarantine._inventory

        def change_report(path, hashes):
            result = inventory(path, hashes)
            self.fixture.report_path.write_text("{}")
            return result

        with patch.object(quarantine, "_inventory", side_effect=change_report):
            with self.assertRaisesRegex(EvidenceError, "SHA-256 mismatch"):
                self.move()
        self.assertTrue(self.source.exists())

    def test_crash_after_move_recovers_prepared_receipt(self):
        real_write = quarantine._write_receipt
        writes = []

        def fail_commit(path, receipt):
            writes.append(receipt["status"])
            if receipt["status"] == "quarantined":
                raise RuntimeError("synthetic crash before commit")
            real_write(path, receipt)

        with patch.object(quarantine, "_write_receipt", side_effect=fail_commit):
            with self.assertRaisesRegex(RuntimeError, "synthetic crash"):
                self.move()
        self.assertEqual(writes, ["prepared", "quarantined"])
        self.assertFalse(self.source.exists())
        receipt = self.move()
        self.assertTrue(receipt["idempotent"])
        self.assertTrue(receipt["recovered_after_crash"])

    def test_crash_before_move_retries_same_prepared_identity(self):
        with patch.object(quarantine, "_rename_no_replace", side_effect=RuntimeError("synthetic pre-rename crash")):
            with self.assertRaises(RuntimeError):
                self.move()
        self.assertTrue(self.source.exists())
        receipt = self.move()
        self.assertEqual(receipt["status"], "quarantined")

    def test_destination_race_is_never_overwritten(self):
        rename = quarantine._rename_no_replace

        def collision(source, destination):
            destination.mkdir()
            (destination / "unrelated.txt").write_text("keep")
            rename(source, destination)

        with patch.object(quarantine, "_rename_no_replace", side_effect=collision):
            with self.assertRaisesRegex(EvidenceError, "already exists"):
                self.move()
        self.assertTrue(self.source.exists())
        self.assertEqual(list(self.excluded.rglob("unrelated.txt"))[0].read_text(), "keep")

    def test_tampered_quarantine_not_accepted_on_retry(self):
        receipt = self.move()
        (Path(receipt["destination"]) / "metadata.yaml").write_text("changed")
        with self.assertRaisesRegex(EvidenceError, "durable receipt"):
            self.move()


if __name__ == "__main__":
    unittest.main()
