"""Small, entirely synthetic manifests exercise fail-closed exclusion decisions."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from policy import plan_exclusion, sha256_file


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, sort_keys=True))
    return sha256_file(path)


class FailureFixture:
    def __init__(self, base, count=6, raw_root=None):
        self.base = Path(base)
        self.raw_root = Path(raw_root) if raw_root else self.base / "raw"
        self.output = self.base / "build"
        self.report_path = self.output / "build_report.json"
        self.failure_path = self.output / "registration/registration_failure.json"
        self.import_path = self.output / "stations/import_report.json"
        self.bags = []
        self.manifests = {}
        self.labels = []
        for session, total in (("runA", 2), ("runB", count - 2)):
            stations = []
            for i in range(total):
                station_id = f"S{i:04d}"
                label = f"{session}/{station_id}"
                bag_path = self.raw_root / session / f"capture_{i}"
                bag_path.mkdir(parents=True, exist_ok=True)
                storage = b"\x89MCAP0\r\n" + label.encode() + b"\x89MCAP0\r\n"
                (bag_path / "capture.mcap").write_bytes(storage)
                (bag_path / "metadata.yaml").write_text("synthetic: true\n")
                digest = hashlib.sha256(storage).hexdigest()
                source = {"schema_version": 1, "bag": str(bag_path),
                          "storage_files_sha256": [{"name": "capture.mcap", "sha256": digest}],
                          "bag_content_sha256": hashlib.sha256(digest.encode()).hexdigest(),
                          "pointcloud_frame_sha256": [hashlib.sha256(label.encode()).hexdigest()],
                          "frame_hash_scope": "all_lidar_messages_before_trimming", "lidar_message_count": 1}
                cloud = self.output / "stations/sessions" / session / f"{station_id}.pcd"
                cloud.parent.mkdir(parents=True, exist_ok=True)
                cloud.write_bytes(label.encode())
                stations.append({"station_id": station_id, "physical_station_id": label,
                                 "cloud": str(cloud), "cloud_sha256": sha256_file(cloud),
                                 "source_provenance": source})
                self.bags.append({"session": session, "station_id": station_id, "physical_station_id": label,
                                  "bag": str(bag_path), "storage_id": "mcap", "storage_files": ["capture.mcap"],
                                  "source_provenance": deepcopy(source)})
                self.labels.append(label)
            path = self.output / "stations/sessions" / session / "station_clouds.json"
            self.manifests[str(path)] = {"session": session, "stations": stations,
                                        "station_order": [station["station_id"] for station in stations]}
        self.imported = {"status": "complete", "bags": self.bags,
                         "sessions": [{"session": manifest["session"], "manifest": path,
                                       "stations": len(manifest["stations"])}
                                      for path, manifest in self.manifests.items()]}
        root, good, bad = [0, 1], list(range(2, count - 1)), [count - 1]
        units = {"local_unit_0000": {"nodes": root, "original_session": "runA", "search_limited": False},
                 "local_unit_0001": {"nodes": good, "original_session": "runB", "search_limited": False},
                 "local_unit_0002": {"nodes": bad, "original_session": "runB", "search_limited": False}}
        requirements = [
            {"unit": "local_unit_0001", "session": "runB", "nodes": good,
             "required": {"pairs": min(3, 2 * len(good)), "old_stations": 2, "new_stations": min(2, len(good))},
             "available": {"pairs": 2 * len(good), "old_stations": 2, "new_stations": len(good)},
             "deficient": False, "at_least_two_pairs_possible": True},
            {"unit": "local_unit_0002", "session": "runB", "nodes": bad,
             "required": {"pairs": 3, "old_stations": 2, "new_stations": 1},
             "available": {"pairs": 1, "old_stations": 1, "new_stations": 1},
             "deficient": True, "at_least_two_pairs_possible": True}]
        diagnosis = {"station_count": count, "requirements": requirements,
                     "deficient_units": ["local_unit_0002"], "removed_stations": 0,
                     "capacity_is_only_a_necessary_condition": True, "thresholds_unchanged": True,
                     "full_joint_and_final_checks_required": True}
        auto = {"status": "search_complete", "quality_thresholds_changed": False,
                "maximum_pairs": 2, "maximum_rounds": 2, "searches_completed": 2,
                "budget_exhausted": True, "final_diagnosis": diagnosis,
                "rounds": [{"round": 1, "completed": 2,
                            "plan": {"pairs": [{"target": 0, "source": count - 1},
                                               {"target": 1, "source": count - 1}], "thresholds_unchanged": True},
                            "checkpoint": {"checkpoint_complete": True}}]}
        self.failure = {"status": "failed", "station_poses_exported": False, "stations": self.labels,
                        "error": "joint candidate graph rejected: insufficient_cross_session_consensus",
                        "joint_selection": {"status": "insufficient_cross_session_consensus",
                                            "checkpoint_complete": True, "station_count": count,
                                            "minimum_cross_pairs": 3, "minimum_cross_stations": 2,
                                            "original_session_identity_preserved": True,
                                            "auto_connectivity": auto, "local_units": units,
                                            "local_unit_sessions": {key: val["original_session"] for key, val in units.items()},
                                            "session_components": {"runA": [root], "runB": [good, bad]}}}
        self.report = {"status": "failed", "stage": "registration", "finished_utc": "2026-11-24T00:00:00Z",
                       "output": str(self.output), "import_report": str(self.import_path),
                       "parameters": {"minimum_sessions": 2, "auto_connectivity": True,
                                      "auto_connectivity_max_pairs": 2, "auto_connectivity_rounds": 2}}
        self.flush()

    @property
    def joint(self):
        return self.failure["joint_selection"]

    @property
    def diagnosis(self):
        return self.joint["auto_connectivity"]["final_diagnosis"]

    def flush(self):
        bindings = {path: write_json(Path(path), data) for path, data in self.manifests.items()}
        self.report["source_manifest_sha256"] = bindings
        self.failure["station_manifest_sha256"] = bindings
        self.report["import_report_sha256"] = write_json(self.import_path, self.imported)
        write_json(self.report_path, self.report)
        write_json(self.failure_path, self.failure)

    def plan(self, **kwargs):
        self.flush()
        return plan_exclusion(self.report_path, max_fraction=kwargs.pop("max_fraction", .5), **kwargs)

    def migrate_from(self, original):
        package_path = self.base / "package/manifest.json"
        source = {"path": str(original.report_path), "sha256": sha256_file(original.report_path)}
        package = {"source_build_report": source, "labels": self.labels,
                   "original_labels_and_physical_ids_preserved": True, "retained_pair_count": 4,
                   "retained_attempts": 4, "station_manifest_sha256": self.report["source_manifest_sha256"],
                   "filtered_import_report": {"path": str(self.import_path), "sha256": self.report["import_report_sha256"]}}
        package_hash = write_json(package_path, package)
        self.report["cache_migration"] = {"path": str(package_path), "sha256": package_hash,
                                          "source_build_report": source}
        self.joint.pop("checkpoint_complete")
        self.joint["cached_pairs"] = 4
        self.joint["cache_migration"] = {"manifest": str(package_path), "manifest_sha256": package_hash,
                                        "cached_pairs": 4, "retained_attempts": 4, "exact_arrays_preserved": True,
                                        "graph_accepted": False, "all_graph_and_final_raw_checks_recomputed": True}
        self.flush()


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="exclusion-policy-")
        self.fixture = FailureFixture(Path(self.directory.name))

    def tearDown(self):
        self.directory.cleanup()

    def assertBlocked(self, result, text=None):
        self.assertEqual(result["status"], "blocked", result)
        self.assertNotIn("selection", result)
        if text:
            self.assertIn(text, result["reason"])

    def test_singleton_capacity_after_completed_budget_is_selected(self):
        result = self.fixture.plan()
        self.assertEqual(result["status"], "proposed", result)
        self.assertEqual(result["selection"]["label"], "runB/S0003")
        self.assertEqual(result["selection"]["node_id"], 5)
        self.assertEqual(result["selection"]["expected_storage_sha256"],
                         {"capture.mcap": sha256_file(Path(result["selection"]["bag"]) / "capture.mcap")})
        self.assertEqual(result["station_count"], 6)
        json.dumps(result)

    def test_small_inventory_does_not_round_up_fraction_allowance(self):
        self.assertBlocked(self.fixture.plan(max_fraction=.02), "limit reached")

    def test_running_and_non_registration_failures_never_exclude(self):
        for key, value in (("status", "running"), ("stage", "fusion"), ("finished_utc", None)):
            with self.subTest(key=key):
                old = self.fixture.report[key]
                self.fixture.report[key] = value
                self.assertBlocked(self.fixture.plan(), "completed registration failure")
                self.fixture.report[key] = old

    def test_failure_node_order_cannot_be_rebound(self):
        self.fixture.failure["stations"] = list(reversed(self.fixture.labels))
        self.assertBlocked(self.fixture.plan(), "node order")

    def test_sha_tampering_fails_closed(self):
        self.fixture.import_path.write_text("{}")
        self.assertBlocked(plan_exclusion(self.fixture.report_path, max_fraction=.5), "SHA-256")

    def test_unknown_failure_oom_and_graph_ambiguity(self):
        for status in ("ambiguous_graph", "joint_budget_exceeded", "error", "ray_conflict"):
            with self.subTest(status=status):
                self.fixture.joint["status"] = status
                self.assertBlocked(self.fixture.plan())
        self.fixture.joint["status"] = "insufficient_cross_session_consensus"
        self.fixture.failure["error"] = "CUDA out of memory"
        self.assertBlocked(self.fixture.plan(), "runtime failure")

    def test_incomplete_or_overflowed_repair_is_not_station_evidence(self):
        auto = self.fixture.joint["auto_connectivity"]
        auto["rounds"][0]["completed"] = 1
        self.assertBlocked(self.fixture.plan(), "incomplete")
        auto["rounds"][0]["completed"] = 2
        auto["searches_completed"] = 3
        self.assertBlocked(self.fixture.plan(), "exceeded")

    def test_empty_final_round_is_completed_without_checkpoint(self):
        auto = self.fixture.joint["auto_connectivity"]
        auto["rounds"].append({"round": 2, "completed": 0,
                               "plan": {"pairs": [], "thresholds_unchanged": True}})
        self.assertEqual(self.fixture.plan()["status"], "proposed")

    def test_no_capacity_deficit_never_uses_raw_ray_conflicts_or_zero_pairs_log(self):
        requirement = self.fixture.diagnosis["requirements"][-1]
        requirement["deficient"] = False
        requirement["available"] = {"pairs": 3, "old_stations": 3, "new_stations": 1}
        self.fixture.diagnosis["deficient_units"] = []
        self.fixture.failure["error"] += "; zero pairs; observed_ray_conflict_forward"
        self.assertBlocked(self.fixture.plan(), "no attributable")

    def test_multi_station_capacity_failure_never_removes_road_segment(self):
        requirement = self.fixture.diagnosis["requirements"][0]
        requirement["deficient"] = True
        requirement["available"] = {"pairs": 1, "old_stations": 1, "new_stations": 1}
        self.fixture.diagnosis["deficient_units"].append(requirement["unit"])
        self.assertBlocked(self.fixture.plan(), "road segment")

    def test_mismatched_local_unit_sessions_and_nodes_fail_closed(self):
        self.fixture.diagnosis["requirements"][-1]["session"] = "runA"
        self.assertBlocked(self.fixture.plan(), "node/session mismatch")

    def test_cherry_picked_diagnosis_is_blocked(self):
        self.fixture.diagnosis["requirements"] = self.fixture.diagnosis["requirements"][-1:]
        self.assertBlocked(self.fixture.plan())

    def test_threshold_claim_must_match_actual_counts_and_gates(self):
        self.fixture.diagnosis["requirements"][-1]["required"]["pairs"] = 4
        self.assertBlocked(self.fixture.plan(), "support requirements")

    def test_source_provenance_mismatch_and_cloud_tampering(self):
        cloud = Path(self.fixture.manifests[next(reversed(self.fixture.manifests))]["stations"][-1]["cloud"])
        cloud.write_bytes(b"tampered")
        self.assertBlocked(self.fixture.plan(), "PCD content changed")

    def test_migrated_cache_preserves_labels_root_and_initial_limits(self):
        migrated = FailureFixture(Path(self.directory.name) / "migration", count=5, raw_root=self.fixture.raw_root)
        migrated.migrate_from(self.fixture)
        result = migrated.plan(excluded_history=[{"selection": {"label": "runB/S0003"}}], initial_station_count=6)
        self.assertEqual(result["status"], "proposed", result)
        self.assertEqual(result["excluded_count"], 1)
        self.assertEqual(result["selection"]["label"], "runB/S0002")
        self.assertEqual(result["original_root_label"], "runA/S0000")
        self.assertBlocked(migrated.plan(max_exclusions=1), "limit reached")
        self.assertBlocked(migrated.plan(initial_station_count=7), "initial station count")

    def test_unknown_original_root_lineage_is_blocked(self):
        self.fixture.report["cache_migration"] = {"path": "/missing"}
        self.assertBlocked(self.fixture.plan(), "root binding")


if __name__ == "__main__":
    unittest.main()
