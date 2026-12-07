"""Conservative, read-only station exclusion planning from completed evidence.

This policy never treats a failed registration as evidence that every uninitialized
station is bad. Only a singleton local component with a measured capacity deficit
after the configured connectivity search can be proposed. A proposal is not a
claim of sensor damage, nor acceptance of the reduced map.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re


class EvidenceError(ValueError):
    """Evidence is incomplete, changed, or inconsistent."""


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _check(condition, message):
    if not condition:
        raise EvidenceError(message)


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _path(value, base):
    _check(isinstance(value, str) and bool(value), "missing evidence path")
    path = Path(value).expanduser()
    return path if path.is_absolute() else Path(base) / path


def _json(path, expected=None):
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected is not None:
        _check(_digest(expected) and digest == expected, f"SHA-256 mismatch: {path}")
    data = json.loads(raw)
    _check(isinstance(data, dict), f"not a JSON object: {path}")
    return data, digest


def _positive_int(value, message, zero=False):
    _check(type(value) is int and value >= (0 if zero else 1), message)
    return value


def _label(session, station):
    _check(isinstance(session, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", session),
           "unknown session/root identity")
    _check(isinstance(station, str) and re.fullmatch(r"S[0-9]+", station),
           "unknown station/root identity")
    return f"{session}/{station}"


def validate_source_provenance(source):
    """Return the exact filename-to-content binding; no raw data is read here."""
    _check(isinstance(source, dict) and source.get("schema_version") == 1,
           "missing source provenance")
    _check(isinstance(source.get("bag"), str) and Path(source["bag"]).is_absolute(),
           "raw bag identity is not absolute")
    records = source.get("storage_files_sha256")
    _check(isinstance(records, list) and bool(records), "missing raw storage hashes")
    result = {}
    for record in records:
        name, digest = record.get("name"), record.get("sha256")
        _check(isinstance(name, str) and name not in {"", ".", ".."}
               and Path(name).name == name and name.endswith(".mcap")
               and name not in result and _digest(digest), "invalid/duplicate MCAP storage identity")
        result[name] = digest
    content = hashlib.sha256("\n".join(sorted(result.values())).encode()).hexdigest()
    _check(source.get("bag_content_sha256") == content, "bag content digest is inconsistent")
    frames = source.get("pointcloud_frame_sha256")
    _check(source.get("frame_hash_scope") == "all_lidar_messages_before_trimming"
           and isinstance(frames, list) and bool(frames) and all(_digest(x) for x in frames),
           "missing all-frame PointCloud source identity")
    _positive_int(source.get("lidar_message_count"), "missing LiDAR message count")
    return result


def _load_inventory(report, report_path, failure=None):
    """Load bound import/session manifests, retaining their original label order."""
    base = report_path.parent
    import_path = _path(report.get("import_report"), base)
    _check(_digest(report.get("import_report_sha256")), "import report is not SHA-bound")
    imported, import_hash = _json(import_path, report["import_report_sha256"])
    _check(imported.get("status") == "complete", "import is not complete")
    bindings = report.get("source_manifest_sha256")
    _check(isinstance(bindings, dict) and bool(bindings), "session manifests are not SHA-bound")
    if failure is not None:
        _check(failure.get("station_manifest_sha256") == bindings,
               "failure and build use different session manifests")
    sessions = imported.get("sessions")
    bags = imported.get("bags")
    _check(isinstance(sessions, list) and bool(sessions) and isinstance(bags, list),
           "missing imported sessions or bags")
    bag_by_label = {}
    for bag in bags:
        label = _label(bag.get("session"), bag.get("station_id"))
        _check(label not in bag_by_label and bag.get("physical_station_id") == label,
               "duplicate or inconsistent imported station identity")
        bag_by_label[label] = bag
    inventory = {}
    labels = []
    used_bindings = set()
    session_names = set()
    for session_record in sessions:
        session = session_record.get("session")
        _check(session not in session_names, "duplicate imported session")
        session_names.add(session)
        manifest_key = session_record.get("manifest")
        _check(manifest_key in bindings, "imported session manifest has no build binding")
        manifest_path = _path(manifest_key, import_path.parent)
        manifest, manifest_hash = _json(manifest_path, bindings[manifest_key])
        used_bindings.add(manifest_key)
        _check(manifest.get("session") == session, "session manifest identity mismatch")
        stations = manifest.get("stations")
        _check(isinstance(stations, list) and bool(stations), "empty/unknown station manifest")
        by_id = {station["station_id"]: station for station in stations}
        order = manifest.get("station_order")
        _check(len(by_id) == len(stations) and isinstance(order, list)
               and len(order) == len(by_id) and set(order) == set(by_id), "invalid station order")
        _check(session_record.get("stations") == len(stations), "imported station count mismatch")
        for station_id in order:
            station = by_id[station_id]
            label = _label(session, station_id)
            _check(label not in inventory and station.get("physical_station_id") == label,
                   "duplicate or changed physical station identity")
            _check(label in bag_by_label, "station has no imported raw bag identity")
            bag = bag_by_label[label]
            _check(station.get("source_provenance") == bag.get("source_provenance"),
                   "station and import raw source provenance differ")
            _check(bag.get("bag") == (station.get("source_provenance") or {}).get("bag"),
                   "raw bag path differs from provenance")
            labels.append(label)
            inventory[label] = {"station": station, "bag_record": bag,
                                "manifest_path": str(manifest_path), "manifest_sha256": manifest_hash,
                                "cloud": str(_path(station.get("cloud"), manifest_path.parent))}
    _check(set(bindings) == used_bindings and set(bag_by_label) == set(labels),
           "unmatched import/session manifest evidence")
    if failure is not None:
        _check(failure.get("stations") == labels, "failure node order differs from bound station manifests")
    return labels, inventory, {"path": str(import_path), "sha256": import_hash}


def _lineage(report, report_path, current_labels, current_inventory):
    """Recover original root/count across SHA-bound cache migration generations."""
    seen = {str(report_path)}
    ancestor_labels = current_labels
    minimum_sessions = _positive_int(report.get("parameters", {}).get("minimum_sessions"),
                                    "unknown original minimum session requirement")
    while report.get("cache_migration"):
        migration = report["cache_migration"]
        _check(isinstance(migration, dict), "unknown migration/root lineage")
        source = migration.get("source_build_report")
        _check(isinstance(source, dict) and _digest(source.get("sha256")), "unknown original root binding")
        _check(_digest(migration.get("sha256")), "migration manifest is not SHA-bound")
        package, _ = _json(_path(migration.get("path"), report_path.parent), migration["sha256"])
        _check(package.get("source_build_report") == source
               and package.get("labels") == ancestor_labels
               and package.get("original_labels_and_physical_ids_preserved") is True,
               "migration manifest disagrees with original station/root lineage")
        source_path = _path(source.get("path"), report_path.parent)
        _check(str(source_path) not in seen and len(seen) < 64, "cyclic/overlong migration lineage")
        seen.add(str(source_path))
        report, _ = _json(source_path, source["sha256"])
        ancestor_labels, ancestor_inventory, _ = _load_inventory(report, source_path)
        _check(set(current_labels) <= set(ancestor_labels), "migrated stations absent from original inventory")
        _check(report.get("parameters", {}).get("minimum_sessions") == minimum_sessions,
               "original minimum independent sessions was changed")
        for label in current_labels:
            old, new = ancestor_inventory[label]["station"], current_inventory[label]["station"]
            _check(old.get("source_provenance") == new.get("source_provenance")
                   and old.get("cloud_sha256") == new.get("cloud_sha256"),
                   "migrated station label refers to changed original data")
        report_path = source_path
    _check(bool(ancestor_labels) and ancestor_labels[0] == current_labels[0],
           "original node 0/root label was removed or changed")
    return ancestor_labels


def _completed_collection(report, joint, labels):
    migration = report.get("cache_migration")
    if not migration:
        _check(joint.get("checkpoint_complete") is True, "registration candidate checkpoint incomplete")
        return
    package, _ = _json(migration["path"], migration["sha256"])
    inherited = joint.get("cache_migration") or {}
    _check(inherited.get("manifest") == migration["path"]
           and inherited.get("manifest_sha256") == migration["sha256"]
           and inherited.get("cached_pairs") == package.get("retained_pair_count")
           and inherited.get("retained_attempts") == package.get("retained_attempts")
           and joint.get("cached_pairs") == package.get("retained_pair_count")
           and inherited.get("exact_arrays_preserved") is True
           and inherited.get("graph_accepted") is False
           and inherited.get("all_graph_and_final_raw_checks_recomputed") is True
           and package.get("labels") == labels
           and package.get("station_manifest_sha256") == report.get("source_manifest_sha256")
           and package.get("filtered_import_report") == {
               "path": report.get("import_report"), "sha256": report.get("import_report_sha256")},
           "registration does not bind its completed migrated candidate inventory")
    # The controller fully verifies journal chains before preparing the next
    # package, before quarantine. Here we bind the completed failure to its input.


def _search_errors(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"search_limited", "budget_overflow", "overflow", "oom"} and item:
                return True
            if key == "backend_errors" and item:
                return True
            if key == "status" and isinstance(item, str) and any(
                word in item.lower() for word in ("budget_exceeded", "budget_overflow", "ambiguous", "error", "oom")
            ):
                return True
            if _search_errors(item):
                return True
    elif isinstance(value, list):
        return any(_search_errors(item) for item in value)
    return False


def _diagnose(failure, report, labels):
    joint = failure.get("joint_selection") or {}
    status = joint.get("status")
    _check(status in {"insufficient_cross_session_consensus", "disconnected", "disconnected_graph",
                      "disconnected_candidate_graph"}, "failure is not attributable consensus/connectivity failure")
    _check(not _search_errors(joint) and not _search_errors(failure.get("validation_backend", {})),
           "search overflow, ambiguous graph, or backend error cannot identify a bad station")
    error_text = (str(failure.get("error", "")) + " " + str(report.get("error", ""))).lower()
    _check(not any(word in error_text for word in ("out of memory", "out-of-memory", "cuda error", "traceback",
                                                    "sigkill", "segmentation", "budget exceeded", "budget overflow")),
           "runtime failure cannot identify a bad station")
    auto = joint.get("auto_connectivity") or {}
    _check(report.get("parameters", {}).get("auto_connectivity") is True,
           "automatic connectivity repair was not enabled")
    _check(auto.get("status") == "search_complete" and auto.get("quality_thresholds_changed") is False,
           "bounded connectivity repair is incomplete or changed quality thresholds")
    _completed_collection(report, joint, labels)
    maximum_pairs = _positive_int(auto.get("maximum_pairs"), "invalid connectivity pair budget")
    maximum_rounds = _positive_int(auto.get("maximum_rounds"), "invalid connectivity round budget")
    _check(maximum_pairs == report["parameters"].get("auto_connectivity_max_pairs")
           and maximum_rounds == report["parameters"].get("auto_connectivity_rounds"),
           "connectivity repair budgets differ from the build parameters")
    completed = _positive_int(auto.get("searches_completed"), "invalid completed search count", zero=True)
    rounds = auto.get("rounds")
    _check(isinstance(rounds, list) and len(rounds) <= maximum_rounds and completed <= maximum_pairs,
           "connectivity search exceeded its configured budget")
    total = 0
    for index, entry in enumerate(rounds, 1):
        plan = entry.get("plan") or {}
        count = _positive_int(entry.get("completed"), "incomplete connectivity round", zero=True)
        _check(entry.get("round") == index and isinstance(plan.get("pairs"), list)
               and count == len(plan["pairs"]),
               "connectivity round/checkpoint is incomplete")
        if count:
            _check((entry.get("checkpoint") or {}).get("checkpoint_complete") is True,
                   "connectivity round/checkpoint is incomplete")
        else:
            _check(index == len(rounds), "empty connectivity round is not the final round")
        for pair in plan["pairs"]:
            _check(type(pair.get("target")) is int and type(pair.get("source")) is int
                   and 0 <= pair["target"] < pair["source"] < len(labels),
                   "connectivity search contains unknown/reversed node indices")
        _check(plan.get("thresholds_unchanged") is True, "connectivity repair changed thresholds")
        total += count
    _check(total == completed, "connectivity completed search count mismatch")
    diagnosis = auto.get("final_diagnosis") or {}
    _check(diagnosis.get("station_count") == len(labels)
           and diagnosis.get("capacity_is_only_a_necessary_condition") is True
           and diagnosis.get("thresholds_unchanged") is True
           and diagnosis.get("full_joint_and_final_checks_required") is True
           and diagnosis.get("removed_stations") == 0,
           "final capacity diagnosis is missing, incompatible, or changed stations/thresholds")
    _check(joint.get("station_count") == len(labels), "joint graph station count mismatch")
    _check(joint.get("original_session_identity_preserved") is True,
           "joint graph did not preserve independent session identity")
    units, unit_sessions = joint.get("local_units"), joint.get("local_unit_sessions")
    components = joint.get("session_components")
    _check(isinstance(units, dict) and isinstance(unit_sessions, dict) and isinstance(components, dict),
           "missing local-component/session attribution")
    covered = []
    for unit_id, unit in units.items():
        nodes = unit.get("nodes")
        session = unit.get("original_session")
        _check(isinstance(nodes, list) and bool(nodes) and unit_sessions.get(unit_id) == session,
               "local unit session identity mismatch")
        for node in nodes:
            _check(type(node) is int and 0 <= node < len(labels)
                   and labels[node].split("/")[0] == session, "local unit node identity mismatch")
        _check(nodes in components.get(session, []), "local unit is not a recorded session component")
        covered.extend(nodes)
    _check(sorted(covered) == list(range(len(labels))), "local units do not partition the station graph")
    _check(set(unit_sessions) == set(units), "local-unit session inventory differs")
    expected_components = {}
    for unit in units.values():
        expected_components.setdefault(unit["original_session"], []).append(tuple(unit["nodes"]))
    _check(set(components) == set(expected_components)
           and all(sorted(tuple(nodes) for nodes in components[session]) == sorted(expected)
                   for session, expected in expected_components.items()),
           "session components contradict the local-unit partition")
    root_units = [key for key, value in units.items() if 0 in value["nodes"]]
    root_unit = root_units[0]
    placed = set(units[root_unit]["nodes"])
    minimum_cross = _positive_int(joint.get("minimum_cross_pairs"), "unknown cross-pair threshold")
    minimum_endpoints = _positive_int(joint.get("minimum_cross_stations"), "unknown endpoint threshold")
    _check(minimum_cross >= 2 and minimum_endpoints >= 2, "cross-session quality gates were weakened")
    _check(minimum_cross == report["parameters"].get("joint_minimum_cross_pairs", 3)
           and minimum_endpoints == report["parameters"].get("joint_minimum_cross_stations", 2),
           "cross-session support thresholds differ from build parameters")
    required_entries = diagnosis.get("requirements")
    _check(isinstance(required_entries, list) and bool(required_entries), "no final capacity requirements")
    deficient = []
    seen = set()
    for requirement in required_entries:
        unit_id = requirement.get("unit")
        _check(unit_id in units and unit_id not in seen, "unknown or duplicate deficient-unit requirement")
        seen.add(unit_id)
        unit = units[unit_id]
        _check(requirement.get("nodes") == unit["nodes"]
               and requirement.get("session") == unit["original_session"], "capacity requirement node/session mismatch")
        required, available = requirement.get("required", {}), requirement.get("available", {})
        for key in ("pairs", "old_stations", "new_stations"):
            _positive_int(required.get(key), "invalid capacity requirement")
            _positive_int(available.get(key), "invalid measured capacity", zero=True)
        new_count = len(unit["nodes"])
        expected_required = {"pairs": min(minimum_cross, len(placed) * new_count),
                             "old_stations": min(minimum_endpoints, len(placed)),
                             "new_stations": min(minimum_endpoints, new_count)}
        _check(required == expected_required, "capacity diagnosis changed cross-session support requirements")
        _check(available["old_stations"] <= len(placed) and available["new_stations"] <= new_count
               and max(available["old_stations"], available["new_stations"]) <= available["pairs"]
               <= available["old_stations"] * available["new_stations"], "impossible measured capacity counts")
        deficit = required["pairs"] < 2 or any(available[key] < required[key] for key in required)
        _check(requirement.get("deficient") is deficit, "capacity deficit flag disagrees with measured counts")
        _check(requirement.get("at_least_two_pairs_possible") is (required["pairs"] >= 2),
               "capacity diagnosis has contradictory possible-pair flag")
        if deficit:
            deficient.append(requirement)
        placed.update(unit["nodes"])
    _check(seen == set(units) - {root_unit}, "final requirements omit or repeat non-root local components")
    _check(set(diagnosis.get("deficient_units", [])) == {entry["unit"] for entry in deficient},
           "deficient-unit list disagrees with final capacity requirements")
    _check(bool(deficient), "no attributable capacity deficit; no station can be excluded")
    _check(all(len(entry["nodes"]) == 1 for entry in deficient),
           "capacity failure includes a multi-station component; refusing to remove a road segment")
    # A planned final probe may remain when the configured repair budget is spent.
    # This is distinct from a solver budget overflow, which is blocked above.
    return sorted(deficient, key=lambda entry: labels[entry["nodes"][0]]), auto


def _history_labels(history):
    labels = set()
    for entry in history:
        if isinstance(entry, str):
            label = entry
        elif isinstance(entry, dict):
            selected = entry.get("selected") or entry.get("selection") or entry
            label = selected.get("label") or selected.get("station_label")
        else:
            label = None
        _check(isinstance(label, str) and "/" in label, "unknown historical exclusion identity")
        session, station = label.split("/", 1)
        labels.add(_label(session, station))
    return labels


def validate_selection_provenance(selection):
    """Recheck the specific bound cloud/import identity before a raw bag move."""
    decision = selection.get("evidence") or {}
    for name in ("build_report", "registration_failure"):
        reference = decision.get(name) or {}
        _check(_digest(reference.get("sha256")), "selection lacks SHA-bound failure/build evidence")
        _json(reference["path"], reference["sha256"])
    binding = selection.get("provenance_bindings") or {}
    manifest_binding, import_binding = binding.get("session_manifest", {}), binding.get("import_report", {})
    for entry in (manifest_binding, import_binding):
        _check(_digest(entry.get("sha256")), "selection lacks a SHA-bound manifest/import report")
    manifest_path = Path(manifest_binding["path"])
    manifest, _ = _json(manifest_path, manifest_binding["sha256"])
    imported, _ = _json(import_binding["path"], import_binding["sha256"])
    label = _label(selection.get("session"), selection.get("station_id"))
    _check(selection.get("label") == label and manifest.get("session") == selection["session"],
           "selected station identity mismatch")
    matches = [entry for entry in manifest["stations"] if entry.get("station_id") == selection["station_id"]]
    imported_matches = [entry for entry in imported["bags"] if entry.get("session") == selection["session"]
                        and entry.get("station_id") == selection["station_id"]]
    _check(len(matches) == len(imported_matches) == 1, "selected station is not unique in bound evidence")
    station, bag = matches[0], imported_matches[0]
    source = station.get("source_provenance")
    _check(station.get("physical_station_id") == bag.get("physical_station_id") == label,
           "selected physical station mismatch")
    _check(source == selection.get("source_provenance") == bag.get("source_provenance"),
           "selected raw provenance differs from bound manifests")
    hashes = validate_source_provenance(source)
    _check(selection.get("expected_storage_sha256") == hashes
           and selection.get("bag") == bag.get("bag") == source["bag"], "selected bag/storage identity mismatch")
    _check(bag.get("storage_id") == "mcap" and set(bag.get("storage_files", [])) == set(hashes),
           "raw storage file inventory mismatch")
    cloud = _path(station.get("cloud"), manifest_path.parent)
    _check(str(cloud) == selection.get("pcd") and _digest(station.get("cloud_sha256"))
           and selection.get("pcd_sha256") == station["cloud_sha256"]
           and sha256_file(cloud) == station["cloud_sha256"], "selected PCD content changed")
    return hashes


def plan_exclusion(build_report_path, *, excluded_history=(), initial_station_count=None,
                   max_exclusions=5, max_fraction=.02):
    """Return a JSON-serializable proposed singleton or an explicit blocked reason.

    No files are written and no raw bag hashes are computed here. Quarantine
    revalidates provenance and all original MCAP bytes before its atomic move.
    """
    report_path = Path(build_report_path).expanduser().absolute()
    result = {"schema_version": 1, "status": "blocked", "build_report": str(report_path)}
    try:
        report, report_hash = _json(report_path)
        _check(report.get("status") == "failed" and report.get("stage") == "registration"
               and bool(report.get("finished_utc")), "build is not a completed registration failure")
        failure_path = report_path.parent / "registration" / "registration_failure.json"
        failure, failure_hash = _json(failure_path)
        _check(failure.get("status") == "failed" and failure.get("station_poses_exported") is False,
               "registration failure record is incomplete or already exported poses")
        labels, inventory, import_binding = _load_inventory(report, report_path, failure)
        original_labels = _lineage(report, report_path, labels, inventory)
        historical = _history_labels(excluded_history) | (set(original_labels) - set(labels))
        _check(not (historical & set(labels)), "excluded station still present in current graph")
        _check(historical <= set(original_labels), "historical exclusions absent from original bound inventory")
        count = len(labels) + len(historical)
        if initial_station_count is not None:
            _check(type(initial_station_count) is int and initial_station_count == count,
                   "initial station count disagrees with preserved inventory/history")
        _positive_int(max_exclusions, "invalid maximum exclusions")
        _check(isinstance(max_fraction, (int, float)) and not isinstance(max_fraction, bool)
               and math.isfinite(max_fraction) and 0 < max_fraction <= 1, "invalid exclusion fraction")
        allowed = min(5, max_exclusions, math.floor(count * max_fraction + 1e-12))
        result.update(initial_station_count=count, station_count=count, current_station_count=len(labels),
                      excluded_count=len(historical), maximum_allowed_exclusions=allowed,
                      original_root_label=original_labels[0])
        _check(len(historical) < allowed, "cumulative exclusion count/fraction limit reached")
        minimum_sessions = _positive_int(report.get("parameters", {}).get("minimum_sessions"),
                                         "unknown original minimum session requirement")
        session_counts = Counter(label.split("/")[0] for label in labels)
        _check(len(labels) > 2 and len(session_counts) >= minimum_sessions,
               "too few remaining stations or independent sessions")
        deficient, auto = _diagnose(failure, report, labels)
        eligible = [entry for entry in deficient if entry["nodes"][0] != 0
                    and labels[entry["nodes"][0]] != original_labels[0]
                    and session_counts[entry["session"]] > 1]
        _check(bool(eligible), "all attributable stations are protected roots or last stations in a session")
        entry = eligible[0]
        node = entry["nodes"][0]
        label = labels[node]
        evidence = inventory[label]
        station, bag = evidence["station"], evidence["bag_record"]
        source = station.get("source_provenance")
        hashes = validate_source_provenance(source)
        selection = {
            "label": label, "station_label": label, "session": entry["session"],
            "station_id": station["station_id"], "node_id": node, "run_id": report_path.parent.name,
            "bag": bag["bag"], "pcd": evidence["cloud"], "pcd_sha256": station.get("cloud_sha256"),
            "source_provenance": source, "expected_storage_sha256": hashes,
            "expected_bag_content_sha256": source["bag_content_sha256"],
            "provenance_bindings": {"import_report": import_binding,
                                    "session_manifest": {"path": evidence["manifest_path"],
                                                         "sha256": evidence["manifest_sha256"]}},
            "evidence": {"build_report": {"path": str(report_path), "sha256": report_hash},
                         "registration_failure": {"path": str(failure_path), "sha256": failure_hash},
                         "local_unit": entry["unit"], "capacity": entry,
                         "bounded_searches_completed": auto["searches_completed"],
                         "bounded_rounds_completed": len(auto["rounds"]),
                         "quality_thresholds_changed": False},
        }
        validate_selection_provenance(selection)
        result.update(status="proposed", selected=selection, selection=selection,
                      reason="singleton_local_unit_capacity_deficit_after_bounded_repair",
                      reason_detail="One station remains below the unchanged cross-session support requirement after completed bounded repair; remove one station, then rerun every registration and map acceptance gate.")
    except (EvidenceError, OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
        result.update(status="blocked", reason=str(exc))
    return result
