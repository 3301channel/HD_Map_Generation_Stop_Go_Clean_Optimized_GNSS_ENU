"""Discover only explicitly selected capture runs, without opening bag storage."""
from __future__ import annotations

import json
from pathlib import Path

from import_vehicle_bags import discover_bags, natural_key, safe_name


def resolve_runs_text(config_path, override=None):
    """Resolve an editable JSON run list, retaining any explicit RUNS override.

    ``{"runs": null}`` explicitly requests full-root discovery. Otherwise runs
    must be a nonempty list of distinct safe directory names. Missing/invalid
    configuration never silently broadens the selection to all captures.
    """
    if override is not None:
        return override
    path = Path(config_path).expanduser()
    try:
        config = json.loads(path.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f'{path}: cannot read valid run selection configuration: {error}') from error
    if not isinstance(config, dict) or 'runs' not in config:
        raise ValueError(f'{path}: configuration requires a "runs" field')
    runs = config['runs']
    if runs is None:
        return None
    if not isinstance(runs, list) or not runs:
        raise ValueError(f'{path}: runs must be a nonempty list of run names or null')
    for run in runs:
        if not isinstance(run, str):
            raise ValueError(f'{path}: every run name must be a string')
        safe_name(run, 'configured run name')
    if len(set(runs)) != len(runs):
        raise ValueError(f'{path}: runs contains duplicate run names')
    return ' '.join(runs)


def _inventory(root):
    """Audit metadata/storage only beneath this selected, canonical root."""
    metadata, storage = set(), set()
    for path in root.rglob('*'):
        if path.is_symlink():
            try:
                target = path.resolve(strict=True)
            except (OSError, RuntimeError) as error:
                raise ValueError(f'{path}: invalid symbolic link') from error
            if not target.is_relative_to(root):
                raise ValueError(f'{path}: symbolic link escapes selected capture root')
        if path.name == 'metadata.yaml':
            if not path.is_file() or not path.read_bytes().strip():
                raise ValueError(f'{path}: empty or invalid bag metadata')
            metadata.add(path.parent.resolve())
        elif path.suffix.lower() in {'.mcap', '.db3'} and path.is_file():
            storage.add(path.resolve())
    return metadata, storage


def _discover_root(root, lidar_topic, seen_bags):
    metadata, storage = _inventory(root)
    records = discover_bags(root, lidar_topic=lidar_topic)
    discovered, indexed_storage = set(), set()
    for record in records:
        bag = Path(record['bag']).resolve()
        if not bag.is_relative_to(root):
            raise ValueError(f'{bag}: discovered bag escapes selected capture root')
        if bag in seen_bags:
            raise ValueError(f'duplicate real bag: {bag}')
        seen_bags.add(bag)
        discovered.add(bag)
        for name in record['storage_files']:
            path = (bag / name).resolve()
            if not path.is_relative_to(bag):
                raise ValueError(f'{path}: storage file escapes bag directory')
            indexed_storage.add(path)
    if metadata != discovered:
        missing = sorted(map(str, metadata - discovered), key=natural_key)
        raise ValueError(f'{root}: bag metadata was not discovered: {missing}')
    orphaned = sorted(map(str, storage - indexed_storage), key=natural_key)
    if orphaned:
        raise ValueError(f'{root}: unindexed storage files (missing from bag metadata): {orphaned}')
    return records


def discover_selected_runs(base, runs_text, lidar_topic='/rslidar_points'):
    """Return ``(records, selected_runs)`` after metadata-only discovery.

    ``runs_text=None`` retains full-root discovery and its existing identities;
    the second return value is then None. Otherwise RUNS is a nonempty,
    whitespace-separated list of direct child directory names, returned in
    natural order. Each selected run is ordered by start time and natural bag
    path, then assigned its original run/Sxxxx identity, including nested bags.

    No unselected child is traversed. Empty metadata and unindexed .mcap/.db3
    files fail only within the selected scope. Run aliases must be selected by
    their canonical direct-child name so labels agree with full-root discovery.
    """
    base = Path(base).expanduser().resolve()
    if not base.is_dir():
        raise ValueError(f'{base}: capture root does not exist')
    if runs_text is None:
        return _discover_root(base, lidar_topic, set()), None
    if not isinstance(runs_text, str):
        raise ValueError('RUNS must be a whitespace-separated string of run names')
    names = runs_text.split()
    if not names:
        raise ValueError('RUNS was explicitly empty; provide one or more run names')
    if len(set(names)) != len(names):
        raise ValueError('RUNS contains duplicate run names')
    roots = {}
    for name in names:
        safe_name(name, 'run name')
        candidate = base / name
        try:
            resolved = candidate.resolve(strict=True)
        except (OSError, RuntimeError) as error:
            raise ValueError(f'unknown or invalid run {name!r}: {candidate}') from error
        if not resolved.is_relative_to(base):
            raise ValueError(f'{candidate}: run symbolic link escapes capture root')
        if not resolved.is_dir():
            raise ValueError(f'{candidate}: selected run is not a directory')
        if resolved.parent != base or resolved.name != name:
            raise ValueError(f'{candidate}: select the canonical direct-child run name instead of an alias')
        if (resolved / 'metadata.yaml').exists():
            raise ValueError(f'{candidate}: RUNS requires a run directory containing bags, not a single bag directory')
        if resolved in roots.values():
            raise ValueError(f'{candidate}: duplicate real run directory')
        roots[name] = resolved
    selected_runs = sorted(names, key=natural_key)
    records, seen_bags = [], set()
    for run in selected_runs:
        found = _discover_root(roots[run], lidar_topic, seen_bags)
        ordered = sorted(found, key=lambda item: (item['start_time_ns'], natural_key(item['bag'])))
        for index, original in enumerate(ordered):
            record = dict(original)
            station = f'S{index:04d}'
            record.update(session=run, station_id=station, physical_station_id=f'{run}/{station}')
            records.append(record)
    return records, selected_runs
