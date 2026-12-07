#!/usr/bin/env python3
"""Supervise complete builds; remove only attributable isolated stations.

This app deliberately lives outside the running registration source set. It
does not change graph, visibility, fusion, or geographic acceptance thresholds.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time

DEFAULT_DATA = Path('/data/HD_Map_Generation_Stop_Go_Data')
DEFAULT_EXCLUDED = Path('/data/HD_Map_Generation_Stop_Go_Excluded')


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@contextmanager
def recovery_lock(audit_dir):
    audit_dir.mkdir(parents=True, exist_ok=True)
    with (audit_dir / 'supervisor.lock').open('a+') as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError('another recovery supervisor already owns this build') from error
        yield


class BuildRunner:
    """Forward cancellation to the child; cancellation never excludes a bag."""
    def __init__(self):
        self.child = None
        self.cancelled = None

    def stop(self, signum, frame):
        self.cancelled = signum
        if self.child is not None and self.child.poll() is None:
            os.killpg(self.child.pid, signum)
        else:
            raise KeyboardInterrupt

    def __call__(self, command, env):
        if self.cancelled:
            raise KeyboardInterrupt
        self.child = subprocess.Popen(command, env=env, start_new_session=True)
        try:
            code = self.child.wait()
        finally:
            if self.child.poll() is None:
                os.killpg(self.child.pid, signal.SIGTERM)
                try:
                    self.child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(self.child.pid, signal.SIGKILL)
                    self.child.wait()
            self.child = None
        if self.cancelled or code < 0 or code in (130, 137, 143):
            raise KeyboardInterrupt
        return code


def _unit_state(unit):
    if not unit or unit.startswith('-') or '/' in unit or '\x00' in unit:
        raise ValueError('invalid systemd unit')
    result = subprocess.run(['systemctl', '--user', 'show', unit,
        '--property=LoadState', '--property=ActiveState', '--property=Result',
        '--property=ExecMainCode', '--property=ExecMainStatus', '--property=ExecStart'],
        text=True, capture_output=True, check=True, timeout=15)
    values = dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)
    if values.get('LoadState') != 'loaded':
        raise ValueError('the specified systemd unit is not loaded')
    return values


def wait_for_unit(unit, output):
    """A manual stop, OOM, signal, or missing unit must never trigger recovery."""
    print('auto recovery: waiting for ' + unit, flush=True)
    while True:
        state = _unit_state(unit)
        if not re.search(r'(?:^|[\s;])' + re.escape(str(output)) + r'(?=$|[\s;])',
                         state.get('ExecStart', '')):
            raise ValueError('watched unit does not name this build output')
        if state['ActiveState'] in ('active', 'activating', 'deactivating', 'reloading'):
            time.sleep(10)
            continue
        if state.get('Result') not in ('exit-code', 'success'):
            raise ValueError('unit ended for a non-build reason: ' + str(state.get('Result')))
        if state.get('ExecMainCode') != '1' or state.get('ExecMainStatus') not in ('0', '1'):
            raise ValueError('unit did not finish with a normal builder exit code')
        return int(state['ExecMainStatus'])


def _dependencies(project):
    sys.path.insert(0, str(project / 'tools/stop_go'))
    from policy import plan_exclusion
    from quarantine import quarantine_station
    from cache_chain import prepare_next_migration
    from resume_migrated_build import resume_command
    return plan_exclusion, quarantine_station, prepare_next_migration, resume_command


def assert_build_stopped(output):
    """Do not race a failed-report write with a still-alive builder/worker."""
    scripts = {'build_vehicle_map.py', 'register_stations.py', 'resume_migrated_build.py'}
    for entry in Path('/proc').iterdir():
        if not entry.name.isdecimal() or int(entry.name) == os.getpid():
            continue
        try:
            if entry.stat().st_uid != os.getuid():
                continue
            words = entry.joinpath('cmdline').read_bytes().split(b'\0')
            args = [word.decode(errors='replace') for word in words if word]
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError as error:
            raise ValueError('cannot verify that all build workers stopped') from error
        if not any(Path(arg).name in scripts for arg in args):
            continue
        for i, arg in enumerate(args[:-1]):
            if arg == '--output-dir':
                candidate = Path(args[i + 1]).expanduser().resolve()
                if candidate == output or candidate.is_relative_to(output):
                    raise ValueError(f'build worker {entry.name} is still running for {output}')


def supervise(initial_output, *, project, initial_command=None, initial_env=None,
              wait_unit=None, data_root=DEFAULT_DATA, excluded_root=DEFAULT_EXCLUDED,
              max_exclusions=5, max_fraction=0.02, dependencies=None, runner=None):
    """Audit → prepare verified package → quarantine → rerun all remaining stages."""
    initial_output = Path(initial_output).expanduser().resolve()
    project = Path(project).expanduser().resolve()
    data_root = Path(data_root).expanduser().resolve()
    excluded_root = Path(excluded_root).expanduser().resolve()
    if initial_output.is_relative_to(data_root) or initial_output.is_relative_to(project):
        raise ValueError('build output must be outside raw data and the project')
    if max_exclusions < 1 or not 0 < max_fraction <= 0.02:
        raise ValueError('require max_exclusions >= 1 and 0 < max_fraction <= 0.02')
    if max_exclusions > 5:
        raise ValueError('automatic exclusion limit cannot exceed 5')
    if initial_command is not None and (initial_output.exists() or wait_unit):
        raise ValueError('a new command requires a new output and no watched unit')
    audit = initial_output.with_name(initial_output.name + '_auto_recovery')
    report_path = audit / 'recovery_report.json'
    with recovery_lock(audit):
        # Never silently restart after a crash or launch a duplicate attempt.
        if report_path.exists():
            raise ValueError('recovery audit already exists; inspect ' + str(report_path))
        plan, quarantine, prepare, resume = dependencies or _dependencies(project)
        run = runner or BuildRunner()
        state = dict(schema_version=1, started_utc=timestamp(), status='running',
            initial_output=str(initial_output), current_output=str(initial_output),
            quality_thresholds_changed=False, release_approved=False,
            independent_validation='not_run', excluded_stations=[], attempts=[],
            coverage_changed=False, limits=dict(max_exclusions=max_exclusions,
                                                max_fraction=max_fraction),
            source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in Path(__file__).parent.glob('*.py')})
        current = initial_output
        initial_count = None

        def save(phase, **updates):
            state.update(phase=phase, updated_utc=timestamp(), **updates)
            atomic_json(report_path, state)

        def check_stop():
            if (audit / 'STOP').exists() or getattr(run, 'cancelled', None):
                raise KeyboardInterrupt

        try:
            save('waiting' if wait_unit else 'initial_build')
            code = wait_for_unit(wait_unit, current) if wait_unit else None
            check_stop()
            if initial_command is not None:
                code = run(initial_command, initial_env or os.environ.copy())
            while True:
                build_path = current / 'build_report.json'
                if not build_path.is_file():
                    raise ValueError('no completed build report: ' + str(build_path))
                build = json.loads(build_path.read_text())
                if build.get('stage') == 'complete' and code in (None, 0) and build.get('status') != 'failed':
                    save('complete', status='complete', final_output=str(current),
                         final_build_status=build.get('status'), finished_utc=timestamp())
                    print('auto recovery: complete; final output=' + str(current), flush=True)
                    return 0
                if build.get('status') != 'failed' or build.get('stage') != 'registration':
                    raise ValueError('only a completed registration rejection is eligible')
                if code not in (None, 1):
                    raise ValueError('child exit code disagrees with the failed build report')
                check_stop()
                assert_build_stopped(current)
                save('diagnosing', current_output=str(current))
                proposal = plan(build_path, excluded_history=state['excluded_stations'],
                    initial_station_count=initial_count, max_exclusions=max_exclusions,
                    max_fraction=max_fraction)
                state['last_diagnosis'] = proposal
                if proposal.get('status') != 'proposed':
                    save('blocked', status='blocked', reason=proposal.get('reason', proposal.get('reasons')))
                    print('auto recovery: no safe attributable station; see ' + str(report_path), flush=True)
                    return code or 1
                selection = proposal['selection']
                if initial_count is None:
                    initial_count = proposal['station_count']
                    state['initial_station_count'] = initial_count
                number = len(state['excluded_stations']) + 1
                next_output = initial_output.with_name(initial_output.name + f'_auto{number:02d}')
                package_dir = audit / f'package_{number:02d}'
                if next_output.exists() or package_dir.exists():
                    raise ValueError('automatic recovery output already exists; inspect the audit')
                attempt = dict(number=number, source_build=str(build_path), selection=selection,
                               output=str(next_output), package_dir=str(package_dir), phase='preparing')
                state['attempts'].append(attempt)
                save('preparing')
                check_stop()
                package = prepare(build_path, [selection['bag']], package_dir, project=project)
                # Verify source/code/numerical settings and complete command BEFORE any raw move.
                command, env = resume(package, next_output, project=project)
                attempt.update(package=str(package), command=command, phase='prepared')
                save('prepared')
                check_stop()
                assert_build_stopped(current)
                receipt = quarantine(selection, root=data_root, excluded_root=excluded_root)
                excluded = dict(selection=selection, receipt=receipt)
                state['excluded_stations'].append(excluded)
                state['coverage_changed'] = True
                attempt.update(receipt=receipt, phase='quarantined')
                save('quarantined')
                # Keep the retained station labels and skip only incident pairs. The full
                # graph, raw visibility, fusion and GNSS validation run again in the child.
                current = next_output
                save('rebuilding', current_output=str(current))
                print('auto recovery: excluded ' + str(selection.get('label', selection['bag'])) +
                      '; next output=' + str(current), flush=True)
                check_stop()
                code = run(command, env)
                attempt.update(phase='finished', return_code=code)
                save('child_finished')
        except KeyboardInterrupt:
            save('interrupted', status='interrupted', reason='operator or process cancellation')
            return 130
        except Exception as error:
            save('blocked', status='blocked', reason=str(error))
            print('auto recovery stopped: ' + str(error) + '; audit=' + str(report_path),
                  file=sys.stderr, flush=True)
            return 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--output-dir', type=Path, required=True,
                        help='new initial output, or existing completed failed output with --resume')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--wait-unit', help='wait for this existing systemd unit before reading its failure')
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--excluded-root', type=Path, default=DEFAULT_EXCLUDED)
    parser.add_argument('--max-exclusions', type=int, default=5)
    parser.add_argument('--max-fraction', type=float, default=0.02)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command
    if command[:1] == ['--']:
        command = command[1:]
    if args.resume == bool(command) or (args.wait_unit and not args.resume):
        parser.error('use --resume [--wait-unit UNIT] or provide -- COMMAND')
    run = BuildRunner()
    previous = {sig: signal.signal(sig, run.stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        return supervise(args.output_dir, project=args.project,
            initial_command=command or None, wait_unit=args.wait_unit,
            data_root=args.data_root, excluded_root=args.excluded_root,
            max_exclusions=args.max_exclusions, max_fraction=args.max_fraction, runner=run)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == '__main__':
    raise SystemExit(main())
