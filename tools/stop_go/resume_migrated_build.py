#!/usr/bin/env python3
"""Replay the complete original builder with verified removal-only cached inputs."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

import build_vehicle_map as build


def replay_arguments(parameters, *, manifest, output, gnss_config, migration, migration_sha256):
    """Serialize every recorded parameter using the builder's own parser."""
    parser = build.parser()
    actions = {action.dest: action for action in parser._actions if action.dest != 'help'}
    replaced = {'bag_root', 'manifest', 'output_dir', 'gnss_config',
                'cache_migration', 'cache_migration_sha256'}
    unknown = set(parameters) - set(actions)
    missing = set(actions) - set(parameters) - replaced
    if unknown or missing:
        raise ValueError(f'cannot replay complete builder parameters: unknown={sorted(unknown)}, missing={sorted(missing)}')
    values = dict(parameters, bag_root=None, manifest=str(manifest), output_dir=str(output),
                  gnss_config=str(gnss_config) if gnss_config else None,
                  cache_migration=str(migration), cache_migration_sha256=migration_sha256)
    result = []
    for name, action in actions.items():
        value = values.get(name)
        if value is None:
            continue
        if not action.option_strings:
            result.append(str(value))
        elif isinstance(action, argparse.BooleanOptionalAction):
            if type(value) is not bool:
                raise ValueError(f'invalid recorded boolean parameter: {name}')
            result.append(next(option for option in action.option_strings
                               if option.startswith('--no-') == (not value)))
        elif isinstance(action, argparse._StoreTrueAction):
            if type(value) is not bool:
                raise ValueError(f'invalid recorded boolean parameter: {name}')
            if value:
                result.append(action.option_strings[0])
        else:
            result.extend([action.option_strings[0], str(value)])
    # Catch unsupported values before any output is created or subprocess starts.
    parsed = parser.parse_args(result)
    for name, value in values.items():
        actual = getattr(parsed, name)
        if isinstance(actual, Path):
            actual = str(actual)
        if actual != value:
            raise ValueError(f'replayed builder parameter changed: {name}')
    return result


def resume_command(manifest_path, output_dir, *, project=None):
    from candidate_cache_migration import verify_cache_migration
    project = Path(project or Path(__file__).resolve().parents[2]).resolve()
    manifest_path = Path(manifest_path).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise ValueError('choose a new complete-build output directory')
    package_sha256 = build.digest(manifest_path)
    migration = verify_cache_migration(manifest_path, expected_sha256=package_sha256,
                                       current_project=project)
    gnss = migration.get('filtered_gnss_config')
    arguments = replay_arguments(migration['build_parameters'],
        manifest=migration['filtered_capture_manifest']['path'], output=output,
        gnss_config=gnss['path'] if gnss else None,
        migration=manifest_path, migration_sha256=package_sha256)
    parsed = build.parser().parse_args(arguments)
    build.verify_migrated_build_arguments(parsed, migration)
    if any((parent / 'metadata.yaml').is_file() for parent in output.parents):
        raise ValueError('migration output must not be inside a ROS bag')
    environment = migration['registration_environment']
    executable = environment['executable']
    if not Path(executable).is_file():
        raise ValueError('original Python executable is unavailable: ' + executable)
    thread_environment = environment['thread_environment']
    required = {'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'}
    if set(thread_environment) != required:
        raise ValueError('original registration thread environment is incomplete')
    env = os.environ.copy()
    for name, value in thread_environment.items():
        if value is None:
            env.pop(name, None)
        elif isinstance(value, str):
            env[name] = value
        else:
            raise ValueError('invalid original registration thread environment: ' + name)
    # These nonnumerical settings match the original build shell launcher.
    env.update(PYTHONDONTWRITEBYTECODE='1', MALLOC_ARENA_MAX='2')
    return [executable, '-B', '-u', str(project / 'tools/stop_go/build_vehicle_map.py'), *arguments], env


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-migration', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--print-command', action='store_true',
                        help='verify and print the complete command without starting a build')
    args = parser.parse_args(argv)
    try:
        command, env = resume_command(args.cache_migration, args.output_dir)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.error(str(error))
    environment_flags = []
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'PYTHONDONTWRITEBYTECODE', 'MALLOC_ARENA_MAX'):
        if name not in env:
            environment_flags.extend(['-u', name])
    environment_flags.extend(f'{name}={env[name]}' for name in
        ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
         'PYTHONDONTWRITEBYTECODE', 'MALLOC_ARENA_MAX') if name in env)
    print(shlex.join(['env', *environment_flags, *command]), flush=True)
    return 0 if args.print_command else subprocess.call(command, env=env)


if __name__ == '__main__':
    raise SystemExit(main())
