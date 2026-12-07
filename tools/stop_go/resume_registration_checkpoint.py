"""Resume an optimized-version joint search into NEW registration output.

Uses the recorded registration command and existing imported stations. It does
not restart import, fusion, or the original build service/report.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resume_command(build_report, output_dir, *, tools_dir=None):
    tools_dir = Path(tools_dir or Path(__file__).resolve().parent.parent).resolve()
    build_report, output_dir = Path(build_report).resolve(), Path(output_dir).resolve()
    if output_dir.exists():
        raise ValueError('choose a new registration output directory')
    report = json.loads(build_report.read_text())
    sources = report.get('source_sha256', {})
    if not sources or 'stop_go/candidate_journal.py' not in sources:
        raise ValueError('this build predates native pair checkpoints; its in-memory pairs cannot be resumed')
    for name, expected in sources.items():
        file = (tools_dir / name).resolve()
        if not file.is_relative_to(tools_dir) or _sha(file) != expected:
            raise ValueError('resume requires identical source code: ' + name)
    commands = [c for c in report.get('commands', []) if isinstance(c, list) and
                any(Path(str(v)).name == 'register_stations.py' for v in c)]
    if len(commands) != 1:
        raise ValueError('expected exactly one recorded registration command')
    command = commands[0]
    script_index = next(i for i, value in enumerate(command) if Path(str(value)).name == 'register_stations.py')
    args = list(command[script_index + 1:])
    if args.count('--output-dir') != 1:
        raise ValueError('recorded registration output is ambiguous')
    original_output = Path(args[args.index('--output-dir') + 1]).resolve()
    if report.get('output') and output_dir.is_relative_to(Path(report['output']).resolve()):
        raise ValueError('resume output must be outside the previous build output')
    if output_dir.is_relative_to(original_output):
        raise ValueError('resume output must be outside the previous registration output')
    if any((parent / 'metadata.yaml').is_file() for parent in output_dir.parents):
        raise ValueError('resume output must not be inside a ROS bag')
    checkpoint = original_output / 'candidate_checkpoint'
    if '--candidate-checkpoint-dir' in args:
        checkpoint = Path(args[args.index('--candidate-checkpoint-dir') + 1]).resolve()
    for name in ('metadata.json', 'candidates.jsonl', 'lock'):
        if not (checkpoint / name).is_file():
            raise ValueError('missing pair checkpoint: ' + str(checkpoint / name))
    result = []
    index = 0
    while index < len(args):
        name = args[index]
        if name in ('--output-dir', '--candidate-checkpoint-dir', '--resume-candidate-checkpoint'):
            index += 2
            continue
        result.append(name)
        index += 1
    return [sys.executable, '-B', '-u', str(tools_dir / 'stop_go/register_stations.py'),
            *result, '--output-dir', str(output_dir), '--resume-candidate-checkpoint', str(checkpoint)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-report', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--print-command', action='store_true')
    args = parser.parse_args()
    try:
        command = resume_command(args.build_report, args.output_dir)
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    print(shlex.join(command), flush=True)
    return 0 if args.print_command else subprocess.call(command)


if __name__ == '__main__':
    raise SystemExit(main())
