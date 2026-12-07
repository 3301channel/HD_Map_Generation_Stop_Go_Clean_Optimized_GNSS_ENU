#!/usr/bin/env python3
"""Build the bundled GPU sources for Ubuntu 22.04 / CPython 3.10.

Only build/portable is written. A successful build produces a receipt for the
separate install_runtime.py step; it does not import GPU modules or run mapping.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / 'vendor/gpu'
MANIFEST = VENDOR / 'SOURCE_MANIFEST.json'
SNAPSHOT = ROOT / 'source_snapshot.json'
EXTENSION = 'cupoch.cpython-310-x86_64-linux-gnu.so'
TARGETS = (
    'runtime/cupoch_patched/cupoch/' + EXTENSION,
    'tools/stop_go/libstrict_normal_cuda.so',
    'tools/stop_go/libray_cuda.so',
)
PATCHES = {
    'minimal_eigenvalue_fix.patch': '4b3effbcb56692cf15bbb3a525de239ee1bfe8a18594d55968a56b0ce00030ca',
    'cuda_12_8_build_compatibility.patch': '443d392cccfc43a96c42b9e7e7228cc28011e98a288c8a38317eff3e3566b555',
}
NUMERICAL_SHA = '8f7d25fe1f7087d49abe9a804a45a13654a177f782c772fd31d3d3d27a547266'
CCCL_SHA = 'e27678a9d583f9994e591367e864425e722050a9ee1d721b2bd736b442b768d4'
GENERATED_HEADERS = {
    'src/cupoch/cupoch_config.h',
    'src/cupoch/visualization/shader/shader.h',
    'third_party/libSGM/include/libsgm_config.h',
}
# This recipe predates Blackwell and uses CCCL 2.2.0. A newer toolkit-recognized
# architecture alone does not establish compatibility of this source set.
SUPPORTED_ARCHITECTURES = ('75', '80', '86', '87', '89', '90')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def clean_environment():
    env = dict(os.environ, CCACHE_DISABLE='1', PYTHONDONTWRITEBYTECODE='1', LC_ALL='C')
    for key in ('CFLAGS', 'CXXFLAGS', 'CPPFLAGS', 'LDFLAGS', 'CUDAFLAGS',
                'NVCC_PREPEND_FLAGS', 'NVCC_APPEND_FLAGS', 'PYTHONPATH',
                'LD_PRELOAD', 'LD_LIBRARY_PATH', 'LIBRARY_PATH', 'CPATH',
                'CPLUS_INCLUDE_PATH', 'C_INCLUDE_PATH', 'CMAKE_PREFIX_PATH',
                'CC', 'CXX', 'CUDAHOSTCXX', 'NVCC_CCBIN', 'CUDAARCHS', 'CUDACXX',
                'CMAKE_TOOLCHAIN_FILE', 'CMAKE_GENERATOR', 'CMAKE_GENERATOR_PLATFORM',
                'CMAKE_GENERATOR_TOOLSET', 'PKG_CONFIG_PATH', 'PKG_CONFIG_LIBDIR',
                'PKG_CONFIG_SYSROOT_DIR', 'CUDA_PATH', 'CUDA_BIN_PATH'):
        env.pop(key, None)
    return env


def capture(argv, env):
    result = subprocess.run([str(value) for value in argv], env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if result.returncode:
        raise RuntimeError('Command failed: ' + ' '.join(map(str, argv)) + '\n' + result.stderr.strip())
    return result.stdout.strip()


def executable(name):
    value = shutil.which(str(name))
    if value is None:
        raise RuntimeError('Required executable missing: ' + str(name))
    return str(Path(value).absolute())


def verify_vendor():
    payload = json.loads(MANIFEST.read_text(encoding='utf-8'))
    if payload.get('schema') != 'hdmap_humble_gpu_vendor_manifest_v1':
        raise RuntimeError('Unknown GPU vendor manifest schema')
    files = payload['files']
    actual = set()
    for path in VENDOR.rglob('*'):
        if path.is_symlink():
            raise RuntimeError('GPU vendor tree contains an unrecorded symlink: ' + str(path))
        if path.is_file() and path != MANIFEST:
            actual.add(path.relative_to(VENDOR).as_posix())
    if actual != set(files):
        raise RuntimeError('GPU vendor file set changed: ' + repr(sorted(actual.symmetric_difference(files))[:20]))
    for relative, record in files.items():
        path = VENDOR / relative
        if not path.resolve().is_relative_to(VENDOR.resolve()) or path.stat().st_size != record['size_bytes'] or sha(path) != record['sha256']:
            raise RuntimeError('GPU vendor source changed: ' + relative)
    for name, expected in PATCHES.items():
        if sha(VENDOR / 'patches' / name) != expected:
            raise RuntimeError('Historical reviewed patch changed: ' + name)
    if sha(VENDOR / 'cupoch_source/src/cupoch/utility/eigenvalue.inl') != NUMERICAL_SHA:
        raise RuntimeError('Reviewed numerical source identity changed')
    if sha(VENDOR / 'cccl_v2.2.0.tar.gz') != CCCL_SHA:
        raise RuntimeError('CCCL 2.2.0 source archive changed')
    return payload


def normalize_arch(value):
    value = re.sub(r'^(sm_|compute_)', '', value.strip().lower()).replace('.', '')
    if value not in SUPPORTED_ARCHITECTURES:
        raise RuntimeError('This CCCL 2.2.0 recipe accepts architectures ' + ', '.join(SUPPORTED_ARCHITECTURES)
                           + '; other architectures require a separately reviewed compatible source/toolchain recipe')
    return value


def inspect_host(args, env):
    if platform.system() != 'Linux' or platform.machine() != 'x86_64':
        raise RuntimeError('Build on an Ubuntu 22.04 x86_64 host')
    release = platform.freedesktop_os_release()
    if release.get('ID') != 'ubuntu' or release.get('VERSION_ID') != '22.04':
        raise RuntimeError('This Humble recipe requires Ubuntu 22.04; this host is ' + release.get('PRETTY_NAME', repr(release)))
    python = executable(args.python)
    probe = ("import json,platform,sys,sysconfig;print(json.dumps({"
             "'executable':sys.executable,'implementation':platform.python_implementation(),"
             "'version':sys.version,'major_minor':list(sys.version_info[:2]),"
             "'ext_suffix':sysconfig.get_config_var('EXT_SUFFIX'),'include':sysconfig.get_path('include'),"
             "'libdir':sysconfig.get_config_var('LIBDIR'),'ldlibrary':sysconfig.get_config_var('LDLIBRARY'),"
             "'soabi':sysconfig.get_config_var('SOABI')}))")
    py = json.loads(capture([python, '-I', '-B', '-c', probe], env))
    if py['major_minor'] != [3, 10] or py['implementation'] != 'CPython' or 'cupoch' + py['ext_suffix'] != EXTENSION:
        raise RuntimeError('The selected interpreter must be Linux x86_64 CPython 3.10')
    python_lib = Path(py['libdir']) / py['ldlibrary']
    if not python_lib.is_file() or not (Path(py['include']) / 'Python.h').is_file():
        raise RuntimeError('Python 3.10 development headers/shared library missing; install python3.10-dev')
    py['library'] = str(python_lib.resolve())
    compilers = {}
    for role, name in (('cc', args.cc), ('cxx', args.cxx)):
        path = executable(name)
        if capture([path, '-dumpfullversion'], env).split('.')[0] != '11':
            raise RuntimeError('This recipe requires GCC/G++ 11: ' + name)
        compilers[role] = {'path': path, 'version': capture([path, '--version'], env), 'sha256': sha(Path(path).resolve())}
    tools = {name: executable(name) for name in ('cmake', 'ninja', 'pkg-config', 'readelf', 'nm', 'ldd')}
    cmake_version = capture([tools['cmake'], '--version'], env).splitlines()[0]
    match = re.search(r'(\d+)\.(\d+)', cmake_version)
    if match is None or not (3, 22) <= tuple(map(int, match.groups())) < (4, 0):
        raise RuntimeError('Use CMake >= 3.22 and < 4.0; Ubuntu 22.04 supplies 3.22.1')
    eigen_version = capture([tools['pkg-config'], '--modversion', 'eigen3'], env)
    if eigen_version != '3.4.0':
        raise RuntimeError('This recipe requires system Eigen 3.4.0; found ' + eigen_version)
    candidates = [Path(args.cuda_root).expanduser()] if args.cuda_root else [
        Path(p) for p in (os.environ.get('CUDA_ROOT'), os.environ.get('CUDA_HOME'),
                         '/usr/local/cuda-12.8', '/usr/local/cuda') if p]
    if not args.cuda_root and shutil.which('nvcc'):
        candidates.append(Path(shutil.which('nvcc')).resolve().parent.parent)
    cuda_root = None
    for candidate in candidates:
        if (candidate / 'bin/nvcc').is_file():
            version = capture([candidate / 'bin/nvcc', '--version'], env)
            if re.search(r'release 12\.8(?:\D|$)', version):
                cuda_root, nvcc_version = candidate.resolve(), version
                break
    if cuda_root is None:
        raise RuntimeError('CUDA Toolkit 12.8 missing; pass --cuda-root /path/to/cuda-12.8')
    nvcc = cuda_root / 'bin/nvcc'
    cudart = (cuda_root / 'lib64/libcudart.so').resolve(strict=True)
    inventory, gpu_error = [], None
    try:
        query = capture(['nvidia-smi', '--query-gpu=name,uuid,driver_version,compute_cap', '--format=csv,noheader'], env)
        for line in query.splitlines():
            name, uuid, driver, capability = [value.strip() for value in line.split(',')]
            inventory.append({'name': name, 'uuid': uuid, 'driver_version': driver, 'compute_capability': capability})
    except (OSError, ValueError, RuntimeError) as error:
        gpu_error = str(error)
    if not inventory and not args.compile_without_gpu_access:
        raise RuntimeError('No visible NVIDIA GPU; offline compilation requires --compile-without-gpu-access and an explicit --cuda-arch. ' + str(gpu_error))
    if args.cuda_arch == 'auto':
        if args.compile_without_gpu_access:
            raise RuntimeError('--compile-without-gpu-access requires an explicit --cuda-arch')
        architectures = {normalize_arch(gpu['compute_capability']) for gpu in inventory}
        if len(architectures) != 1:
            raise RuntimeError('Auto architecture requires visible GPUs of one architecture; pass --cuda-arch explicitly')
        arch = architectures.pop()
    else:
        arch = normalize_arch(args.cuda_arch)
    visible_arches = {re.sub(r'\.', '', gpu['compute_capability']) for gpu in inventory}
    if not args.compile_without_gpu_access and arch not in visible_arches:
        raise RuntimeError('Requested architecture does not match an available GPU; use an explicit offline cross-build if intended')
    if 'sm_' + arch not in capture([nvcc, '--list-gpu-code'], env).split():
        raise RuntimeError('Selected NVCC cannot compile sm_' + arch)
    return {'os_release': release, 'python': py, 'compilers': compilers, 'tools': tools,
            'cmake_version': cmake_version, 'ninja_version': capture([tools['ninja'], '--version'], env),
            'eigen_version': eigen_version, 'cuda_root': str(cuda_root), 'nvcc_version': nvcc_version,
            'nvcc_sha256': sha(nvcc), 'cuda_runtime': str(cudart), 'cuda_runtime_sha256': sha(cudart),
            'cuda_arch': arch, 'gpu_inventory': inventory, 'gpu_probe_error': gpu_error,
            'gpu_access_verified': bool(inventory), 'compile_without_gpu_access': args.compile_without_gpu_access}


def verify_source_copy(source, manifest):
    expected = {rel.removeprefix('cupoch_source/'): record for rel, record in manifest['files'].items()
                if rel.startswith('cupoch_source/')}
    actual = {p.relative_to(source).as_posix() for p in source.rglob('*') if p.is_file() or p.is_symlink()}
    if actual - GENERATED_HEADERS != set(expected):
        raise RuntimeError('Build source copy differs from recorded input; preserve it and use a fresh build directory')
    for relative, record in expected.items():
        path = source / relative
        if path.is_symlink() or sha(path) != record['sha256']:
            raise RuntimeError('Build source copy was changed: ' + relative)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--python', default=str(ROOT / '.venv/bin/python') if (ROOT / '.venv/bin/python').exists() else '/usr/bin/python3.10')
    parser.add_argument('--cuda-root', help='CUDA Toolkit 12.8 root; auto-discovered by default')
    parser.add_argument('--cuda-arch', default='auto', help='auto, 75, 80, 86, 87, 89 or 90; also accepts 8.9/sm_89')
    parser.add_argument('--cc', default='gcc-11')
    parser.add_argument('--cxx', default='g++-11')
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--resume', action='store_true', help='Resume only an identical source and toolchain request')
    parser.add_argument('--compile-without-gpu-access', action='store_true', help='Compile for an explicit architecture without GPU access; does not validate GPU computation')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    env = clean_environment()
    # The source snapshot identity is captured before any build command.
    snapshot_sha = sha(SNAPSHOT)
    vendor_manifest_sha = sha(MANIFEST)
    script_sha = sha(Path(__file__))
    manifest = verify_vendor()
    verifier = ROOT / 'scripts/portable/verify_bundle.py'
    capture([sys.executable, '-B', verifier], env)
    host = inspect_host(args, env)
    py, arch = host['python'], host['cuda_arch']
    cc, cxx = host['compilers']['cc']['path'], host['compilers']['cxx']['path']
    cuda_root = Path(host['cuda_root'])
    nvcc = cuda_root / 'bin/nvcc'
    env.update(CC=cc, CXX=cxx, CUDAHOSTCXX=cc, NVCC_CCBIN=cc)
    kernel_sources = {f'tools/stop_go/{stem}.cu': sha(ROOT / f'tools/stop_go/{stem}.cu')
                      for stem in ('strict_normal_cuda', 'ray_cuda')}
    request = {'schema': 'hdmap_humble_gpu_build_request_v1', 'project_root': str(ROOT),
               'source_snapshot_sha256': snapshot_sha, 'vendor_manifest_sha256': vendor_manifest_sha,
               'build_script_sha256': script_sha, 'kernel_source_sha256': kernel_sources,
               'host': host, 'patch_sha256': PATCHES, 'cupoch_use_fast_math': True,
               'kernel_use_fast_math': False, 'use_rmm': False, 'targets': list(TARGETS)}
    portable = ROOT / 'build/portable'
    if any(p.is_symlink() for p in (ROOT / 'build', portable)) or not portable.resolve().is_relative_to(ROOT):
        raise RuntimeError('build/portable must be inside this project, without escaping symlinks')
    portable.mkdir(parents=True, exist_ok=True)
    lock_path = portable / '.gpu_build.lock'
    if lock_path.is_symlink():
        raise RuntimeError('GPU build lock must not be a symlink')
    lock = lock_path.open('a+')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    work = portable / 'gpu'
    request_path = work / 'build_request.json'
    receipt_path = portable / 'gpu_build.json'
    report = None
    report_path = None
    try:
        if work.is_symlink() or receipt_path.is_symlink():
            raise RuntimeError('Build work/receipt paths must not be symlinks')
        if work.exists() and any(p.is_symlink() and not p.resolve().is_relative_to(work) for p in work.rglob('*')):
            raise RuntimeError('Build directory contains an escaping symlink; preserve it and use a fresh build directory')
        if work.exists() or receipt_path.exists():
            if not args.resume or not request_path.is_file() or json.loads(request_path.read_text()) != request:
                raise RuntimeError('An existing GPU build must be preserved. Use --resume only with exactly the same source/toolchain, or move build/portable/gpu and gpu_build.json aside explicitly')
        else:
            work.mkdir()
            write_json(request_path, request)
        logdir = work / 'logs' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        logdir.mkdir(parents=True)
        report_path = logdir / 'build_attempt.json'
        report = {'schema': 'hdmap_humble_gpu_build_attempt_v1', 'status': 'running',
                  'started_utc': utc(), 'commands': [], 'build_request': request,
                  'gpu_tests_executed': False, 'mapping_executed': False, 'runtime_import_executed': False}
        write_json(report_path, report)
        if receipt_path.exists():
            receipt_path.rename(logdir / 'previous_gpu_build.json')

        def run(label, argv, required=True):
            argv = [str(value) for value in argv]
            record = {'label': label, 'argv': argv, 'cwd': str(ROOT), 'started_utc': utc(),
                      'log': str(logdir / (label + '.log'))}
            report['commands'].append(record)
            write_json(report_path, report)
            print('[build] ' + label, flush=True)
            with Path(record['log']).open('w', encoding='utf-8') as output:
                result = subprocess.run(argv, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT, check=False)
            record.update(exit_code=result.returncode, finished_utc=utc())
            write_json(report_path, report)
            if result.returncode and required:
                raise RuntimeError(f"{label} failed with exit {result.returncode}: {record['log']}")
            return Path(record['log']).read_text(encoding='utf-8', errors='replace'), result.returncode

        source = work / 'source/cupoch'
        if not source.exists():
            shutil.copytree(VENDOR / 'cupoch_source', source)
        verify_source_copy(source, manifest)
        kernel_copy = work / 'source/kernels'
        kernel_copy.mkdir(parents=True, exist_ok=True)
        for relative, expected in kernel_sources.items():
            copied = kernel_copy / Path(relative).name
            if copied.exists() and sha(copied) != expected:
                raise RuntimeError('Staged kernel source differs; preserve it and use a fresh build directory: ' + str(copied))
            if not copied.exists():
                shutil.copy2(ROOT / relative, copied)
        build = work / 'cmake'
        cccl = VENDOR / 'cccl-2.2.0'
        configure = [host['tools']['cmake'], '-S', source, '-B', build, '-G', 'Ninja',
            f'-DCMAKE_C_COMPILER={cc}', f'-DCMAKE_CXX_COMPILER={cxx}',
            f'-DCUDA_HOST_COMPILER={cc}', f'-DCMAKE_CUDA_HOST_COMPILER={cc}',
            f'-DCMAKE_CUDA_COMPILER={nvcc}', f'-DCUDA_TOOLKIT_ROOT_DIR={cuda_root}',
            '-DCMAKE_BUILD_TYPE=Release', f'-DCMAKE_CUDA_ARCHITECTURES={arch}', f'-DCUDA_ARCH_BIN={arch[:-1]}.{arch[-1]}',
            '-DCUDA_NVCC_FLAGS=-std=c++17', '-DBUILD_UNIT_TESTS=OFF', '-DBUILD_EIGEN3=OFF', '-DUSE_RMM=OFF',
            '-DBUILD_GLEW=ON', '-DBUILD_GLFW=ON', '-DBUILD_PNG=ON', '-DBUILD_JSONCPP=ON',
            '-DBUILD_JPEG=ON', '-DBUILD_PYBIND11=ON', '-DBUILD_PYTHON_MODULE=ON',
            '-DCMAKE_DISABLE_FIND_PACKAGE_pybind11=TRUE', f"-DPYTHON_EXECUTABLE={py['executable']}",
            f"-DPYTHON_INCLUDE_DIR={py['include']}", f"-DPYTHON_LIBRARY={py['library']}",
            f'-DCUPOCH_CCCL_ROOT={cccl}', '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
            '-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON', f"-DCMAKE_INSTALL_RPATH={cuda_root / 'lib64'}"]
        run('configure', configure)
        cache = (build / 'CMakeCache.txt').read_text()
        if 'PYTHON_VERSION:INTERNAL=3.10.' not in cache or py['ext_suffix'] not in cache:
            raise RuntimeError('CMake did not configure the requested Python 3.10 ABI')
        if 'USE_RMM:BOOL=OFF' not in cache or 'BUILD_EIGEN3:BOOL=OFF' not in cache:
            raise RuntimeError('CMake changed the reviewed allocator/Eigen configuration')
        run('build_turbojpeg', [host['tools']['cmake'], '--build', build, '--target', 'ext_turbojpeg', '--parallel', args.jobs])
        run('build_cupoch', [host['tools']['cmake'], '--build', build, '--target', 'cupoch', '--parallel', args.jobs])
        lib = build / 'lib/python' / EXTENSION
        if not lib.is_file():
            raise RuntimeError('Expected newly built CPython 3.10 extension missing: ' + str(lib))
        generated = build / 'src/cupoch/registration/CMakeFiles/cupoch_registration.dir/cupoch_registration_generated_generalized_icp.cu.o.Release.cmake'
        generated_text = generated.read_text()
        match = re.search(r'set\(CUDA_NVCC_INCLUDE_DIRS\s+\[=*\[(.*?)\]=*\]\)', generated_text, re.S)
        if match is None:
            match = re.search(r'set\(CUDA_NVCC_INCLUDE_DIRS\s+"([^"]*)"\)', generated_text)
        if match is None:
            raise RuntimeError('Cannot verify legacy FindCUDA GICP include order')
        includes = match.group(1).split(';')
        expected_includes = [str(cccl / 'thrust'), str(cccl / 'cub'), str(cccl / 'libcudacxx/include')]
        if includes[:3] != expected_includes or '--use_fast_math' not in generated_text or 'sm_' + arch not in generated_text:
            raise RuntimeError('GICP generated command lost CCCL precedence, fast math, or selected architecture')
        artifacts_dir = work / 'artifacts'
        artifacts_dir.mkdir(exist_ok=True)
        artifact_paths = {TARGETS[0]: lib}
        kernel_builds = {}
        for stem, flags in [('strict_normal_cuda', ['--fmad=false', '--ftz=false', '--prec-div=true', '--prec-sqrt=true']),
                            ('ray_cuda', ['--fmad=false'])]:
            src = kernel_copy / (stem + '.cu')
            artifact = artifacts_dir / ('lib' + stem + '.so')
            command = [nvcc, '-ccbin', cxx, '-std=c++17', '-O3', '-arch=sm_' + arch, *flags,
                       '-Xcompiler=-fPIC', '-shared', src, '-Xlinker=-rpath', f"-Xlinker={cuda_root / 'lib64'}", '-o', artifact]
            run('build_' + stem, command)
            target = 'tools/stop_go/' + artifact.name
            artifact_paths[target] = artifact
            kernel_builds[target] = {'source': 'tools/stop_go/' + stem + '.cu',
                                     'source_sha256': sha(src), 'command': [str(value) for value in command], 'use_fast_math': False}
        exports_text, _ = run('python_exported_symbols', [host['tools']['nm'], '-D', '--defined-only', py['library']])
        python_exports = {line.split()[-1].split('@')[0] for line in exports_text.splitlines() if line.split()}
        expected_exports = {
            TARGETS[0]: {'PyInit_cupoch'},
            TARGETS[1]: {'hdmap_strict_normal_abi_version', 'hdmap_strict_normal_estimate_f64', 'hdmap_strict_normal_filter_f64',
                         'hdmap_strict_normal_synchronize', 'hdmap_strict_normal_error_string'},
            TARGETS[2]: {'hdmap_ray_kernel_abi_version', 'hdmap_ray_neighbours', 'hdmap_ray_prepare_f64',
                         'hdmap_ray_frame_masks_f64', 'hdmap_ray_cuda_synchronize', 'hdmap_ray_cuda_error_string'},
        }
        elf_checks = {}
        for target, artifact in artifact_paths.items():
            label = artifact.name.split('.')[0]
            elf, _ = run(label + '_readelf', [host['tools']['readelf'], '-d', artifact])
            dependencies, _ = run(label + '_ldd', [host['tools']['ldd'], artifact])
            if 'not found' in dependencies or str(ROOT) in elf:
                raise RuntimeError(label + ' has a missing dependency or an absolute project/build path in its dynamic section')
            relocation, exit_code = run(label + '_ldd_relocations', [host['tools']['ldd'], '-r', artifact], required=False)
            unresolved = set(re.findall(r'undefined symbol:\s+(\S+)', relocation))
            supplied = {name for name in unresolved if target == TARGETS[0] and name.startswith(('Py', '_Py')) and name in python_exports}
            unexpected = sorted(unresolved - supplied)
            if unexpected or 'not found' in relocation or (exit_code and not unresolved):
                raise RuntimeError(f'{label} relocation audit failed: exit={exit_code}, unexpected={unexpected}')
            exported, _ = run(label + '_exports', [host['tools']['nm'], '-D', '--defined-only', artifact])
            symbols = {line.split()[-1].split('@')[0] for line in exported.splitlines() if line.split()}
            if not expected_exports[target].issubset(symbols):
                raise RuntimeError(label + ' is missing required exported API symbols')
            elf_checks[target] = {'dependencies_missing': False, 'absolute_build_rpath': False,
                                  'ldd_output': dependencies, 'ldd_relocation_exit_code': exit_code,
                                  'python_api_symbols_supplied_by_interpreter': sorted(supplied),
                                  'unexpected_undefined_symbols': unexpected, 'required_exports_found': sorted(expected_exports[target]),
                                  'path_tags': [line.strip() for line in elf.splitlines() if '(RPATH)' in line or '(RUNPATH)' in line]}
        verify_vendor()
        verify_source_copy(source, manifest)
        if sha(SNAPSHOT) != snapshot_sha or sha(MANIFEST) != vendor_manifest_sha or sha(Path(__file__)) != script_sha:
            raise RuntimeError('Source snapshot, vendor manifest or build script changed during compilation')
        for relative, expected in kernel_sources.items():
            if sha(ROOT / relative) != expected:
                raise RuntimeError('Kernel source changed during compilation: ' + relative)
        run('verify_bundle_after_build', [sys.executable, '-B', verifier])
        receipt = {'schema': 'hdmap_humble_gpu_build_v1', 'status': 'built', 'finished_utc': utc(),
                   'source_snapshot_sha256': snapshot_sha, 'vendor_manifest_sha256': vendor_manifest_sha,
                   'vendor_manifest': 'vendor/gpu/SOURCE_MANIFEST.json', 'python': py,
                   'cuda_root': str(cuda_root), 'cuda_arch': arch, 'toolchain': host,
                   'artifacts': {target: {'path': str(artifact.resolve()), 'sha256': sha(artifact)} for target, artifact in artifact_paths.items()},
                   'kernel_source_sha256': kernel_sources, 'kernel_builds': kernel_builds, 'elf_checks': elf_checks,
                   'build_request': request, 'build_attempt_report': str(report_path), 'build_script_sha256': script_sha,
                   'cmake_cache_sha256': sha(build / 'CMakeCache.txt'), 'gicp_generated_command_sha256': sha(generated),
                   'nvcc_headers_priority': includes, 'source_files_reverified_after_build': True,
                   'generated_source_headers_sha256': {relative: sha(source / relative) for relative in sorted(GENERATED_HEADERS)},
                   'gpu_tests_executed': False, 'numerically_validated': False, 'mapping_executed': False,
                   'runtime_import_executed': False, 'installed': False}
        report.update(status='built', finished_utc=utc(), receipt=str(receipt_path))
        write_json(report_path, report)
        write_json(receipt_path, receipt)
        print(json.dumps({'status': 'built', 'receipt': str(receipt_path), 'numerically_validated': False}, indent=2))
        print('Next: ' + str(py['executable']) + ' scripts/portable/install_runtime.py --receipt build/portable/gpu_build.json')
        print('Then run scripts/portable/check_environment.py --backend gpu before a separately chosen small sample.')
    except BaseException as error:
        if report is not None:
            report.update(status='failed', finished_utc=utc(), error=f'{type(error).__name__}: {error}')
            write_json(report_path, report)
        raise
    finally:
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit('GPU build stopped: ' + str(error))
