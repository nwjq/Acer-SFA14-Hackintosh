#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Develop the Metal driver in several lanes at once on one Mac, testing on one X1E.

The patches in ../patches stay the published form. Here they become the commits of
a local Git repository under build/, so each lane is a worktree with its own objects,
its own candidate driver and its own directory on the test machine.

  nm.py init                          replay all patches into build/.../dev/main
  nm.py lane NAME [REF]               add a worktree on branch NAME (default main)
  nm.py check [LANE]                  syntax check of the frontend only
  nm.py build [LANE]                  incremental build of the candidate driver
  nm.py run [LANE] PROBE [ARG...]     run probes/PROBE.mm on the X1E with the candidate
  nm.py installed PROBE [ARG...]      the same program with the installed driver
  nm.py mac [LANE] PROBE [ARG...]     run it on this Mac for reference
                                      alone on the GPU, or with --shared next to other tests
  nm.py suite [LANE] [verify option]  verify-geometry.sh with the candidate
  nm.py publish NAME [RANGE]          write a commit or range A..B of dev/main (default HEAD) as
                                      patches/*-NAME.patch, register it and copy its probes
  nm.py install [LANE]                replace the installed driver, with a smoke test and automatic rollback.
                                      Only one that has passed "suite --all", unless --untested is given
  nm.py rollback                      put the previously installed driver back
  nm.py replay                        rebuild dev/main from the patches elsewhere and compare

LANE is optional inside a lane directory. Options before PROBE: --env K=V, --timeout S,
--keep-cache, --file PATH (sent along, available in the current directory).
Settings: X1E_SSH, the command that runs a shell string on the X1E,
X1E_METAL, the directory with src, mesa, build-mesa-arm64e and env.sh.
"""
import hashlib
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

TOOLS = Path(__file__).resolve().parent.parent
ROOT = TOOLS.parent.parent
WORK = ROOT / 'build/stage4-native-metal'
DEV = WORK / 'dev'
MAIN = DEV / 'main'
PASSED = DEV / 'passed'  # drivers that went through the whole suite, by digest
METAL = Path(os.environ.get('X1E_METAL', ROOT.parent / 'metal'))
SSH = shlex.split(os.environ.get('X1E_SSH', str(ROOT.parent / 'rounds/r01/mac')))
REV = 'f884d7ea60213e366d6b3da4d3427ac151b41ad2'
FRONT = 'NativeAdrenoMetalV2.mm'
REMOTE = 'acer-test/lanes'
EARLY = ('v59 smooth upstream-1224 upstream-1226 surface-sync compiler-fixes runtime-fixes large-dispatch '
         'mip-writes threadgroup-memory fix-astc fix-cache-tracking fix-linear-row-copy fix-lrz-stale-depth '
         'astc-hdr etc2 bgra4').split()


def fail(text):
    sys.exit('nm: ' + text)


def sh(*args, **kw):
    kw.setdefault('check', True)
    return subprocess.run([str(a) for a in args], **kw)


def text_of(*args, **kw):
    return sh(*args, stdout=subprocess.PIPE, text=True, **kw).stdout


def native_series():
    found = re.search(r'^geometry=\((.*)\)$', (TOOLS / 'prepare-sources-on-mac.sh').read_text(), re.M)
    return EARLY + found[1].split()


def frontend_series():
    found = re.search(r'^for layer in (.*); do$', (TOOLS / 'build-bundle-on-mac.sh').read_text(), re.M)
    return found[1].split()


def init():
    if MAIN.exists():
        fail(f'{MAIN} exists')
    MAIN.mkdir(parents=True)
    git = ['git', '-C', MAIN]
    sh('git', 'init', '-q', '-b', 'main', MAIN)
    for key, value in {'user.name': 'nm', 'user.email': 'nm@localhost', 'gc.auto': '0', 'core.autocrlf': 'false'}.items():
        sh(*git, 'config', key, value)

    def commit(message):
        sh(*git, 'add', '-Af')
        sh(*git, 'commit', '-q', '--allow-empty', '-m', message)

    (MAIN / 'native').mkdir()
    archive = subprocess.Popen(['git', '-C', str(METAL / 'src'), 'archive', REV], stdout=subprocess.PIPE)
    sh('tar', '-xf', '-', '-C', MAIN / 'native', stdin=archive.stdout)
    if archive.wait():
        fail('cannot read the pinned NativeMetal revision')
    commit('NativeMetal ' + REV[:7])
    for name in native_series():
        sh(*git, 'apply', '--index', '--whitespace=nowarn', '--directory=native', TOOLS / f'patches/NativeMetal-x1e-{name}.patch')
        sh(*git, 'commit', '-q', '-m', f'NativeMetal-x1e-{name}')
    (MAIN / 'frontend').mkdir()
    sh('python3', TOOLS / 'prepare-frontend.py', MAIN / 'native/objc/NativeAdrenoMetalV2' / FRONT, MAIN / 'frontend' / FRONT)
    commit('prepare-frontend.py')
    for name in frontend_series():
        sh(*git, 'apply', '--index', '--whitespace=nowarn', '--directory=frontend', TOOLS / f'patches/{name}.patch')
        sh(*git, 'commit', '-q', '-m', name)
    shutil.copytree(TOOLS / 'probes', MAIN / 'probes')
    (MAIN / '.gitignore').write_text('/out/\n__pycache__/\n/native/target/\n')
    commit('Probes')
    print(MAIN, text_of(*git, 'rev-list', '--count', 'HEAD').strip(), 'commits')


def lane_dir(name):
    path = DEV / name
    if not re.fullmatch(r'[a-z][a-z0-9-]*', name) or not (path / 'frontend').is_dir():
        fail(f'no lane {name}')
    return path


def split_lane(args):
    """Take the lane from the first argument or else from the current directory."""
    if args and re.fullmatch(r'[a-z][a-z0-9-]*', args[0]) and (DEV / args[0] / 'frontend').is_dir():
        return lane_dir(args[0]), args[1:]
    try:
        return lane_dir(Path.cwd().resolve().relative_to(DEV.resolve()).parts[0]), args
    except (ValueError, IndexError):
        fail('name a lane or change into its directory')


def add_lane(name, ref='main'):
    if not re.fullmatch(r'[a-z][a-z0-9-]*', name):
        fail('lane names use lowercase letters, digits and hyphens')
    sh('git', '-C', MAIN, 'worktree', 'add', '-q', '-b', name, DEV / name, ref)
    cargo = MAIN / 'out/cargo'
    if cargo.is_dir():
        (DEV / name / 'out').mkdir()
        sh('cp', '-cR', cargo, DEV / name / 'out/cargo')
    print(DEV / name)


def flags(lane):
    """Read the compiler flags from the release build script, so the two cannot drift apart."""
    script = (TOOLS / 'build-bundle-on-mac.sh').read_text()
    arrays = '\n'.join(re.search(rf'^{name}=\(.*?^\)$', script, re.M | re.S)[0] for name in ('COMMON_FLAGS', 'AIR_FLAGS', 'PM4_FLAGS'))
    env = dict(os.environ, SRC=str(lane / 'native'), OBJ=str(lane / 'out/gen'), MESA_SRC=str(METAL / 'mesa'),
               MESA_BLD=str(METAL / 'build-mesa-arm64e'), SDK=text_of('xcrun', '--sdk', 'macosx', '--show-sdk-path').strip())
    out = text_of('/bin/bash', '-euc', arrays + '''
for n in COMMON_FLAGS AIR_FLAGS PM4_FLAGS; do a="$n[@]"; printf '%s\\n' "$n"; printf '%s\\n' "${!a}"; printf '\\n'; done''', env=env)
    return env, {block.split('\n')[0]: block.split('\n')[1:] for block in out.strip().split('\n\n')}


LINK = r'''#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
rm -rf cand.tmp cand.map
xcrun clang++ @COMMON@ -bundle @OBJECTS@ libnative_pac.a @IR3@ \
  $(printf '@MESA_BLD@/src/%s ' freedreno/isa/libir3encode.a freedreno/isa/libir3decode.a compiler/isaspec/libisaspec.a \
    freedreno/common/libfreedreno_common.a compiler/nir/libnir.a compiler/libcompiler.a util/libmesa_util.a \
    c11/impl/libmesa_util_c11.a util/libmesa_util_simd.a util/blake3/libblake3.a) \
  -Wl,-map,cand.map -Wl,-dead_strip -lz -lobjc -framework CoreGraphics -framework CoreVideo \
  -framework Foundation -framework Metal -framework IOSurface -framework IOKit \
  -F@SDK@/System/Library/PrivateFrameworks -framework IOGPU -o cand.tmp
python3 @TOOLS@/rust-pac-rewrite.py cand.tmp cand.map libnative_pac.a >pac.log || { cat pac.log; exit 1; }
strip -x cand.tmp
bundle=NativeAdrenoMetalV2.bundle
rm -rf $bundle
mkdir -p $bundle/Contents/MacOS $bundle/Contents/Resources
sed -n "/<<'PLIST'/,/^PLIST/p" @TOOLS@/build-bundle-on-mac.sh | sed '1d;$d' >$bundle/Contents/Info.plist
mv cand.tmp $bundle/Contents/MacOS/NativeAdrenoMetalV2
codesign --force --sign - --pagesize 4096 --identifier org.x1e.NativeAdrenoMetalV2 $bundle 2>/dev/null
codesign --verify --strict $bundle
cp -c $bundle/Contents/MacOS/NativeAdrenoMetalV2 cand.new
mv -f cand.new cand
'''

GEN = r'''#!/bin/bash
# Generate the translation units, touching only files whose content changed.
set -euo pipefail
cd "$(dirname "$0")"
rm -rf new
mkdir -p new/photos new/air gen
python3 @TOOLS@/prepare-air-sources.py ../native/cpp/air-to-nir/src new/air
python3 @TOOLS@/prepare-pm4-sources.py ../native/cpp/pm4-a740/src new/pm4
cp @TOOLS@/X1EAirDigest.hpp new/air/
cp @TOOLS@/{X1EMetalPackCache,X1ENpuOffload,X1EFreeWakeup}.hpp new/
cp @TOOLS@/photos/{Gallery,Target,Policy,Packing,Ticket,Receipt,Trace}.hpp new/photos/
cp ../frontend/NativeAdrenoMetalV2.mm new/
(cd new && GIT_CEILING_DIRECTORIES="$(dirname "$PWD")" git apply @TOOLS@/photos/frontend.patch)
rsync -rc --delete new/ gen/
rm -rf new
'''


def esc(value):
    return str(value).replace('$', '$$').replace(' ', '$ ').replace(':', '$:')


def write_changed(path, text, mode=0o644):
    if not path.exists() or path.read_text() != text:
        path.write_text(text)
    path.chmod(mode)


def configure(lane):
    out = lane / 'out'
    out.mkdir(exist_ok=True)
    env, arrays = flags(lane)
    # An Mesa library built with every patch of ../patches. The first build directory predates the spill
    # and gradient fixes.
    ir3 = Path(os.environ.get('X1E_IR3', WORK / 'ir3-index/libfreedreno_ir3.a'))
    if not ir3.exists():
        ir3 = METAL / 'build-mesa-arm64e/src/freedreno/ir3/libfreedreno_ir3.a'
    native = lane / 'native'
    air = [p.stem for p in sorted((native / 'cpp/air-to-nir/src').glob('*.cpp'))
           if p.name.startswith('x1e_') or p.name in 'air_cache.cpp air_metadata.cpp air_to_nir.cpp air_to_nir_cabi.cpp bitcode_reader.cpp ir3_pipeline.cpp mtlb_parser.cpp'.split()]
    generated = {'air_cache', 'air_to_nir', 'air_to_nir_cabi', 'mtlb_parser'}
    pm4 = 'descriptors_a740 emitter gmem_a740 ib_writer sysmem_3d ubwc_a740'.split()
    quote = lambda items: ' '.join(shlex.quote(i) for i in items)
    common = quote(arrays['COMMON_FLAGS'])
    front = ' '.join([common, '-std=c++20 -DX1E_PHOTOS_XR_TRACE=0 -fobjc-arc -Wno-deprecated-declarations',
                      quote([f'-I{out}/gen', f'-I{out}/gen/air', '-isystem', f'{METAL}/mesa/src', f'-I{native}/objc/NativeAdrenoMetalV2',
                             f'-I{native}/schema/include', f'-I{native}/cpp/pm4-a740/include', f'-I{native}/cpp/air-to-nir/include'])])
    # Same order as the release script, so both link the same code.
    objects = ['front.o', 'pac.o'] + [f'air_{n}.o' for n in sorted(air + ['tessellator'])] + [f'pm4_{n}.o' for n in pm4]
    subst = {'@TOOLS@': str(TOOLS), '@COMMON@': common, '@OBJECTS@': ' '.join(objects), '@IR3@': str(ir3),
             '@MESA_BLD@': env['MESA_BLD'], '@SDK@': env['SDK']}
    for name, template in (('link.sh', LINK), ('gen.sh', GEN)):
        for key, value in subst.items():
            template = template.replace(key, value)
        write_changed(out / name, template, 0o755)
    helpers = [TOOLS / n for n in ('prepare-air-sources.py', 'prepare-pm4-sources.py', 'X1EAirDigest.hpp', 'X1EMetalPackCache.hpp',
                                   'X1ENpuOffload.hpp', 'X1EFreeWakeup.hpp', 'photos/frontend.patch')] + sorted((TOOLS / 'photos').glob('*.hpp'))
    inputs = [lane / 'frontend' / FRONT] + [native / f'cpp/air-to-nir/src/{n}.cpp' for n in sorted(generated)] + \
             [native / 'cpp/air-to-nir/include/air_to_nir/air_cache_cabi.h', native / 'cpp/pm4-a740/src/emitter.cpp'] + helpers
    products = ['gen/' + FRONT, 'gen/pm4/emitter.cpp'] + [f'gen/air/{n}.cpp' for n in sorted(generated)]
    rust = sorted(p for d in ('rust', 'schema') for p in (native / d).rglob('*') if p.suffix in ('.rs', '.toml') and 'target' not in p.parts)
    e = lambda items: ' '.join(esc(i) for i in items)
    ninja = f'''ninja_required_version = 1.10
rule cc
  command = xcrun clang++ $flags -MMD -MF $out.d -c $in -o $out
  depfile = $out.d
  deps = gcc
  description = compile $out
rule run
  command = $cmd
  restat = 1
  description = $what
build {e(products)}: run {e(inputs)} gen.sh
  cmd = ./gen.sh
  what = generate sources
build libnative_pac.a: run {e(rust)}
  what = Rust library
  cmd = ( . {esc(METAL)}/env.sh; export CARGO_TARGET_DIR={esc(out)}/cargo CARGO_BUILD_JOBS=4; cd {esc(native)}/rust && RUSTFLAGS="-C opt-level=3" cargo +nightly build -q --offline -p native-metal-v2-ffi --release --target arm64e-apple-darwin -Z build-std=std,panic_unwind ) && /opt/homebrew/opt/llvm@22/bin/llvm-objcopy {' '.join(f"--redefine-sym={a}={b}" for a, b in RENAMES)} cargo/arm64e-apple-darwin/release/libnative_metal_v2_ffi.a libnative_pac.a
'''
    generated_order = ' || ' + e(products)
    air_flags, pm4_flags = quote(arrays['AIR_FLAGS']), quote(arrays['PM4_FLAGS'])
    rows = [(f'air_{n}.o', f'gen/air/{n}.cpp' if n in generated else native / f'cpp/air-to-nir/src/{n}.cpp', air_flags) for n in air]
    rows += [('air_tessellator.o', METAL / 'mesa/src/gallium/auxiliary/tessellator/tessellator.cpp', air_flags)]
    rows += [(f'pm4_{n}.o', 'gen/pm4/emitter.cpp' if n == 'emitter' else native / f'cpp/pm4-a740/src/{n}.cpp', pm4_flags) for n in pm4]
    rows += [('front.o', 'gen/' + FRONT, front + ' -x objective-c++'),
             ('pac.o', native / 'objc/NativeAdrenoMetalV2/RustPacBoundary.c', common + ' -std=c11 -x c')]
    for target, source, options in rows:
        order = '' if str(source).startswith('gen/') else generated_order
        ninja += f'build {target}: cc {esc(source)}{order}\n  flags = {options.replace("$", "$$")}\n'
    ninja += f'build cand: run {" ".join(objects)} libnative_pac.a {esc(ir3)} link.sh\n  cmd = ./link.sh\n  what = link cand\ndefault cand\n'
    write_changed(out / 'build.ninja', ninja)
    return front


RENAMES = [('_' + n, '_nmb_pac_' + n.lstrip('_')) for n in
           ('pthread_create', '_tlv_atexit', 'atexit', '__cxa_atexit', '_dyld_register_func_for_add_image', '_Unwind_Backtrace', 'dlsym')]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(lane):
    configure(lane)
    if sh('nice', '-n', '15', 'ninja', '-j', '5', '-C', lane / 'out', '--quiet', check=False).returncode:
        fail('build failed')
    print('candidate', digest(lane / 'out/cand')[:16], lane / 'out/cand')


def syntax(lane):
    front = configure(lane)
    sh('ninja', '-C', lane / 'out', '--quiet', 'gen/' + FRONT)
    done = sh('/bin/bash', '-c', f'xcrun clang++ -fsyntax-only {front} -x objective-c++ gen/{FRONT}', cwd=lane / 'out', check=False)
    sys.exit(done.returncode)


def compile_probe(source, target):
    flags = ['-framework', 'Foundation', '-framework', 'Metal', '-framework', 'IOSurface']
    text = source.read_text()
    for header in ('CoreVideo', 'MetalPerformanceShaders', 'MetalPerformanceShadersGraph', 'AppKit', 'SceneKit', 'QuartzCore', 'CoreGraphics', 'MetalKit', 'ImageIO',
                   'VideoToolbox', 'CoreMedia', 'AVFoundation'):
        if f'<{header}/' in text:
            flags += ['-framework', header]
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_mtime > source.stat().st_mtime:
        return
    language = [] if source.suffix == '.mm' else ['-x', 'objective-c++']
    sh('xcrun', 'clang++', '-arch', 'arm64', '-std=c++20', '-O2', '-fobjc-arc', '-Wno-deprecated-declarations', *flags,
       '-I', source.parent, *language, source, '-o', target)


def probe_source(lane, name):
    for path in (Path(name), lane / 'probes' / name, lane / 'probes' / (name + '.mm'), lane / 'probes' / (name + '.m')):
        if path.is_file():
            return path.resolve()
    fail(f'no probe {name}')


def loader():
    target = WORK / 'dev/loader.dylib'
    source = TOOLS / 'dev/loader.mm'
    if not target.exists() or target.stat().st_mtime < source.stat().st_mtime:
        sh('xcrun', 'clang++', '-arch', 'arm64', '-std=c++20', '-O2', '-fobjc-arc', '-dynamiclib', '-framework', 'Foundation',
           '-framework', 'Metal', source, '-o', target)
    return target


# Tests share the GPU or have it to themselves. Whoever waits for it alone holds
# the turnstile, so that new shared tests queue up behind.
LOCK = r"""gpu_lock() {
    exec 8>>"$1.turn" 9>>"$1"
    /usr/bin/perl -e 'alarm 1800; open T, ">&=8"; open L, ">&=9"; flock T, 2; flock L, $ARGV[0] or exit 1' "$2" || exit 75
    exec 8>&-
}
"""


def wait_for_machine():
    """The lead creates dev/pause while the test machine restarts."""
    pause = DEV / 'pause'
    if pause.exists():
        print('waiting for the test machine:', pause.read_text().strip(), flush=True)
    for _ in range(900):
        if not pause.exists():
            return
        time.sleep(1)
    fail('the test machine is still in maintenance')


def remote(command, **kw):
    kw.setdefault('check', False)
    return subprocess.run(SSH + [command], **kw)


def upload(directory, files):
    """Send files whose digest differs. files maps the remote name to the local path."""
    listing = remote(f'mkdir -p ~/{REMOTE}/{directory} && cd ~/{REMOTE}/{directory} && find . -type f -maxdepth 1 -exec shasum -a256 {{}} +',
                     stdout=subprocess.PIPE, text=True)
    if listing.returncode:
        fail('cannot reach the test machine')
    present = {name[2:]: value for value, name in (line.split('  ', 1) for line in listing.stdout.splitlines() if '  ' in line)}
    stale = {n: p for n, p in files.items() if present.get(n) != digest(p)}
    if not stale:
        return
    # A private name per upload. rename keeps programs that already run unharmed.
    for name, path in stale.items():
        quoted = shlex.quote(name)
        packed = subprocess.Popen(['gzip', '-1', '-c', str(path)], stdout=subprocess.PIPE)
        mode = '700' if os.access(path, os.X_OK) else '600'
        script = f'set -e; cd ~/{REMOTE}/{directory}; t=$(mktemp ./up.XXXXXXXX); gzip -dc > $t; chmod {mode} $t; mv -f $t {quoted}'
        if remote(script, stdin=packed.stdout).returncode or packed.wait():
            fail(f'cannot upload {name}')


def run_remote(lane, args, candidate=True):
    environment, files, limit, mode = {}, {}, 120, 2
    wait_for_machine()
    if candidate:
        environment.update({'NATIVE_METAL_DISABLE_DISK_CACHE': '1', 'NATIVE_ADRENO_METAL_FORCE_PUBLISH': '1'})
    while args and args[0].startswith('--'):
        option = args.pop(0)
        if option == '--keep-cache':
            environment.pop('NATIVE_METAL_DISABLE_DISK_CACHE', None)
        elif option == '--env':
            key, value = args.pop(0).split('=', 1)
            environment[key] = value
        elif option == '--shared':
            mode = 1
        elif option == '--timeout':
            limit = int(args.pop(0))
        elif option == '--file':
            path = Path(args.pop(0))
            files[path.name] = path
        else:
            fail(f'unknown option {option}')
    if not args:
        fail('name a probe')
    source = probe_source(lane, args.pop(0))
    binary = lane / 'out/probes' / source.stem
    compile_probe(source, binary)
    files[source.stem] = binary
    if candidate:
        if not (lane / 'out/cand').exists():
            fail('build the lane first')
        files.update({'cand': lane / 'out/cand', 'loader.dylib': loader()})
        environment.update({'NM_CANDIDATE': './cand', 'DYLD_INSERT_LIBRARIES': './loader.dylib'})
    upload(lane.name, files)
    settings = ' '.join(shlex.quote(f'{k}={v}') for k, v in environment.items())
    # env is a system program and drops DYLD variables, so set them in perl right before exec.
    program = 'alarm shift; while (@ARGV && $ARGV[0] =~ /^(\\w+)=(.*)$/s) { $ENV{$1} = $2; shift } exec @ARGV or die "exec: $!"'
    # Count GPU resets while the lock is held, so that they belong to this run.
    guarded = (LOCK + r"""gpu_lock ../gpu.lock "$1"; shift
count() { ioreg -rk X1EGpuResets -d1 -w0 | sed -nE 's/.*"X1EGpuResets" = ([0-9]+).*/\1/p' | head -1; }
before=$(count); "$@" 2>&1 9>&-; code=$?; after=$(count)
[ "$before" = "$after" ] || echo "GPU RESET: $before -> $after"
exit $code""")
    run = f'/usr/bin/perl -e {shlex.quote(program)} {limit} {settings} ./{shlex.quote(source.stem)} ' + ' '.join(map(shlex.quote, args))
    command = f'cd ~/{REMOTE}/{lane.name} && /bin/bash -c {shlex.quote(guarded)} guarded {mode} {run}'
    done = remote(command, stdout=subprocess.PIPE)
    log = lane / 'out' / f'{source.stem}.log'
    log.write_bytes(done.stdout)
    lines = [l for l in done.stdout.decode(errors='replace').splitlines() if not re.match(r'\[NM-V2 |objc\[', l)]
    if len(lines) > 80:
        lines = lines[:20] + [f'... {len(lines) - 80} lines in {log}'] + lines[-60:]
    print('\n'.join(line[:400] for line in lines))
    status = done.returncode
    note = {142: ' (timeout)', 97: ' (candidate not loaded)', 75: ' (another test holds the GPU)'}.get(status, '')
    print(f'exit {status}{note}')
    if any(line.startswith('GPU RESET: ') for line in lines):
        print('The GPU was reset during this run. Stop testing on the X1E and report it.')
        status = status or 98
    sys.exit(status)


def run_mac(lane, args):
    environment = dict(os.environ)
    while args and args[0] == '--env':
        key, value = args[1].split('=', 1)
        environment[key] = value
        del args[:2]
    source = probe_source(lane, args.pop(0))
    binary = lane / 'out/probes' / source.stem
    compile_probe(source, binary)
    # With a time limit, and never again after a hang until this Mac has been restarted.
    done = subprocess.run(['/bin/bash', str(TOOLS / 'dev/mac-gpu.sh'), str(binary)] + args, cwd=lane / 'out', env=environment)
    print('exit', done.returncode)
    sys.exit(done.returncode)


def suite(lane, args):
    if not (lane / 'out/cand').exists():
        fail('build the lane first')
    wait_for_machine()
    environment = dict(os.environ, NM_PROBES=str(lane / 'probes'), X1E_GPU_LOCK=REMOTE + '/gpu.lock')
    done = subprocess.run(['/bin/bash', str(TOOLS / 'verify-geometry.sh'), '--candidate', str(lane / 'out/cand'), str(loader())] + args + SSH,
                          env=environment)
    if done.returncode == 0 and args == ['--all']:
        PASSED.mkdir(exist_ok=True)
        (PASSED / digest(lane / 'out/cand')).touch()
    sys.exit(done.returncode)


ROOT_SSH = shlex.split(os.environ.get('X1E_ROOT_SSH', str(ROOT.parent / 'rounds/r01/admin')))
INSTALL = r'''#!/bin/bash
# Installed by nm.py. Usage: install-metal PATH SHA256 | install-metal rollback
set -euo pipefail
cd /Library/GPUBundles
bundle=NativeAdrenoMetalV2.bundle
binary=$bundle/Contents/MacOS/NativeAdrenoMetalV2
history=/var/root/metal-history
mkdir -p $history
sum(){ shasum -a256 <"$1" | cut -d" " -f1; }
put(){
    [ "$(sum "$1")" = "$2" ]
    tmp=$(mktemp ./install.XXXXXXXX)
    install -m755 -o root -g wheel "$1" $tmp
    [ "$(sum $tmp)" = "$2" ]
    mv -f $tmp $binary
    codesign --verify --strict $bundle
}
current=$(sum $binary)
if [ "$1" = rollback ]; then
    previous=$(cat $history/previous)
    put $history/$previous $previous
    echo "restored $previous"
    exit
fi
[ "$current" != "$2" ] || { echo "already installed"; exit; }
[ -e $history/$current ] || cp -p $binary $history/$current
[ "$(sum $history/$current)" = "$current" ]
trap 'put $history/$current $current; echo "failed, kept $current"' ERR
put "$1" "$2"
echo $current >$history/previous
echo "$(date '+%F %T') $current -> $2" >>$history/log
echo "installed $2, previous $current"
'''


def root(command, **kw):
    return subprocess.run(ROOT_SSH + [command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **kw)


def rollback():
    done = root('/var/root/install-metal rollback')
    print(done.stdout.strip())
    if done.returncode:
        fail('rollback failed')


def install(lane, untested=False):
    cand = lane / 'out/cand'
    if not cand.exists():
        fail('build the lane first')
    value = digest(cand)
    if not untested and not (PASSED / value).exists():
        fail('this driver has not passed "suite --all". Use --untested to install it anyway')
    script = WORK / 'dev/install-metal'
    write_changed(script, INSTALL, 0o755)
    upload('install', {'cand': cand, 'install-metal': script})
    home = remote('echo $HOME', stdout=subprocess.PIPE, text=True).stdout.strip()
    source = f'{home}/{REMOTE}/install'
    done = root(f'install -m700 -o root -g wheel {source}/install-metal /var/root/install-metal && /var/root/install-metal {source}/cand {value}')
    print(done.stdout.strip())
    if done.returncode:
        fail('not installed')
    # The programs now load the installed bundle.
    bad = [p for p in ('geometry', 'srgb', 'video420', 'copybuf') if smoke(p)]
    if bad:
        rollback()
        fail('smoke test failed: ' + ' '.join(bad))
    print('smoke test passed')


def smoke(name):
    arguments = {'geometry': ['write', '/dev/null'], 'video420': ['write', '/dev/null'], 'srgb': ['--x1e']}.get(name, [])
    return subprocess.run([sys.executable, __file__, 'installed', 'main', name] + arguments, stdout=subprocess.DEVNULL).returncode


def register(script, pattern, name):
    path = TOOLS / script
    text = path.read_text()
    found = re.search(pattern, text, re.M)
    if name not in found[2].split():
        path.write_text(text[:found.end(2)] + ' ' + name + text[found.end(2):])
        print('registered', name, 'in', script)


def publish(name, commits='HEAD'):
    if not re.fullmatch(r'[a-z0-9][a-z0-9-]*', name):
        fail('bad patch name')
    base, head = commits.split('..') if '..' in commits else (commits + '^', commits)
    git = ['git', '-C', MAIN]
    for part, target in (('native', f'NativeMetal-x1e-{name}.patch'), ('frontend', f'frontend-{name}.patch')):
        patch = text_of(*git, 'diff', '--no-color', '--no-ext-diff', '--no-renames', f'--relative={part}', base, head, '--', part)
        if not patch:
            continue
        (TOOLS / 'patches' / target).write_text(re.sub(r'^index .*\n', '', patch, flags=re.M))
        print('wrote', target)
        if part == 'native':
            register('prepare-sources-on-mac.sh', r'^(geometry=\()(.*)\)$', name)
        else:
            register('build-bundle-on-mac.sh', r'^(for layer in )(.*); do$', 'frontend-' + name)
    for path in text_of(*git, 'diff', '--name-only', '--diff-filter=AM', base, head, '--', 'probes').split():
        (TOOLS / path).write_bytes(sh(*git, 'show', f'{head}:{path}', stdout=subprocess.PIPE).stdout)
        print('wrote', path)


def replay():
    """A fresh replay must give the tree that was tested."""
    global MAIN
    tested, MAIN = MAIN, DEV / 'replay'
    try:
        init()
        trees = [text_of('git', '-C', d, 'rev-parse', *(f'HEAD:{p}' for p in ('native', 'frontend', 'probes'))) for d in (tested, MAIN)]
        if trees[0] != trees[1]:
            sh('diff', '-rq', '-x', 'out', '-x', '.git', tested, MAIN, check=False)
            fail('the patches do not reproduce dev/main')
        print('patches reproduce dev/main')
    finally:
        shutil.rmtree(DEV / 'replay', ignore_errors=True)


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ('-h', '--help'):
        sys.exit(__doc__)
    command, args = sys.argv[1], sys.argv[2:]
    if command == 'init':
        init()
    elif command == 'lane' and len(args) in (1, 2):
        add_lane(*args)
    elif command == 'publish' and len(args) in (1, 2):
        publish(*args)
    elif command == 'install':
        untested = '--untested' in args
        args = [a for a in args if a != '--untested']
        install(lane_dir(args[0]) if args else MAIN, untested)
    elif command == 'rollback' and not args:
        rollback()
    elif command == 'replay' and not args:
        replay()
    elif command in ('build', 'check', 'run', 'installed', 'mac', 'suite'):
        lane, args = split_lane(args)
        if command == 'build':
            build(lane)
        elif command == 'check':
            syntax(lane)
        elif command == 'mac':
            run_mac(lane, args)
        elif command == 'suite':
            suite(lane, args)
        else:
            run_remote(lane, args, command == 'run')
    else:
        sys.exit(__doc__)


main()
