#!/usr/bin/env python3
"""Old driver against new driver on the Acer, alternating old new old new (PAIRS=n for more, SIDES=new for one driver only, PROBE_ENV="K=V ..." for the program). Nothing is installed.

  compare.py [--new PATH] [--old PATH] suite [GROUP...]    perfsuite.mm, all groups or the named ones
  compare.py [--new PATH] [--old PATH] probe NAME [ARG...] a program of tools/.../probes, outputs printed
Before installing a batch:  compare.py --new ../dev/main/out/cand suite
--old defaults to ./before-1231 (the driver of 12-30), --new to ../dev/main/out/cand. For a routine
check pass the installed driver as --old. A run stops if the GPU was reset. Each run is limited to 10 s
and holds the GPU lock of nm.py alone. Raw results are appended to results.jsonl.

The GPU clock is held at its highest step, OPP=n for another one and OPP=0 for none. Without that the same driver gives
two results that differ by 25%, by the step the clock happens to be at.
"""
import atexit, json, os, re, shlex, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PORT = HERE.parents[2]
NM = PORT / 'tools/stage4-native-metal/dev/nm.py'
source = NM.read_text().replace('\nmain()\n', '\n')
nm = {'__file__': str(NM), '__name__': 'nm'}
exec(compile(source, str(NM), 'exec'), nm)

GROUPS = 'draws msaa blend passes views fbfetch blur copy compute simd window video1080 video4k churn submit pipeline'.split()
DIR = 'perfcmp'
busy = 0.0


def run(which, name, args, limit=10):
    global busy
    env = {'NATIVE_METAL_DISABLE_DISK_CACHE': '1', 'NATIVE_ADRENO_METAL_FORCE_PUBLISH': '1', 'NM_GPU_TIMESTAMPS': '1',
           'NM_CANDIDATE': './' + which, 'DYLD_INSERT_LIBRARIES': './loader.dylib'}
    program = 'alarm shift; while (@ARGV && $ARGV[0] =~ /^(\\w+)=(.*)$/s) { $ENV{$1} = $2; shift } exec @ARGV or die "exec: $!"'
    guarded = nm['LOCK'] + r"""gpu_lock ../gpu.lock 2
count() { ioreg -rk X1EGpuResets -d1 -w0 | sed -nE 's/.*"X1EGpuResets" = ([0-9]+).*/\1/p' | head -1; }
before=$(count); s=$(perl -MTime::HiRes=time -e 'print time'); "$@" 2>&1 9>&-; code=$?; e=$(perl -MTime::HiRes=time -e 'print time'); after=$(count)
echo "RUN $before $after $code $s $e"
"""
    env.update(kv.split('=', 1) for kv in os.environ.get('PROBE_ENV', '').split())
    settings = ' '.join(shlex.quote(f'{k}={v}') for k, v in env.items())
    cmd = f'/usr/bin/perl -e {shlex.quote(program)} {limit} {settings} ./{name} ' + ' '.join(map(shlex.quote, args))
    done = nm['remote'](f'cd ~/{nm["REMOTE"]}/{DIR} && /bin/bash -c {shlex.quote(guarded)} guarded {cmd}',
                        stdout=subprocess.PIPE, timeout=1900)
    out = done.stdout.decode(errors='replace')
    tail = re.search(r'^RUN (\d+) (\d+) (\d+) (\S+) (\S+)$', out, re.M)
    if not tail:
        sys.exit(f'no answer from the Acer (status {done.returncode})\n{out[-2000:]}')
    before, after, code = map(int, tail.groups()[:3])
    seconds = float(tail[5]) - float(tail[4])
    busy += seconds
    if before != after:
        sys.exit(f'GPU RESET {before} -> {after} during {which} {name} {args}: result discarded, run again')
    lines = [l for l in out.splitlines() if not re.match(r'\[NM-V2 |objc\[|RUN ', l)]
    return code, seconds, before, lines


def main():
    argv = sys.argv[1:]
    paths = {'old': HERE / 'before-1231', 'new': PORT / 'build/stage4-native-metal/dev/main/out/cand'}
    while argv and argv[0] in ('--old', '--new'):
        paths[argv[0][2:]] = Path(argv[1]).resolve()
        argv = argv[2:]
    if not argv or argv[0] not in ('suite', 'probe'):
        sys.exit(__doc__)
    if argv[0] == 'suite':
        name, groups = 'perfsuite', argv[1:] or GROUPS
        probe = HERE / 'perfsuite.mm'
    else:
        name, groups = argv[1], [None]
        probe = PORT / 'tools/stage4-native-metal/probes' / (argv[1] + '.mm')
    binary = HERE / 'bin' / name
    nm['compile_probe'](probe, binary)
    nm['upload'](DIR, {name: binary, 'old': paths['old'], 'new': paths['new'], 'loader.dylib': nm['loader']()})
    print('old', nm['digest'](paths['old'])[:8], 'new', nm['digest'](paths['new'])[:8])
    log = (HERE / 'results.jsonl').open('a')
    opp = str(int(os.environ.get('OPP', '11')))
    if opp != '0':
        before = nm['root']('sysctl -n debug.x1e_gpu_opp_lock').stdout.strip()   # somebody else may hold it
        atexit.register(nm['root'], f'sysctl debug.x1e_gpu_opp_lock={before if before.isdigit() else 0}')
    for group in groups:
        args = [group] if group else argv[2:]
        data = {'old': {}, 'new': {}}
        for which in os.environ.get('SIDES', 'old new').split() * int(os.environ.get('PAIRS', '2')):
            if opp != '0':   # each time, because another comparison may have ended meanwhile
                nm['root'](f'sysctl debug.x1e_gpu_opp_lock={opp}')
            code, seconds, resets, lines = run(which, name, args)
            for _ in range(4):   # not valid if somebody has changed the clock meanwhile
                if opp == '0' or nm['root']('sysctl -n debug.x1e_gpu_opp_lock').stdout.strip() == opp:
                    break
                nm['root'](f'sysctl debug.x1e_gpu_opp_lock={opp}')
                code, seconds, resets, lines = run(which, name, args)
            else:
                sys.exit('the GPU clock does not stay where it was set')
            log.write(json.dumps({'t': time.time(), 'which': which, 'digest': nm['digest'](paths[which])[:8], 'name': name,
                                  'args': args, 'code': code, 's': seconds, 'resets': resets, 'lines': lines}) + '\n')
            log.flush()
            if group is None:
                print(f'--- {which} ({seconds:.1f}s, exit {code})')
                print('\n'.join(lines[-40:]))
                continue
            for line in lines:
                f = line.split()
                if f[:1] == ['R']:
                    data[which].setdefault(f[1], []).append([float(x) for x in f[2:5]])
                elif f[:1] == ['E'] or 'rror' in line:
                    print(which, line[:300])
            if code:
                print(f'{which} {group}: exit {code} after {seconds:.1f}s', lines[-3:])
        if group:
            report(group, data)
    print(f'GPU held for {busy:.0f} s in total')


def report(group, data):
    print(f'== {group}   (ms, old -> new, median of the runs; * differs by more than 10%)')
    for key in dict.fromkeys(list(data['old']) + list(data['new'])):
        cells = []
        for i, label in enumerate(('gpu', 'cpu', 'wall')):
            o = [r[i] for r in data['old'].get(key, []) if r[i] >= 0]
            n = [r[i] for r in data['new'].get(key, []) if r[i] >= 0]
            if not o and not n:
                continue
            if not o or not n:
                cells.append(f'{label} {"-" if not o else round(sum(o)/len(o), 3)} -> {"-" if not n else round(sum(n)/len(n), 3)}')
                continue
            a, b = sorted(o)[len(o) // 2] if len(o) % 2 else sum(sorted(o)[len(o) // 2 - 1:len(o) // 2 + 1]) / 2, sorted(n)[len(n) // 2] if len(n) % 2 else sum(sorted(n)[len(n) // 2 - 1:len(n) // 2 + 1]) / 2
            d = (b / a - 1) * 100 if a else 0
            spread = max((max(v) - min(v)) / min(v) * 100 if min(v) else 0 for v in (o, n))
            mark = '*' if abs(d) > 10 and abs(b - a) > 0.02 else ' '
            cells.append(f'{label} {a:8.3f}->{b:8.3f} {d:+6.0f}%{mark}(±{spread:.0f})')
        print(f'{key:32s}', ' | '.join(cells))


main()
