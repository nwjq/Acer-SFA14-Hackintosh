#!/usr/bin/env python3
"""Profile the stock Geekbench CLI on the SFA14-11 with the free edition’s automatic upload."""
import argparse
import ctypes as c
import os
from pathlib import Path
import re
import selectors
import signal
import struct
import subprocess
import sys
import time

GOV = 'cpufreq_gov'
SPAN = 'core_span'
LOCK = 'gpu_opp_lock'
KHZ = 'cpufreq_khz'
CPU_MAX = 'cpufreq_max_khz'
GPU_MAX = 'gpu_max_opp'
CPU = [710400, 806400, 998400, 1190400, 1440000, 1670400, 1920000, 2188800,
       2515200, 2707200, 2976000, 3206400, 3417600]
GPU = [0, 300, 390, 550, 687, 744, 800, 925, 1000, 1100, 1175, 1250]
lib = c.CDLL(None, use_errno=True)
abort = False


def handle(sig, frame):
    global abort
    abort = True


def key(name, value=None, size=4):
    buf = c.create_string_buffer(size)
    n = c.c_size_t(size)
    k = ('debug.x1e_' + name).encode()
    new = c.c_int(value or 0)
    if value is not None and lib.sysctlbyname(k, None, None, c.byref(new), 4):
        raise OSError(c.get_errno(), name)
    if lib.sysctlbyname(k, buf, c.byref(n), None, 0):
        raise OSError(c.get_errno(), name)
    if size == 4:
        got, = struct.unpack('i', buf.raw)
        if value is not None and got != value:
            raise RuntimeError(f'{name} wanted {value}, got {got}')
        return got
    return buf.raw[:n.value]


def sample():
    raw = key('power_ring', size=5124)
    h, = struct.unpack_from('<I', raw)
    q = struct.unpack_from('<20H', raw, 4 + 40 * ((h-1) % 128))
    if not 0 < q[12] < 65535:
        raise RuntimeError('invalid power')
    clocks = [key(f'cpufreq_c{d}_khz') for d in range(3)]
    stats = key('gpu_slumber_stats', size=1024)
    gfx = int(re.search(rb'cur_mhz=(\d+)', stats)[1])
    busy = int(re.search(rb'busy_ns=(\d+)', stats)[1])
    return [h, q[12], sum(q[4:7]), *clocks, gfx, busy, key('tsens_max_mc')]


def run(args):
    original = {k: key(k) for k in (GOV, SPAN, LOCK)}
    if original[GOV] != 3 or original[LOCK] or key('gpu_oc_max_opp'):
        raise RuntimeError('expected auto DVFS and no overclock')
    if not os.environ.get('SUDO_USER') or os.environ['SUDO_USER'] == 'root':
        raise RuntimeError('use sudo from a regular login')
    command = ['/usr/bin/sudo', '-H', '-u', os.environ['SUDO_USER'], '--',
               str(args.cli.resolve())]
    gpu = args.gpu is not None or args.gpu_max is not None
    ceiling = args.cpu_max is not None or args.gpu_max is not None
    control = GPU_MAX if gpu else CPU_MAX
    if ceiling:
        for k in (CPU_MAX, GPU_MAX):
            original[k] = key(k)
            if original[k]:
                raise RuntimeError(f'ceiling already set: {k}')
    command += ['--gpu', 'Metal'] if gpu else ['--cpu']
    limit = min(90000, (key('thermal_limit_c') - 3) * 1000)
    start = time.monotonic()
    print('time,phase,task,target_khz,head,system_cw,cpu_cw,c0_khz,c1_khz,c2_khz,'
          'gpu_mhz,busy_ns,peak_mc,ceiling_khz')
    proc = None
    phase, task, target = 'setup', '', 0
    manual = args.cpu is not None
    cap_khz = args.gpu_max * 1000 if gpu and ceiling else args.cpu_max or 0
    try:
        if ceiling:
            policy = GPU.index(args.gpu_max) if gpu else cap_khz
            key(control, policy)
        if manual:
            key(SPAN, 0)
            time.sleep(.3)
            key(GOV, 0)
            target = args.cpu[0]
            key(KHZ, target)
        if gpu and args.gpu:
            key(LOCK, GPU.index(args.gpu))
            target = args.gpu * 1000
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                start_new_session=True, cwd='/tmp')
        buf = b''
        sel = selectors.DefaultSelector()
        sel.register(proc.stdout, selectors.EVENT_READ)
        next_read = start
        while True:
            t = time.monotonic()
            if abort or t - start > 720:
                raise RuntimeError('interrupted or timeout')
            if t >= next_read:
                values = sample()
                if values[-1] <= 0 or (manual and values[-1] >= limit):
                    raise RuntimeError(f'temperature {values[-1]}')
                if manual and values[3:6] != [target]*3:
                    raise RuntimeError('unexpected cluster setting')
                if ceiling:
                    if key(GOV) != 3 or key(LOCK) or key(SPAN) != original[SPAN] or key(control) != policy:
                        raise RuntimeError('automatic policy changed')
                    actual = values[6] * 1000 if gpu else max(values[3:6])
                    if cap_khz and actual > cap_khz and phase not in ('setup', 'finish'):
                        raise RuntimeError(f'{actual} kHz exceeds ceiling {cap_khz}')
                print(f'{t-start:.3f}', phase, task, target, *values, cap_khz, sep=',', flush=True)
                next_read = t + .1
            if not sel.select(max(0, next_read-time.monotonic())):
                continue
            chunk = os.read(proc.stdout.fileno(), 8192)
            if not chunk:
                break
            buf += chunk
            while b'\n' in buf:
                line, buf = buf.split(b'\n', 1)
                s = line.decode(errors='replace').strip()
                if s in ('Single-Core', 'Multi-Core', 'GPU'):
                    phase, task = s, ''
                    if manual and s == 'Multi-Core':
                        target = args.cpu[1]
                        key(KHZ, target)
                elif s.startswith('Running '):
                    task = s[8:].replace(',', ' ')
                elif s.startswith(('Uploading results', 'Benchmark Summary', 'Upload failed')):
                    phase, task = 'finish', ''
                elif not re.match(r'^(Single-Core|Multi-Core|GPU) Score\s+\d+$', s):
                    continue
                print(f'{time.monotonic()-start:.3f}', s, file=sys.stderr, flush=True)
        code = proc.wait(timeout=10)
        print('exit', code, file=sys.stderr)
        if code:
            raise RuntimeError(f'Geekbench exit {code}')
    finally:
        for k in (SPAN, GOV, LOCK, control):
            if (manual and k in (SPAN, GOV)) or (k == LOCK and args.gpu) or (ceiling and k == control):
                try:
                    key(k, original[k])
                except Exception as e:
                    print('RESTORE ERROR', e, file=sys.stderr)
        if proc and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
        if any(key(k) != v for k, v in original.items()):
            raise RuntimeError('check governor restoration')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cli', type=Path)
    # Older launch scripts passed this flag. Geekbench handles uploads itself.
    p.add_argument('--allow-upload', action='store_true', help=argparse.SUPPRESS)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--cpu-max', type=int, choices=[0] + CPU, metavar='KHZ',
                      help='keep cluster DVFS and cap all clusters (0 for the baseline)')
    mode.add_argument('--gpu-max', type=int, choices=GPU, metavar='MHZ',
                      help='keep GPU DCVS and cap the GPU (0 for the baseline)')
    mode.add_argument('--cpu', type=int, choices=CPU, nargs=2, metavar=('SINGLE_KHZ','MULTI_KHZ'))
    mode.add_argument('--gpu', type=int, choices=GPU, metavar='MHZ')
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, handle)
    run(p.parse_args())
