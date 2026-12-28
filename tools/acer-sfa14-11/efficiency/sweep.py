#!/usr/bin/env python3
"""Interleave frequency points and repeat in reverse order on the Acer."""
import argparse
import random
import subprocess
import sys
from pathlib import Path

POINT = Path(__file__).resolve().with_name('point')
CPU = [(w, i) for w in (1, 12) for i in range(13)]
GPU = [(-1, i) for i in range(1, 12)]
IDLE = (0, 0)


def parse_point(spec):
    w, i = map(int, spec.split('/'))
    if (w, i) not in GPU and not (1 <= w <= 12 and 0 <= i <= 12):
        raise argparse.ArgumentTypeError(f'invalid point {spec}')
    return w, i


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=int, default=3)
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--seed', type=int, default=28)
    parser.add_argument('points', type=parse_point, nargs='*',
                        help='workers/level, e.g. -- 1/8 12/7 -1/6')
    args = parser.parse_args()
    if not 1 <= args.seconds <= 120 or args.rounds < 1:
        parser.error('expected 1..120 seconds and at least one round')
    points = args.points or CPU + GPU
    rng = random.Random(args.seed)
    print('round,head,workers,level,khz,second,min_khz,max_khz,seconds,'
          'gflop,cpu_w,gpu_w,system_w,peak_c,cores', flush=True)
    for r in range(args.rounds):
        if r % 2 == 0:
            rng.shuffle(points)
        else:
            points.reverse()
        for w, i in [IDLE] + points + [IDLE]:
            proc = subprocess.run([str(POINT), str(w), str(i), str(args.seconds)],
                                  stdout=subprocess.PIPE, text=True)
            if proc.returncode == 2:
                print(f'Thermal cutoff in round {r+1} at {w}/{i}', file=sys.stderr)
                continue
            proc.check_returncode()
            for line in proc.stdout.splitlines():
                print(f'{r+1},{line}', flush=True)


if __name__ == '__main__':
    main()
