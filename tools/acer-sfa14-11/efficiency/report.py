#!/usr/bin/env python3
"""Validate entire windows, aggregate by measured time, export CSV and offline plots."""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

NAMES = {1: 'CPU 单线程', 12: 'CPU 12 线程', -1: 'GPU Metal', 0: '空闲'}


def windows(source):
    with source.open() as f:
        window = []
        for row in csv.DictReader(f):
            if window and int(row['second']) == 0:
                yield window
                window = []
            window.append({k: float(v) for k, v in row.items()})
        if window:
            yield window


def validate(rows, length):
    first = rows[0]
    workers = first['workers']
    if len(rows) != length:
        return 'incomplete window'
    for i, r in enumerate(rows):
        if any(r[key] != first[key] for key in ('workers', 'level', 'khz', 'round')):
            return 'mixed settings'
        if r['second'] != i or r['head'] != first['head'] + i:
            return 'nonconsecutive sample'
        if workers and not r['min_khz'] == r['max_khz'] == r['khz']:
            return 'frequency drift'
        if not (.75 < r['seconds'] < 1.25 and 0 < r['system_w'] < 150 and 0 < r['peak_c'] < 95):
            return 'bad telemetry'
        if workers and not r['gflop'] > 0:
            return 'no work'
    if workers > 0 and sum(r['cores'] for r in rows) < .95 * workers * length:
        return 'insufficient CPU time'


def summarize(rows):
    elapsed = sum(r['seconds'] for r in rows)
    rate = sum(r['gflop'] for r in rows) / elapsed
    # Firmware samples already integrate one second each. Readout jitter affects
    # throughput timing, not the equal weight of the power records.
    watts = sum(r['system_w'] for r in rows) / len(rows)
    return dict(gflops=rate, watts=watts, efficiency=rate / watts,
                peak_c=max(r['peak_c'] for r in rows), seconds=elapsed)


def aggregate(inputs):
    groups = defaultdict(list)
    for source, length in inputs:
        for rows in windows(source):
            error = validate(rows, length)
            first = rows[0]
            if error:
                print(f"{source.name} head {int(first['head'])}: {error}", file=sys.stderr)
                continue
            groups[(int(first['workers']), first['khz'] / 1000)].append(rows)
    result = []
    for (w, mhz), sets in sorted(groups.items()):
        rows = [r for window in sets for r in window]
        data = summarize(rows)
        eff = [summarize(window)['efficiency'] for window in sets]
        d = dict(profile=NAMES.get(w, f'CPU {w} 线程'), mhz=mhz, windows=len(sets),
                 **data, low=min(eff), high=max(eff))
        if w > 0:
            d['cpu_w'] = sum(r['cpu_w'] for r in rows) / len(rows)
            d['cpu_gflop_j'] = data['gflops'] / d['cpu_w'] if d['cpu_w'] else None
        result.append({k: round(v, 5) if isinstance(v, float) else v for k, v in d.items()})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources', type=Path, nargs='+')
    parser.add_argument('--seconds', type=int, default=3, help='expected records per window')
    parser.add_argument('--extra', nargs=2, action='append', default=[],
                        metavar=('SECONDS', 'FILE'), help='additional run with different duration')
    parser.add_argument('--out', type=Path, default=Path('curve'))
    args = parser.parse_args()
    inputs = [(path, args.seconds) for path in args.sources]
    inputs.extend((Path(path), int(length)) for length, path in args.extra)
    data = aggregate(inputs)
    if not data:
        parser.error('no valid windows')
    with args.out.with_suffix('.csv').open('w', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, list(dict.fromkeys(k for row in data for k in row)))
        writer.writeheader()
        writer.writerows(data)
    template = Path(__file__).with_name('curve.html').read_text()
    args.out.with_suffix('.html').write_text(template.replace('/*DATA*/[]', json.dumps(data)))
    for profile in dict.fromkeys(d['profile'] for d in data):
        points = [d for d in data if d['profile'] == profile]
        best = max(points, key=lambda d: d['efficiency'])
        fast = max((d for d in points if d['efficiency'] >= .95 * best['efficiency']),
                   key=lambda d: d['gflops'])
        print(profile, len(points), 'peak', best['mhz'], 'fast', fast['mhz'])
        for d in points:
            print('{mhz:6.1f} {windows} {gflops:6.1f} {watts:5.2f} {efficiency:5.2f}'
                  ' [{low:5.2f}, {high:5.2f}] {peak_c:4.1f}'.format(**d))


if __name__ == '__main__':
    main()
