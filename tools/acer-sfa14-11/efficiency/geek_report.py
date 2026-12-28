#!/usr/bin/env python3
"""Summarize interval-integrated X1E telemetry by Geekbench phase and task."""
import argparse
import csv
import json
from pathlib import Path
import re

EXPECTED = {'Single-Core': 16, 'Multi-Core': 8, 'GPU': 11}


def read_run(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    log = path.with_suffix('.log').read_text()
    if not rows or 'exit 0' not in log.splitlines() or 'RESTORE ERROR' in log:
        raise ValueError(f'incomplete run {path}')
    scores = {key: int(val) for key, val in
              re.findall(r'(Single-Core|Multi-Core|GPU) Score\s+(\d+)', log)}
    powers = []
    previous = None
    for row in rows:
        for k, v in row.items():
            if k not in ('phase', 'task'):
                row[k] = float(v) if k == 'time' else int(v)
        if previous is None or previous[0] != row['head']:
            if previous:
                if row['head'] != previous[0] + 1:
                    raise ValueError(f'gap in power records at {row["time"]}')
                powers.append((previous[1], row['time'], row['system_cw'] / 100))
            previous = (row['head'], row['time'])
    marks = []
    phase = None
    for line in log.splitlines():
        if not re.match(r'^\d+\.\d+ ', line):
            continue
        stamp, text = line.split(' ', 1)
        if text in EXPECTED:
            phase = text
        elif text.startswith('Running '):
            marks.append((float(stamp), phase, text[8:]))
        elif text.startswith(('Uploading results', 'Benchmark Summary', 'Upload failed')):
            marks.append((float(stamp), 'finish', ''))
            break
    if not marks or marks[-1][1] != 'finish':
        raise ValueError('missing end marker')
    # The last ring record can arrive before the last workload message.
    # Leave that trailing partial interval uncounted on every run.
    def window(begin, end, phase, name):
        samples = [r for r in rows if begin <= r['time'] < end]
        bins = [(min(e, end) - max(b, begin), watts) for b, e, watts in powers
                if e > begin and b < end]
        secs = sum(dt for dt, w in bins)
        if not samples or not secs or end - begin - secs > 1.4:
            raise ValueError(f'incomplete telemetry for {phase}/{name}')
        joules = sum(dt*w for dt, w in bins)
        target = samples[-1]['target_khz']/1000
        ceiling = samples[-1].get('ceiling_khz', 0)/1000
        if (target and ceiling) or any(r.get('ceiling_khz', 0) != round(ceiling*1000) for r in samples):
            raise ValueError('invalid ceiling or mixed policies')
        if any(r['target_khz'] != round(target * 1000) for r in samples):
            raise ValueError('target changed during phase')
        if not scores.get(phase):
            raise ValueError(f'missing {phase} score')
        zero_share = None
        if phase == 'GPU':
            freq = [r['gpu_mhz'] for r in samples if r['gpu_mhz']]
            zero_share = round(1 - len(freq)/len(samples), 4)
        else:
            freq = [r[k]/1000 for r in samples for k in ('c0_khz','c1_khz','c2_khz')]
        if ceiling and max(freq, default=0) > ceiling:
            raise ValueError(f'{phase}: exceeded {ceiling} MHz')
        if not name and target and (not freq or freq.count(target)/len(freq) < .95):
            raise ValueError(f'insufficient samples at {target} MHz')
        score = scores.get(phase) if not name else None
        return dict(run=path.stem, phase=phase, task=name, target_mhz=target,
                    ceiling_mhz=ceiling,
                    coverage=round(secs/(end-begin), 4),
                    seconds=round(secs, 2), watts=round(joules/secs, 3),
                    joules=round(joules, 1), score=score,
                    points_per_watt=round(score*secs/joules, 2) if score else None,
                    peak_c=max(s['peak_mc'] for s in samples)/1000,
                    min_mhz=min(freq, default=0), max_mhz=max(freq, default=0),
                    gpu_zero_fraction=zero_share,
                    target_fraction=round(freq.count(target)/len(freq), 3)
                    if freq and target else None)
    phases = list(dict.fromkeys(m[1] for m in marks[:-1]))
    if phases not in (['Single-Core', 'Multi-Core'], ['GPU']):
        raise ValueError(f'incomplete phase list {phases}')
    for part in phases:
        ids = [i for i, m in enumerate(marks) if m[1] == part]
        if len(ids) != EXPECTED[part] or len({marks[i][2] for i in ids}) != len(ids):
            raise ValueError(f'{part} has {len(ids)} tasks')
        yield window(marks[ids[0]][0], marks[ids[-1]+1][0], part, '')
        for i in ids:
            yield window(marks[i][0], marks[i+1][0], part, marks[i][2])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs', nargs='+', type=Path)
    p.add_argument('--out', type=Path, default=Path('geek-results.csv'))
    args = p.parse_args()
    rows = [r for path in args.runs for r in read_run(path)]
    if len(set(path.stem for path in args.runs)) != len(args.runs):
        p.error('use distinct run names')
    with args.out.open('w', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    template = Path(__file__).with_name('geek.html').read_text()
    encoded = json.dumps(rows).replace('<', r'\u003c')
    args.out.with_suffix('.html').write_text(template.replace('/*RESULTS*/[]', encoded))
    for row in rows:
        if not row['task']:
            print(*row.values())
