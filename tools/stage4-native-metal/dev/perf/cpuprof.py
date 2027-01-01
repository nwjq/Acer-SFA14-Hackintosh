#!/usr/bin/env python3
"""cpuprof.py RESULT cand.map [IMAGE]   what cpuprof.c has sampled: functions by own time, and with what they call.
IMAGE is the file name of the driver in the process, default new. Names come from the map of the same build (out/cand.map)."""
import bisect, collections, re, subprocess, sys
result, link_map, image = sys.argv[1], sys.argv[2], (sys.argv[3:] or ['new'])[0]
starts, names = [], []
on = False
for line in open(link_map, errors='replace'):
    if line.startswith('# Symbols'): on = True
    elif line.startswith('# Dead'): break
    elif on and (m := re.match(r'0x([0-9A-F]+)\s+0x([0-9A-F]+)\s+\[ *\d+\] (.*)', line)): starts.append(int(m[1], 16)); names.append(m[3])
order = sorted(range(len(starts)), key=starts.__getitem__); starts = [starts[i] for i in order]; names = [names[i] for i in order]
images, stacks, system = [], [], {}
for line in open(result):
    p = line.split()
    if p[0] == 'I': images.append((int(p[1], 16), ' '.join(p[2:])))
    elif p[0] == 'N': system[int(p[1], 16)] = p[2]
    else: stacks.append([int(x, 16) for x in p[1:]])
images.sort(); bases = [b for b, _ in images]
def name(a):
    i = bisect.bisect_right(bases, a) - 1
    if i < 0: return '?'
    lib = images[i][1].split('/')[-1]
    if lib != image: return f'{system[a]} [{lib}]' if a in system else f'[{lib}]'
    return names[bisect.bisect_right(starts, a - bases[i]) - 1]
own, inside, callers = collections.Counter(), collections.Counter(), collections.Counter()
for s in stacks:
    f = [name(s[0])] + [name(a - 4) for a in s[1:]]
    own[f[0]] += 1
    if '[lib' in f[0]:   # who of the driver asked for it
        for x, a in zip(f[1:], s[1:]):
            if '[' not in x or x.startswith(('-[', '+[')): callers[f'{f[0]}  <-  {x}'] += 1; break
    for x in set(f): inside[x] += 1
used = [x for c in (own, inside, callers) for x, _ in c.most_common(60)]
plain = dict(zip(used, subprocess.run(['xcrun', 'c++filt'], input='\n'.join(x if not x.startswith('__ZN') and not x.startswith('_R') else x for x in used), capture_output=True, text=True).stdout.split('\n')))
n = len(stacks)
print(n, 'samples')
for title, c in ('own time', own), ('with callees', inside), ('system functions and the driver function that called them', callers):
    print('--', title)
    for x, k in c.most_common(42): print(f'{100*k/n:5.1f}%  {plain.get(x, x)[:150]}')
