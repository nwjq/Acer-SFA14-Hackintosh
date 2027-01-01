#!/usr/bin/env python3
"""traceprof.py EXPORT.xml cand.map PROCESS...   what the driver costs in real programs.
On the Acer, as root:  xctrace record --template 'Time Profiler' --all-processes --time-limit 5s --output x.trace
  xctrace export --input x.trace --xpath '/trace-toc/run[@number="1"]/data/table[@schema="time-profile"]' > x.xml
Samples are 1 ms. cand.map has to be from the build that is installed. PROCESS is a part of its name, e.g. WindowServer."""
import bisect, collections, re, subprocess, sys
import xml.etree.ElementTree as ET
xml, link_map, wanted = sys.argv[1], sys.argv[2], sys.argv[3:]
starts, names, on = [], [], False
for line in open(link_map, errors='replace'):
    if line.startswith('# Symbols'): on = True
    elif line.startswith('# Dead'): break
    elif on and (m := re.match(r'0x([0-9A-F]+)\s+0x([0-9A-F]+)\s+\[ *\d+\] (.*)', line)): starts.append(int(m[1], 16)); names.append(m[3])
order = sorted(range(len(starts)), key=starts.__getitem__); starts = [starts[i] for i in order]; names = [names[i] for i in order]
root = ET.parse(xml).getroot()
ids = {e.attrib['id']: e for e in root.iter() if 'id' in e.attrib}
real = lambda e: ids[e.attrib['ref']] if e is not None and 'ref' in e.attrib else e
memo = {}
def frame(e):
    e = real(e); k = e.attrib['id']
    if k not in memo:
        b = real(e.find('binary')); a = int(e.attrib['addr'], 16)
        if b is None: memo[k] = (False, '?')
        elif b.attrib['name'] == 'NativeAdrenoMetalV2':
            memo[k] = (True, names[bisect.bisect_right(starts, a - int(b.attrib['load-addr'], 16)) - 1])
        else: memo[k] = (False, f"{e.attrib['name'][:70]} [{b.attrib['name']}]")
    return memo[k]
data = collections.defaultdict(lambda: [0, 0, collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()])
for row in root.iter('row'):
    p = real(row.find('process')).attrib['fmt']
    if not any(w in p for w in wanted): continue
    d = data[p]; d[0] += 1
    t = row.find('tagged-backtrace'); t = real(t)
    if t is None: continue
    bt = t.find('backtrace'); bt = real(bt) if bt is not None else t
    fs = [frame(f) for f in bt.findall('frame')]
    mine = [n for m, n in fs if m]
    if not mine: continue
    d[1] += 1
    d[5][real(row.find('thread')).attrib['fmt'].split(' (')[0][:60]] += 1
    (d[2] if fs[0][0] else d[3])[mine[0] if fs[0][0] else f'{fs[0][1]}  <-  {mine[0]}'] += 1
    for n in set(mine): d[4][n] += 1
def show(c, k, n):
    top = c.most_common(k); text = subprocess.run(['xcrun', 'c++filt'], input='\n'.join(x for x, _ in top), capture_output=True, text=True).stdout.split('\n')
    for (x, v), t in zip(top, text): print(f'   {v:5d} ms {100*v/n:5.1f}%  {t[:150]}')
for p, (n, m, own, system, inside, threads) in sorted(data.items(), key=lambda kv: -kv[1][0]):
    print(f'== {p}: {n} ms, {m} ms ({100*m/max(n,1):.0f}%) in the driver or below')
    if not m: continue
    print('  driver functions, with callees'); show(inside, 26, m)
    print('  driver functions, own time'); show(own, 14, m)
    print('  system functions called by the driver'); show(system, 14, m)
    print('  threads', threads.most_common(5))
