#!/usr/bin/env python3
"""
show_evidence.py — the LOG EVIDENCE behind each judged decision.

For every reroute and every hold of the chosen runs it shows
  1. the AI's decision     (raw line from reroutes.csv / holds.csv)
  2. the measured truth    (raw lines from links.csv for the link involved)
  3. the check             (what evaluate.py looks for, and the result)
so you can show HOW the evaluation judged the AI, one decision at a time.

Run from ~/fyp:
    python3 show_evidence.py                       # the 5 presented runs
    python3 show_evidence.py demo2-190942          # just one of them
    python3 show_evidence.py all                   # every run in the logs
Standard library only, so the VM's own python3 runs it.
The dashboard (Evaluate tab → Log evidence) uses the same code.

It only READS the logs. The official numbers are still evaluate.py's;
this mirrors its rules so each verdict can be explained with real lines.

Note: in the logs switches are numbered from 0 (u=0,v=1 means s1->s2),
util is a fraction (0.43 = 43%).
"""

import csv
import io
import json
import os
import sys

DIR       = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         'knowledge', 'decision_log')
TARGET    = 0.85    # congestion line          (evaluate.py TARGET)
HORIZON   = 10      # polls watched after a warning (evaluate.py HORIZON)
CALM      = 0.55    # load below this ends a busy period (evaluate.py CALM)
STATS_LAG = 3       # polls before a moved flow leaves ONOS's stats

# the runs shown in the presentation (used when no run is given)
RUNS = ['demo1-125307', 'demo1_burst-161634', 'demo2-190942',
        'demo3-194757', 'demo4-212809']

KEY = ("u,v = switch number − 1 (0,1 = s1→s2) · util 0.43 = 43% · "
       "would-be = load + the flow moved off it · degraded = loss > 1% and "
       "instability > 0.05 · proactive = score > 0.40 and load < 85%")


def read(name):
    """(header line, [(raw line, row dict)]) with NUL bytes removed."""
    path = os.path.join(DIR, name)
    if not os.path.exists(path):
        return '', []
    with open(path, errors='replace') as f:
        text = f.read().replace('\0', '')
    lines = text.splitlines()
    if not lines:
        return '', []
    header = lines[0]
    out = []
    for raw in lines[1:]:
        try:
            row = next(csv.DictReader(io.StringIO(header + '\n' + raw)))
            int(row['step'])
        except (StopIteration, ValueError, KeyError, TypeError):
            continue
        out.append((raw, row))
    return header, out


def s(n):
    return f"s{int(n) + 1}"


def path_txt(p):
    return '→'.join(s(x) for x in p.split('-') if x != '')


def pct(x):
    return f"{x * 100:.0f}%"


def collect(want=None):
    """Evidence for the runs in `want` (exact names or prefixes; None or
    [] = every run). Returns {'runs': [...], 'error': str|None}."""
    lh, links = read('links.csv')
    rh, reroutes = read('reroutes.csv')
    hh, holds = read('holds.csv')
    # loss / instability / score per logged link row (runs recorded after
    # this was added; older runs simply don't have it)
    HL = {}
    for _, r in read('link_health.csv')[1]:
        try:
            HL[(r['run'], int(r['step']), int(r['u']), int(r['v']))] = (
                float(r['loss']), float(r['instability']), float(r['score']))
        except (ValueError, KeyError, TypeError):
            continue
    if not links:
        return {'runs': [], 'error': "no knowledge/decision_log/links.csv yet"}

    # links.csv -> run -> (u,v) -> step -> (raw, util, reason, cap)
    L = {}
    for raw, r in links:
        try:
            e = (int(r['u']), int(r['v']))
            L.setdefault(r['run'], {}).setdefault(e, {})[int(r['step'])] = \
                (raw, float(r['util']), r['reason'], float(r['cap'] or 10))
        except (ValueError, KeyError, TypeError):
            continue

    def chosen(run):
        return not want or any(run == w or run.startswith(w) for w in want)

    names = sorted({r['run'] for _, r in reroutes + holds if chosen(r['run'])})
    out = []
    for run in names:
        lk = L.get(run, {})
        last = max((t for d in lk.values() for t in d), default=0)
        R = [(raw, r) for raw, r in reroutes if r['run'] == run]
        H = [(raw, r) for raw, r in holds if r['run'] == run]

        # flow moved OFF each link (for the would-be load)
        moved = {}
        for _, r in R:
            old = [int(x) for x in r['old_path'].split('-') if x]
            new = [int(x) for x in r['new_path'].split('-') if x]
            ne = set(zip(new, new[1:]))
            try:
                m = float(r['moved_mbps'])
            except (ValueError, TypeError):
                m = 0.0
            for e in zip(old, old[1:]):
                if e not in ne:
                    moved.setdefault(e, []).append((int(r['step']), m))

        def rec(e, t):
            return lk.get(e, {}).get(t, (None, 0.0, 'none', 10.0))

        def cap(e):
            for v in lk.get(e, {}).values():
                return v[3]
            return 10.0

        def would(e, t, w):
            extra = sum(m for st, m in moved.get(e, [])
                        if w <= st and st + STATS_LAG <= t)
            return rec(e, t)[1] + extra / cap(e)

        def warn_start(e, t):
            """first proactive warning of the busy period around step t"""
            w = k = t
            while k - 1 in lk.get(e, {}) and (
                    rec(e, k - 1)[2] in ('proactive', 'quiet')
                    or rec(e, k - 1)[1] >= CALM):
                k -= 1
                if rec(e, k)[2] == 'proactive':
                    w = k
            return w

        def rows(e, a, b, w=None, trig=None):
            res = []
            for t in range(a, b + 1):
                for d in (e, (e[1], e[0])):
                    r_ = lk.get(d, {}).get(t)
                    if not r_:
                        continue
                    raw, u_, why, _ = r_
                    note = f"{s(d[0])}→{s(d[1])} {pct(u_)} {why}"
                    hv = HL.get((run, t, d[0], d[1]))
                    if hv:
                        note += (f" · loss {hv[0] * 100:.1f}% · instability "
                                 f"{hv[1]:.2f} · score {hv[2]:.2f}")
                    hot = trig is not None and why == trig
                    if w is not None and d == e:
                        wb = would(e, t, w)
                        if abs(wb - u_) > 0.005:
                            note += f" (would-be {pct(wb)})"
                        if wb >= TARGET:
                            note += "  ≥85%"
                            hot = True
                    res.append({'raw': raw, 'note': note, 'step': t,
                                'hot': hot, 'key': t == w})
            return res

        def not_judged():
            return (f"NOT JUDGED: the run ended at step {last}, before the "
                    f"{HORIZON}-poll window was over (evaluate.py skips it too)")

        items = []
        for raw, r in R:
            st, trig = int(r['step']), r['trigger']
            edges = []
            for part in (r['trigger_edges'] or '').split(';'):
                try:
                    uv, why = part.split(':')
                    a, b = uv.split('>')
                    edges.append(((int(a), int(b)), why))
                except ValueError:
                    continue
            for e, why in edges:
                it = {'kind': 'reroute', 'trigger': trig, 'step': st,
                      'flow': r['flow'],
                      'decision_header': rh, 'decision_raw': raw,
                      'summary': f"step {st}: {r['flow']} moved "
                                 f"{path_txt(r['old_path'])} ➜ "
                                 f"{path_txt(r['new_path'])}, blamed link "
                                 f"{s(e[0])}→{s(e[1])} ({why})",
                      'measured_header': lh}
                if trig == 'proactive' and why == 'proactive':
                    w = warn_start(e, st)
                    it['rows'] = rows(e, w - 1, w + HORIZON, w)
                    it['check'] = (f"Warning from step {w}: did the link's "
                                   f"would-be load reach 85% within "
                                   f"{HORIZON} polls?")
                    if w + HORIZON > last:
                        it['result'], it['verdict'] = not_judged(), 'skip'
                    else:
                        hit = [t for t in range(w, w + HORIZON + 1)
                               if would(e, t, w) >= TARGET]
                        pk = max(would(e, t, w)
                                 for t in range(w, w + HORIZON + 1))
                        it['result'] = (f"{'YES at step ' + str(hit[0]) if hit else 'NO'}"
                                        f" (peak {pct(pk)}) → "
                                        f"{'CORRECT reroute' if hit else 'UNNECESSARY reroute'}")
                        it['verdict'] = 'ok' if hit else 'bad'
                elif trig != 'proactive':
                    it['rows'] = rows(e, st - 3, st + 1, trig=trig)
                    rs = [rec(e, t)[2] for t in (st - 1, st)]
                    us = [rec(e, t)[1] for t in (st - 1, st)]
                    if trig == 'fault':
                        ok, rule = 'fault' in rs, "link really DOWN (label fault)"
                    elif trig == 'degraded':
                        ok, rule = 'degraded' in rs, \
                            "link really lossy + unstable (label degraded)"
                    else:
                        ok = 'reactive' in rs or max(us) > 0.70
                        rule = "link really busy (label reactive or load > 70%)"
                    it['check'] = f"At step {st - 1}–{st}, was the {rule}?"
                    it['result'] = (f"{'YES' if ok else 'NO'} → "
                                    f"{'CORRECT' if ok else 'NOT justified'} "
                                    f"{trig} reroute")
                    it['verdict'] = 'ok' if ok else 'bad'
                    for x in it['rows']:
                        x['key'] = x['step'] == st
                else:
                    continue
                items.append(it)

        # holds: one per busy period of a link (as evaluate.py counts them)
        seen = set()
        for raw, r in H:
            st = int(r['step'])
            for part in (r['edges'] or '').split(';'):
                try:
                    a, b = part.split('>')
                    e = (int(a), int(b))
                except ValueError:
                    continue
                w = warn_start(e, st)
                if (e, w) in seen:
                    continue
                seen.add((e, w))
                it = {'kind': 'hold', 'trigger': 'hold', 'step': st,
                      'flow': r['flow'],
                      'decision_header': hh, 'decision_raw': raw,
                      'summary': f"step {st}: {r['flow']} kept on "
                                 f"{path_txt(r['path'])} (waiting, not "
                                 f"rerouting), warning on {s(e[0])}→{s(e[1])}",
                      'measured_header': lh,
                      'rows': rows(e, w - 1, w + HORIZON, w),
                      'check': (f"Warning from step {w}: did the load stay "
                                f"below 85% for {HORIZON} polls?")}
                if w + HORIZON > last:
                    it['result'], it['verdict'] = not_judged(), 'skip'
                else:
                    hit = [t for t in range(w, w + HORIZON + 1)
                           if would(e, t, w) >= TARGET]
                    pk = max(would(e, t, w) for t in range(w, w + HORIZON + 1))
                    it['result'] = (f"{'NO, reached 85% at step ' + str(hit[0]) if hit else 'YES'}"
                                    f" (peak {pct(pk)}) → "
                                    f"{'WRONG hold' if hit else 'CORRECT hold'}")
                    it['verdict'] = 'bad' if hit else 'ok'
                items.append(it)

        items.sort(key=lambda x: x['step'])
        out.append({'run': run, 'reroutes': len(R), 'hold_rows': len(H),
                    'items': items,
                    'correct': sum(i['verdict'] == 'ok' for i in items),
                    'judged': sum(i['verdict'] != 'skip' for i in items)})
    return {'runs': out, 'error': None, 'key': KEY}


def print_text(ev):
    if ev['error']:
        print(ev['error'])
        return
    if not ev['runs']:
        print("no reroutes or holds for those runs")
        return
    for run in ev['runs']:
        print('=' * 78)
        print(f"RUN {run['run']}:  {run['reroutes']} reroute(s), "
              f"{run['hold_rows']} hold row(s)  —  "
              f"{run['correct']}/{run['judged']} correct")
        print('=' * 78)
        for it in run['items']:
            head = (f"REROUTE ({it['trigger']})" if it['kind'] == 'reroute'
                    else 'HOLD')
            print(f"\n▶ {head}")
            print(f"   AI decision ({it['decision_header']})")
            print(f"     {it['decision_raw']}")
            print(f"     ← {it['summary']}")
            print(f"   measured ({it['measured_header']})")
            for r in it['rows']:
                print(f"     {r['raw']:<58} ← {r['note']}")
            print(f"   check: {it['check']}")
            print(f"   → {it['result']}")
        print()
    print(KEY + "\n(official totals: python3 evaluate.py precision)")


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if a != '--json']
    want = args or RUNS
    if want == ['all']:
        want = []
    ev = collect(want)
    if '--json' in sys.argv:
        print(json.dumps(ev, ensure_ascii=False))
    else:
        print_text(ev)
