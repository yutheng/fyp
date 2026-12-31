#!/usr/bin/env python3
"""
eval_traffic.py  —  Scaled system-evaluation traffic benchmark (50+ decisions)

Runs ONLY as a standalone evaluation driver in the Mininet CLI.
All 5 solo demo scripts (demo1.py, demo1_burst.py, demo2.py, demo3.py,
demo4.py) remain completely untouched for live demonstrations.

WHAT IT TESTS (52 active cases + 2 calm negative checks = target 50+ decisions):
  1. calm           (2)  — light TCP baseline (negative check: expect 0 alarms)
  2. proactive     (10)  — gradual TCP staircase ramps on 10 distinct (src, dst)
  3. video_burst    (6)  — 6 direct 1-hop pairs to SERVICE_TABLE video ports (:5002),
                           2 ON/OFF ramp chunks each -> [Hold] decisions
  4. bulk_vs_video  (6)  — controlled A/B contrast using SERVICE_TABLE:
                           4 bulk flows (:5001, patience 0 -> reroute immediately)
                           2 video flows (:5002, patience 5 -> hold on gentle burst)
  5. reactive      (10)  — instant UDP overload (~0.82 * cap) on 10 distinct (src, dst)
  6. degraded       (8)  — ONOS stats-window synced UDP oversend (1.15 * cap)
                           on 8 distinct (src, dst)
  7. fault         (12)  — link-down + recovery on 12 distinct verified links/pairs
                           (run last per batch so reliability memory doesn't bias
                           proactive/reactive/degraded tests)

HOW TO RUN (with a separate RUN_LABEL so demo logs stay separate):
  Terminal 1 (ONOS + Mininet running as usual)
  Terminal 2 (AI controller):
      RUN_LABEL=eval_full python3 deploy.py
      # or split into two ~25-min halves:
      #   RUN_LABEL=eval_p1 python3 deploy.py   (with preset='part1')
      #   RUN_LABEL=eval_p2 python3 deploy.py   (with preset='part2')

  Mininet CLI:
      mininet> py exec(open('./fyp/eval_traffic.py').read(), globals())
      mininet> py run_eval(net, preset='quick')    # ~7 min sanity check (8 cases)
      mininet> py run_eval(net, preset='full')     # 52 active + 2 calm (~45-55 min)
      mininet> py run_eval(net, preset='part1')    # first half (~25 min)
      mininet> py run_eval(net, preset='part2')    # second half (~25 min)
      mininet> py stop_eval(net)                   # stop traffic & restore all links UP

  Score ONLY the evaluation runs afterwards (keeps solo demo runs separate):
      python3 evaluate.py precision eval

  Your old solo demo runs remain separately viewable anytime:
      python3 evaluate.py precision demo

OFFLINE SELF-CHECK (no Mininet or ONOS needed):
      python3 eval_traffic.py --check
"""

import base64
import csv
import io
import json
import os
import socket
import sys
import time
import urllib.request
from collections import deque


# ----------------------------------------------------------------------
# Configuration & NSFNET ground-truth topology (mirrors nsfnet.py)
# ----------------------------------------------------------------------

ONOS_URL    = "http://localhost:8181/onos/v1"
ONOS_AUTH   = ("onos", "rocks")
DETECT_WAIT = 25     # max seconds waiting for priority>=50000 rules in ONOS
SYNC_WAIT   = 8      # max seconds waiting for ONOS stats-window refresh
SETTLE_S    = 10     # let target flow establish before applying load/fault
COOLDOWN_S  = 14     # let old rules expire between cases (idle_timeout=10s)

# Mirrors nsfnet.py links: (u, v, cap_Mbps) using 1-based switch numbers.
# `python3 eval_traffic.py --check` asserts exact equality with nsfnet.py.
NSFNET_LINKS = [
    (1,  2,  10), (1,  3,  15), (1,  4,  20),
    (2,  3,  10), (2,  8,  15), (3,  6,  20),
    (4,  5,  10), (4,  9,  15), (5,  6,  20),
    (5,  7,  10), (6,  13, 15), (6,  14, 20),
    (7,  8,  10), (8,  11, 15), (9,  10, 20),
    (9,  12, 10), (10, 11, 15), (10, 13, 20),
    (11, 12, 10), (11, 14, 15), (12, 13, 20),
]

LINK_CAP = {}
ADJ = {i: [] for i in range(1, 15)}
for _u, _v, _c in NSFNET_LINKS:
    LINK_CAP[(_u, _v)] = _c
    LINK_CAP[(_v, _u)] = _c
    ADJ[_u].append(_v)
    ADJ[_v].append(_u)

DECISION_DIRS = [
    './fyp/knowledge/decision_log',
    './knowledge/decision_log',
]

# Proactive staircase ramp shape (same accelerating weights as demo1.py)
PROACTIVE_STEPS = [
    (2.0, 8),
    (2.0, 8),
    (3.0, 11),
    (3.5, 15),
]
PROACTIVE_UTIL_BY_CAP = {
    10: 0.90,
    15: 0.85,
    20: 0.80,
}

# Video burst ramp profiles scaled to link capacity (~0.70 measured top step
# with ~16% TCP header overhead, matching demo1_burst.py)
VIDEO_RAMP_BY_CAP = {
    10: [(0.7, 4), (2.7, 4), (6.0, 11)],
    15: [(1.0, 4), (4.0, 4), (9.0, 11)],
    20: [(1.5, 4), (5.5, 4), (12.0, 11)],
}
VIDEO_OFF_S  = 9
VIDEO_CYCLES = 2     # 2 chunks x (19s on + 9s off) = 56s per direct pair

# Reactive UDP overload (below capacity to avoid false LLDP Link DOWN)
REACTIVE_UTIL = 0.82

# Degraded UDP oversend (just above capacity -> loss + instability)
DEGRADED_FACTOR      = 1.15
DEGRADED_FLOOD_S     = 14
DEGRADED_COOLDOWN_S  = 16
DEGRADED_MAX_RETRIES = 2

# Fault link-down timings
FAULT_DOWN_S     = 18
FAULT_RECOVERY_S = 10

# Pattern matching only our embedded host-side burst/sink processes
BURST_PATTERN = r"eval_traffic\.py (sink|burst)"


# ----------------------------------------------------------------------
# 52 Active Test Cases + 2 Calm Negative Controls
# ----------------------------------------------------------------------

CALM_FLOWS = [
    (1, 14, 2.0),
    (4, 5,  2.0),
    (6, 9,  2.0),
    (7, 11, 2.0),
]

PROACTIVE_CASES = [
    (4,  13, 4.0),   # s4->s9->(s10|s12)->s13 or s4->s5->s6->s13
    (1,  7,  3.0),   # s1->s2->s8->s7 | s1->s4->s5->s7
    (11, 9,  3.0),   # s11->s10->s9 | s11->s12->s9
    (6,  8,  3.0),   # s6->(s3->s2|s5->s7|s14->s11)->s8
    (8,  13, 3.0),   # s8->s11->(s10|s12)->s13
    (9,  14, 3.0),   # s9->(s10|s12)->s11->s14
    (4,  11, 3.0),   # s4->s9->(s10|s12)->s11
    (5,  10, 3.0),   # s5->s4->s9->s10 | s5->s6->s13->s10
    (10, 12, 3.0),   # s10->(s9|s11|s13)->s12
    (13, 4,  4.0),   # s13->(s6->s5|s10->s9|s12->s9)->s4
]

# All direct 1-hop pairs matching SERVICE_TABLE video entries (:5002)
VIDEO_BURST_CASES = [
    (2,  8,  5002),  # s2->s8  (15M) — h8:5002 video
    (7,  8,  5002),  # s7->s8  (10M) — h8:5002 video
    (11, 8,  5002),  # s11->s8 (15M) — h8:5002 video
    (6,  13, 5002),  # s6->s13 (15M) — h13:5002 video
    (10, 13, 5002),  # s10->s13(20M) — h13:5002 video
    (12, 13, 5002),  # s12->s13(20M) — h13:5002 video
]

# Bulk vs Video contrast — all target h13 (SERVICE_TABLE: :5001=bulk, :5002=video)
BULK_CONTRAST_CASES = [
    (4,  13, 5001, 'bulk',  4.0),
    (8,  13, 5001, 'bulk',  3.0),
    (9,  13, 5001, 'bulk',  3.0),
    (11, 13, 5001, 'bulk',  3.0),
    (4,  13, 5002, 'video', 3.0),
    (9,  13, 5002, 'video', 3.0),
]

REACTIVE_CASES = [
    (11, 9,  4.0),
    (4,  11, 3.0),
    (9,  14, 3.0),
    (10, 12, 3.0),
    (12, 10, 3.0),
    (1,  7,  3.0),
    (5,  10, 3.0),
    (5,  11, 3.0),
    (14, 9,  3.0),
    (9,  13, 3.0),
]

DEGRADED_CASES = [
    (6,  8,  3.0),
    (8,  6,  3.0),
    (4,  13, 3.0),
    (13, 4,  3.0),
    (11, 13, 3.0),
    (11, 9,  3.0),
    (10, 12, 3.0),
    (12, 10, 3.0),
]

# (src, dst, bw_Mbps, default_link_tuple)
FAULT_CASES = [
    (4,  2,  4.0, (1,  2)),
    (2,  11, 4.0, (8,  11)),
    (6,  13, 4.0, (6,  13)),
    (9,  12, 3.0, (9,  12)),
    (1,  5,  3.0, (4,  5)),
    (4,  9,  4.0, (4,  9)),
    (3,  8,  4.0, (2,  8)),
    (10, 14, 4.0, (11, 14)),
    (5,  8,  3.0, (7,  8)),
    (12, 10, 4.0, (12, 13)),
    (1,  6,  4.0, (3,  6)),
    (7,  11, 4.0, (8,  11)),
]


def _build_plan(preset='full'):
    """Return ordered list of (kind, spec) cases for the chosen preset."""
    calm     = [('calm', {'duration': 30})]
    pro      = [('proactive', {'src': s, 'dst': d, 'bw': bw})
                for s, d, bw in PROACTIVE_CASES]
    vid      = [('video_burst', {'src': s, 'dst': d, 'port': p})
                for s, d, p in VIDEO_BURST_CASES]
    contrast = [('contrast', {'src': s, 'dst': d, 'port': p,
                              'cls': c, 'bw': bw})
                for s, d, p, c, bw in BULK_CONTRAST_CASES]
    react    = [('reactive', {'src': s, 'dst': d, 'bw': bw})
                for s, d, bw in REACTIVE_CASES]
    deg      = [('degraded', {'src': s, 'dst': d, 'bw': bw})
                for s, d, bw in DEGRADED_CASES]
    fault    = [('fault', {'src': s, 'dst': d, 'bw': bw, 'default_link': lk})
                for s, d, bw, lk in FAULT_CASES]

    if preset == 'quick':
        return [calm[0], pro[0], vid[0], contrast[0], contrast[4],
                react[0], deg[0], fault[0]]
    if preset == 'part1':
        # Faults kept at the END so reliability memory stays clean earlier
        return (calm + pro[:5] + vid[:3] + contrast[:2] + [contrast[4]]
                + react[:5] + deg[:4] + fault[:6])
    if preset == 'part2':
        return (pro[5:] + vid[3:] + contrast[2:4] + [contrast[5]]
                + react[5:] + deg[4:] + fault[6:] + calm)
    if preset == 'full':
        return calm + pro + vid + contrast + react + deg + fault + calm
    raise ValueError(
        f"Unknown preset '{preset}' — use 'full', 'part1', 'part2', or 'quick'")


# ----------------------------------------------------------------------
# Embedded host-side burst/sink helper (mirrors demo1_burst.py)
# ----------------------------------------------------------------------

def sink(port):
    """Accept TCP connections on `port` and discard incoming data."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(('0.0.0.0', port))
    srv.listen(8)
    while True:
        conn, _ = srv.accept()
        try:
            while conn.recv(65536):
                pass
        except OSError:
            pass
        finally:
            conn.close()


def burst(dst_ip, port, off_s, cycles, profile):
    """ONE persistent TCP connection sending `cycles` rising ramp chunks."""
    sock = socket.create_connection((dst_ip, port), timeout=10)
    chunk = b'x' * 16384
    try:
        for c in range(cycles):
            for mbps, secs in profile:
                bytes_per_s = mbps * 1e6 / 8.0
                t0, sent = time.time(), 0
                while time.time() - t0 < secs:
                    sock.sendall(chunk)
                    sent += len(chunk)
                    ahead = sent / bytes_per_s - (time.time() - t0)
                    if ahead > 0:
                        time.sleep(ahead)
            if c < cycles - 1:
                time.sleep(off_s)
    finally:
        sock.close()


def _profile_str(profile):
    return ','.join(f"{m}:{s}" for m, s in profile)


def _parse_profile(spec):
    return [tuple(float(x) for x in step.split(':'))
            for step in spec.split(',')]


def _find_self_script():
    """Locate eval_traffic.py whether Mininet started from ~ or ~/fyp."""
    for candidate in ('./fyp/eval_traffic.py', './eval_traffic.py'):
        if os.path.exists(candidate):
            return os.path.abspath(candidate)
    if '__file__' in globals() and os.path.exists(__file__):
        return os.path.abspath(__file__)
    return None


# ----------------------------------------------------------------------
# Graph / NSFNET helpers
# ----------------------------------------------------------------------

def _ip(h):
    return f"192.168.1.{h}"


def _bfs_path(src, dst, allowed_nodes=None, banned_edge=None):
    """Shortest hop path (1-based nodes) with optional node filter & ban."""
    if allowed_nodes is not None and (src not in allowed_nodes
                                      or dst not in allowed_nodes):
        return None
    ban = None
    if banned_edge is not None:
        a, b = banned_edge
        ban = (min(a, b), max(a, b))
    q = deque([[src]])
    seen = {src}
    while q:
        path = q.popleft()
        u = path[-1]
        if u == dst:
            return path
        for v in ADJ[u]:
            if v in seen:
                continue
            if allowed_nodes is not None and v not in allowed_nodes:
                continue
            if ban is not None and (min(u, v), max(u, v)) == ban:
                continue
            seen.add(v)
            q.append(path + [v])
    return None


def _pick_cong_hop(path):
    """Pick the lowest-capacity hop (u, v) along `path` (1-based)."""
    best = None
    for u, v in zip(path, path[1:]):
        cap = LINK_CAP.get((u, v), 10)
        if best is None or cap < best[2]:
            best = (u, v, cap)
    return (best[0], best[1]) if best else None


def _pick_fault_hop(path, src, dst):
    """Pick a hop (u, v) on `path` whose removal keeps src->dst connected."""
    for u, v in zip(path, path[1:]):
        if _bfs_path(src, dst, banned_edge=(u, v)) is not None:
            return (u, v)
    return None


# ----------------------------------------------------------------------
# ONOS REST helpers
# ----------------------------------------------------------------------

def _onos_get(path):
    tok = base64.b64encode(f"{ONOS_AUTH[0]}:{ONOS_AUTH[1]}".encode()).decode()
    req = urllib.request.Request(
        f"{ONOS_URL}/{path}", headers={"Authorization": f"Basic {tok}"})
    return json.load(urllib.request.urlopen(req, timeout=3))


def _switch_no(device_id):
    try:
        return int(device_id.split(':')[-1], 16)
    except ValueError:
        return None


def detect_active_path(src, dst, dport=None, wait=DETECT_WAIT):
    """
    Reconstruct the exact ordered switch path [src, ..., dst] installed
    by the RL controller (priority >= 50000, newest rules) for h<src>->h<dst>.
    If `dport` is given, matches TCP_DST/UDP_DST == dport too.
    """
    want_src, want_dst = f"{_ip(src)}/32", f"{_ip(dst)}/32"
    end = time.time() + wait
    while time.time() < end:
        try:
            flows = _onos_get('flows').get('flows', [])
        except Exception as e:
            print(f"    (ONOS not reachable: {e}) retrying...")
            time.sleep(2)
            continue
        age = {}
        for f in flows:
            if f.get('priority', 0) < 50000:
                continue
            if f.get('state', 'ADDED') != 'ADDED':
                continue
            crit = {c.get('type'): c for c in
                    f.get('selector', {}).get('criteria', [])}
            if crit.get('IPV4_SRC', {}).get('ip') != want_src or \
               crit.get('IPV4_DST', {}).get('ip') != want_dst:
                continue
            if dport is not None:
                p_tcp = crit.get('TCP_DST', {}).get('tcpPort')
                p_udp = crit.get('UDP_DST', {}).get('udpPort')
                if dport not in (p_tcp, p_udp):
                    continue
            n = _switch_no(f.get('deviceId', ''))
            if n is not None:
                life = float(f.get('life', 0) or 0)
                age[n] = min(age.get(n, life), life)
        # execute.py installs forward rules (IPV4_SRC -> IPV4_DST) on
        # path[0] .. path[-2] ONLY (not on the destination switch dst),
        # so require src in age and allow dst as the terminal hop.
        if src in age:
            newest = min(age.values())
            fresh_nodes = {n for n, a in age.items() if a <= newest + 4}
            for allowed in (fresh_nodes | {dst}, set(age.keys()) | {dst}):
                path = _bfs_path(src, dst, allowed_nodes=allowed)
                if path is not None and all(
                        n in (allowed - {dst}) for n in path[:-1]):
                    return path
        time.sleep(2)
    return None


def wait_stats_refresh(switch, timeout=SYNC_WAIT):
    """Block until ONOS publishes NEW port statistics for s<switch>."""
    dev = f"of:{switch:016x}"

    def snap():
        try:
            for d in _onos_get('statistics/delta/ports').get('statistics', []):
                if d.get('device') == dev:
                    return json.dumps(d.get('ports', []), sort_keys=True)
        except Exception:
            return None
        return None

    first = snap()
    if first is None:
        return False
    end = time.time() + timeout
    while time.time() < end:
        time.sleep(0.2)
        cur = snap()
        if cur is not None and cur != first:
            return True
    return False


# ----------------------------------------------------------------------
# Decision log helpers (read-only progress tracking)
# ----------------------------------------------------------------------

def _log_dir():
    for d in DECISION_DIRS:
        if os.path.isdir(d):
            return d
    return None


def _read_csv_rows(path):
    if not path or not os.path.exists(path):
        return []
    try:
        with open(path, errors='replace') as f:
            text = f.read().replace('\0', '')
        return list(csv.DictReader(io.StringIO(text)))
    except OSError:
        return []


def _decisions_since(t0):
    """Return dict {'fault':n, 'degraded':n, 'reactive':n, 'proactive':n, 'hold':n}."""
    counts = {'fault': 0, 'degraded': 0, 'reactive': 0,
              'proactive': 0, 'hold': 0}
    d = _log_dir()
    if d is None:
        return counts
    for r in _read_csv_rows(os.path.join(d, 'reroutes.csv')):
        try:
            if float(r.get('t') or 0) >= t0:
                trig = r.get('trigger') or 'reactive'
                counts[trig] = counts.get(trig, 0) + 1
        except ValueError:
            continue
    for r in _read_csv_rows(os.path.join(d, 'holds.csv')):
        try:
            if float(r.get('t') or 0) >= t0:
                counts['hold'] += 1
        except ValueError:
            continue
    return counts


def _flow_reroutes_since(t0, src, dst):
    d = _log_dir()
    if d is None:
        return []
    out = []
    prefix = f"h{src}→h{dst}"
    for r in _read_csv_rows(os.path.join(d, 'reroutes.csv')):
        try:
            if float(r.get('t') or 0) >= t0 and \
               (r.get('flow') or '').startswith(prefix):
                out.append(r.get('trigger'))
        except ValueError:
            continue
    return out


# ----------------------------------------------------------------------
# Host cleanup & Mininet helpers
# ----------------------------------------------------------------------

def _stop_all_traffic(net):
    for i in range(1, 15):
        h = net.get(f"h{i}")
        h.cmd('pkill -f iperf 2>/dev/null')
        h.cmd(f"pkill -f '{BURST_PATTERN}' 2>/dev/null")


def _restore_all_links(net):
    for u, v, _ in NSFNET_LINKS:
        try:
            net.configLinkStatus(f"s{u}", f"s{v}", 'up')
        except Exception:
            pass


def _scaled_proactive_steps(cap, target_bw, util_override=None):
    target_util = util_override if util_override is not None \
        else PROACTIVE_UTIL_BY_CAP.get(cap, 0.85)
    goal = max(1.0, target_util * cap - target_bw)
    total = sum(bw for bw, _ in PROACTIVE_STEPS)
    k = goal / total
    return [(round(bw * k, 1), pause) for bw, pause in PROACTIVE_STEPS]


def _fmt_path(path):
    return "->".join(f"s{n}" for n in path) if path else "none"


# ----------------------------------------------------------------------
# Scenario runners
# ----------------------------------------------------------------------

def _run_calm(net, spec):
    dur = spec.get('duration', 30)
    print(f"    calm baseline: {len(CALM_FLOWS)} light TCP flows @ 2M for {dur}s")
    for _, dst, _ in CALM_FLOWS:
        net.get(f"h{dst}").cmd(f"iperf -s -i 1 > /tmp/eval_s{dst}.log 2>&1 &")
    time.sleep(0.5)
    for src, dst, bw in CALM_FLOWS:
        net.get(f"h{src}").cmd(
            f"iperf -c {_ip(dst)} -t {dur} -b {bw}M "
            f"> /tmp/eval_c{src}_{dst}.log 2>&1 &")
    time.sleep(dur + 2)


def _run_proactive(net, spec, port=5001, hold_only_util=None, label='proactive'):
    src, dst, bw = spec['src'], spec['dst'], spec['bw']
    t0 = time.time()
    h_s, h_d = net.get(f"h{src}"), net.get(f"h{dst}")
    h_d.cmd(f"iperf -s -p {port} -i 1 > /tmp/eval_s{dst}_{port}.log 2>&1 &")
    time.sleep(0.5)
    h_s.cmd(f"iperf -c {_ip(dst)} -p {port} -t 140 -b {bw}M "
            f"> /tmp/eval_c{src}_{dst}_{port}.log 2>&1 &")
    time.sleep(SETTLE_S)

    path = detect_active_path(src, dst, dport=port)
    if path is None:
        path = _bfs_path(src, dst)
        print(f"    (fallback default path {_fmt_path(path)})")
    else:
        print(f"    detected {label} h{src}->h{dst}:{port} path {_fmt_path(path)}")

    hop = _pick_cong_hop(path)
    if hop is None:
        print("    skipping (no hop found)")
        return
    u, v = hop
    cap = LINK_CAP[(u, v)]
    print(f"    ramping s{u}->s{v} ({cap}M) via h{u}->h{v}")
    net.get(f"h{v}").cmd(f"iperf -s -p 5010 -i 1 > /tmp/eval_bg_s{v}.log 2>&1 &")
    time.sleep(0.5)

    steps = _scaled_proactive_steps(cap, bw, util_override=hold_only_util)
    bg_dur = 20 if hold_only_util is not None else 70
    for idx, (add_bw, pause) in enumerate(steps, 1):
        bg_log = f"/tmp/eval_bg_c{u}_{v}_{idx}.log"
        print(f"      step {idx}/{len(steps)}: +{add_bw}M TCP for {pause}s")
        net.get(f"h{u}").cmd(
            f"iperf -c {_ip(v)} -p 5010 -t {bg_dur} -b {add_bw}M -l 8K "
            f"> {bg_log} 2>&1 &")
        time.sleep(0.3)
        err = net.get(f"h{u}").cmd(f"grep -m1 '^ERROR:' {bg_log} 2>/dev/null").strip()
        if err:
            print(f"      WARNING: iperf failed on h{u}->h{v}: {err}")
        time.sleep(max(0.0, pause - 0.3))
        if _flow_reroutes_since(t0, src, dst):
            print(f"    reroute seen after step {idx}/{len(steps)}")
            time.sleep(4)
            return
    time.sleep(8)


def _run_video_burst(net, spec, script_path):
    src, dst, port = spec['src'], spec['dst'], spec['port']
    cap = LINK_CAP.get((src, dst), 15)
    profile = VIDEO_RAMP_BY_CAP.get(cap, VIDEO_RAMP_BY_CAP[15])
    on_s = sum(s for _, s in profile)
    total_s = VIDEO_CYCLES * (on_s + VIDEO_OFF_S) - VIDEO_OFF_S + 4
    print(f"    video burst h{src}->h{dst}:{port} (s{src}->s{dst} {cap}M) "
          f"ramp={'->'.join(str(m) for m, _ in profile)}M x {VIDEO_CYCLES} cycles")
    net.get(f"h{dst}").cmd(
        f"python3 {script_path} sink {port} > /tmp/eval_sink{port}.log 2>&1 &")
    time.sleep(0.8)
    net.get(f"h{src}").cmd(
        f"python3 {script_path} burst {_ip(dst)} {port} {VIDEO_OFF_S} "
        f"{VIDEO_CYCLES} {_profile_str(profile)} "
        f"> /tmp/eval_burst{src}_{dst}_{port}.log 2>&1 &")
    time.sleep(1.5)
    if not net.get(f"h{src}").cmd(f"pgrep -f '{BURST_PATTERN}'").strip():
        print(f"      WARNING: video burst sender NOT running — "
              f"check /tmp/eval_burst{src}_{dst}_{port}.log")
        print(net.get(f"h{src}").cmd(
            f"head -n 5 /tmp/eval_burst{src}_{dst}_{port}.log 2>/dev/null"))
    time.sleep(max(0.0, total_s - 1.5))


def _run_contrast(net, spec):
    src, dst, port, cls, bw = (
        spec['src'], spec['dst'], spec['port'], spec['cls'], spec['bw'])
    if cls == 'bulk':
        _run_proactive(net, {'src': src, 'dst': dst, 'bw': bw},
                       port=port, label='contrast-BULK')
    else:
        # Video (:5002): gentle ramp into proactive band (not >= 0.85) so
        # SERVICE_TABLE holds it instead of rerouting right away.
        _run_proactive(net, {'src': src, 'dst': dst, 'bw': bw},
                       port=port, hold_only_util=0.68,
                       label='contrast-VIDEO')


def _run_reactive(net, spec):
    src, dst, bw = spec['src'], spec['dst'], spec['bw']
    t0 = time.time()
    h_s, h_d = net.get(f"h{src}"), net.get(f"h{dst}")
    h_d.cmd(f"iperf -s -u -p 5001 -i 1 > /tmp/eval_s{dst}_u.log 2>&1 &")
    time.sleep(0.5)
    h_s.cmd(f"iperf -c {_ip(dst)} -u -p 5001 -t 80 -b {bw}M "
            f"> /tmp/eval_c{src}_{dst}_u.log 2>&1 &")
    time.sleep(SETTLE_S)

    path = detect_active_path(src, dst, dport=5001)
    if path is None:
        path = _bfs_path(src, dst)
        print(f"    (fallback default path {_fmt_path(path)})")
    else:
        print(f"    detected reactive h{src}->h{dst} path {_fmt_path(path)}")

    hop = _pick_cong_hop(path)
    if hop is None:
        return
    u, v = hop
    cap = LINK_CAP[(u, v)]
    flood_bw = round(max(1.0, REACTIVE_UTIL * cap - bw), 1)
    print(f"    UDP flood {flood_bw}M h{u}->h{v} on s{u}->s{v} ({cap}M)")
    net.get(f"h{v}").cmd(
        f"iperf -s -u -p 5011 -i 1 > /tmp/eval_bg_su{v}.log 2>&1 &")
    time.sleep(1.0)
    net.get(f"h{u}").cmd(
        f"iperf -c {_ip(v)} -u -p 5011 -t 30 -b {flood_bw}M "
        f"> /tmp/eval_bg_cu{u}_{v}.log 2>&1 &")

    deadline = time.time() + 28
    while time.time() < deadline:
        time.sleep(2)
        if _flow_reroutes_since(t0, src, dst):
            print("    reroute observed")
            time.sleep(4)
            return


def _run_degraded(net, spec):
    src, dst, bw = spec['src'], spec['dst'], spec['bw']
    h_s, h_d = net.get(f"h{src}"), net.get(f"h{dst}")
    h_d.cmd(f"iperf -s -p 5001 -i 1 > /tmp/eval_s{dst}_d.log 2>&1 &")
    time.sleep(0.5)
    total = SETTLE_S + DEGRADED_MAX_RETRIES * (DEGRADED_FLOOD_S + DEGRADED_COOLDOWN_S + 8)
    h_s.cmd(f"iperf -c {_ip(dst)} -p 5001 -t {total} -b {bw}M "
            f"> /tmp/eval_c{src}_{dst}_d.log 2>&1 &")
    time.sleep(SETTLE_S)

    for attempt in range(1, DEGRADED_MAX_RETRIES + 1):
        path = detect_active_path(src, dst, dport=5001)
        if path is None:
            path = _bfs_path(src, dst)
        hop = _pick_cong_hop(path)
        if hop is None:
            return
        u, v = hop
        cap = LINK_CAP[(u, v)]
        flood_bw = round(cap * DEGRADED_FACTOR, 1)
        net.get(f"h{v}").cmd(
            f"iperf -s -u -p 5012 -i 1 > /tmp/eval_bg_sd{v}.log 2>&1 &")
        time.sleep(0.4)
        synced = wait_stats_refresh(u)
        print(f"    attempt {attempt}/{DEGRADED_MAX_RETRIES}: "
              f"h{src}->h{dst} on {_fmt_path(path)}, oversend {flood_bw}M UDP "
              f"on s{u}->s{v} ({cap}M, synced={synced})")
        t0 = time.time()
        net.get(f"h{u}").cmd(
            f"iperf -c {_ip(v)} -u -p 5012 -t {DEGRADED_FLOOD_S} -b {flood_bw}M "
            f"> /tmp/eval_bg_cd{u}_{v}.log 2>&1 &")
        time.sleep(DEGRADED_FLOOD_S + 2)
        got = _flow_reroutes_since(t0, src, dst)
        if 'degraded' in got:
            print("    degraded reroute observed!")
            return
        if got:
            print(f"    got {','.join(dict.fromkeys(got))} (retrying if left)")
        if attempt < DEGRADED_MAX_RETRIES:
            time.sleep(DEGRADED_COOLDOWN_S)


def _run_fault(net, spec):
    src, dst, bw, default_link = (
        spec['src'], spec['dst'], spec['bw'], spec['default_link'])
    t0 = time.time()
    h_s, h_d = net.get(f"h{src}"), net.get(f"h{dst}")
    h_d.cmd(f"iperf -s -p 5001 -i 1 > /tmp/eval_s{dst}_f.log 2>&1 &")
    time.sleep(0.5)
    h_s.cmd(f"iperf -c {_ip(dst)} -p 5001 -t 65 -b {bw}M "
            f"> /tmp/eval_c{src}_{dst}_f.log 2>&1 &")
    time.sleep(SETTLE_S)

    path = detect_active_path(src, dst, dport=5001)
    hop = _pick_fault_hop(path, src, dst) if path else None
    if hop is None:
        hop = default_link
        print(f"    (fallback fault link s{hop[0]}<->s{hop[1]})")
    else:
        print(f"    detected fault h{src}->h{dst} path {_fmt_path(path)} "
              f"-> dropping s{hop[0]}<->s{hop[1]}")
    u, v = hop
    try:
        net.configLinkStatus(f"s{u}", f"s{v}", 'down')
        time.sleep(FAULT_DOWN_S)
    finally:
        net.configLinkStatus(f"s{u}", f"s{v}", 'up')
    time.sleep(FAULT_RECOVERY_S)
    got = _flow_reroutes_since(t0, src, dst)
    if got:
        print(f"    observed: {','.join(got)}")


# ----------------------------------------------------------------------
# Main Mininet driver
# ----------------------------------------------------------------------

def run_eval(net, preset='full', cooldown_s=COOLDOWN_S):
    """Run the scaled evaluation benchmark in Mininet."""
    plan = _build_plan(preset)
    script_path = _find_self_script()
    needs_burst = any(k == 'video_burst' for k, _ in plan)
    if needs_burst and script_path is None:
        print(">>> eval_traffic.py path not found — start Mininet from ~ or ~/fyp")
        return

    print(f"\n==============================================================")
    print(f"  EVAL TRAFFIC BENCHMARK  |  preset={preset}  |  cases={len(plan)}")
    print(f"  Tip: start deploy.py with RUN_LABEL=eval_<name> first")
    print(f"==============================================================\n")

    t_start = time.time()
    summary = []
    totals = {'fault': 0, 'degraded': 0, 'reactive': 0,
              'proactive': 0, 'hold': 0}

    try:
        for i, (kind, spec) in enumerate(plan, 1):
            t_case = time.time()
            print(f"[{i:02d}/{len(plan):02d}] {kind.upper()}  {spec}")
            try:
                if kind == 'calm':
                    _run_calm(net, spec)
                elif kind == 'proactive':
                    _run_proactive(net, spec)
                elif kind == 'video_burst':
                    _run_video_burst(net, spec, script_path)
                elif kind == 'contrast':
                    _run_contrast(net, spec)
                elif kind == 'reactive':
                    _run_reactive(net, spec)
                elif kind == 'degraded':
                    _run_degraded(net, spec)
                elif kind == 'fault':
                    _run_fault(net, spec)
            except Exception as e:
                print(f"    ERROR in case {i}: {e}")
            finally:
                _stop_all_traffic(net)
                if kind == 'fault':
                    _restore_all_links(net)

            delta = _decisions_since(t_case)
            for k in totals:
                totals[k] += delta.get(k, 0)
            elapsed = time.time() - t_case
            n_dec = sum(delta.values())
            n_tot = sum(totals.values())
            print(f"    -> +{n_dec} decision(s) ({delta}) in {elapsed:.0f}s  "
                  f"| running total: {n_tot}\n")
            summary.append((i, kind, elapsed, n_dec, dict(delta)))

            if i < len(plan):
                time.sleep(cooldown_s)
    finally:
        _stop_all_traffic(net)
        _restore_all_links(net)

    total_time = time.time() - t_start
    n_tot = sum(totals.values())
    print("==================== EVAL SUMMARY ====================")
    print(f"  Preset        : {preset} ({len(plan)} cases)")
    print(f"  Total time    : {total_time / 60:.1f} min")
    print(f"  Total logged  : {n_tot} decision(s)")
    print(f"    fault       : {totals['fault']}")
    print(f"    degraded    : {totals['degraded']}")
    print(f"    reactive    : {totals['reactive']}")
    print(f"    proactive   : {totals['proactive']}")
    print(f"    hold        : {totals['hold']}")
    print("  Next step     : python3 evaluate.py precision eval")
    print("======================================================\n")
    return totals


def stop_eval(net):
    """Stop all eval traffic processes and ensure all NSFNET links are UP."""
    _stop_all_traffic(net)
    _restore_all_links(net)
    print(">>> eval traffic stopped; all NSFNET links restored UP.")


# ----------------------------------------------------------------------
# Offline self-check (no Mininet / ONOS required)
# ----------------------------------------------------------------------

def self_check():
    """Verify topology, capacities, paths, backups, and SERVICE_TABLE alignment."""
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    from nsfnet import LINK_CAPACITY_MAP
    from flow_monitor import SERVICE_TABLE

    errors = []
    # 1. Verify NSFNET_LINKS matches nsfnet.py exactly
    expected = {}
    for (u_dpid, v_dpid), c in LINK_CAPACITY_MAP.items():
        u, v = int(u_dpid.split(':')[-1], 16), int(v_dpid.split(':')[-1], 16)
        expected[(min(u, v), max(u, v))] = c
    mine = {(min(u, v), max(u, v)): c for u, v, c in NSFNET_LINKS}
    if mine != expected:
        errors.append(f"NSFNET_LINKS mismatch vs nsfnet.py: {mine} != {expected}")

    # 2. Verify SERVICE_TABLE matches video/bulk contrast ports
    svc_map = {}
    for addr, proto, port, cls in SERVICE_TABLE:
        if proto == 'tcp' and port is not None:
            host = int(addr.split('/')[0].split('.')[-1])
            svc_map[(host, port)] = cls
    for s, d, p in VIDEO_BURST_CASES:
        if (s, d) not in LINK_CAP:
            errors.append(f"video_burst h{s}->h{d} is not a direct 1-hop link")
        if svc_map.get((d, p)) != 'video':
            errors.append(f"video_burst h{s}->h{d}:{p} not marked 'video' in SERVICE_TABLE")
    for s, d, p, cls, _ in BULK_CONTRAST_CASES:
        if svc_map.get((d, p)) != cls:
            errors.append(f"contrast h{s}->h{d}:{p} expected '{cls}' in SERVICE_TABLE")

    # 3. Verify every fault case's default link & backup path (using the
    # real controller's dijkstra with capacity tie-breaker)
    import torch
    from dijkstra import dijkstra
    nodes = sorted({d for e in LINK_CAPACITY_MAP for d in e})
    id_map = {d: i for i, d in enumerate(nodes)}
    id_rev = {i: d for d, i in id_map.items()}
    e_pairs = [(id_map[u], id_map[v]) for (u, v) in LINK_CAPACITY_MAP]
    ei = torch.tensor([[u for u, _ in e_pairs], [v for _, v in e_pairs]],
                      dtype=torch.long)
    unit = torch.ones(len(e_pairs))

    for s, d, _, lk in FAULT_CASES:
        p_idx, _ = dijkstra(len(nodes), ei, unit, s - 1, d - 1, id_rev)
        p = [x + 1 for x in p_idx] if p_idx else None
        if p is None:
            errors.append(f"fault h{s}->h{d}: no path")
            continue
        if lk not in LINK_CAP:
            errors.append(f"fault h{s}->h{d}: link {lk} not in NSFNET_LINKS")
        alt = _bfs_path(s, d, banned_edge=lk)
        if alt is None:
            errors.append(f"fault h{s}->h{d}: no backup when {lk} is down")
        uses = any((min(a, b), max(a, b)) == (min(lk), max(lk))
                   for a, b in zip(p, p[1:]))
        if not uses:
            errors.append(f"fault h{s}->h{d}: default path {_fmt_path(p)} skips {lk}")

    # 4. Verify all congestion / reactive / degraded / contrast pairs have paths
    for label, cases in (
        ('proactive', [(s, d) for s, d, _ in PROACTIVE_CASES]),
        ('reactive',  [(s, d) for s, d, _ in REACTIVE_CASES]),
        ('degraded',  [(s, d) for s, d, _ in DEGRADED_CASES]),
        ('contrast',  [(s, d) for s, d, _, _, _ in BULK_CONTRAST_CASES]),
    ):
        for s, d in cases:
            p = _bfs_path(s, d)
            if p is None or len(p) < 2:
                errors.append(f"{label} h{s}->h{d}: invalid path {p}")

    # 5. Regression checks for _scaled_proactive_steps() and detect_active_path()
    for cap, bw in ((10, 3.0), (10, 4.0), (15, 3.0), (20, 4.0)):
        steps = _scaled_proactive_steps(cap, bw)
        got_sum = sum(add for add, _ in steps)
        want_sum = PROACTIVE_UTIL_BY_CAP[cap] * cap - bw
        if abs(got_sum - want_sum) > 0.4:
            errors.append(
                f"_scaled_proactive_steps({cap}, {bw}) sum={got_sum:.2f} "
                f"!= expected {want_sum:.2f}")

    # Verify detect_active_path() when forward rules are on path[:-1] ONLY
    # (matching execute.py's actual rule installation behaviour)
    global _onos_get
    orig_get = _onos_get
    try:
        def _mock_flows(path_nodes, s, d):
            flows = []
            for sw in path_nodes[:-1]:
                flows.append({
                    'priority': 50000,
                    'state': 'ADDED',
                    'deviceId': f"of:{sw:016x}",
                    'life': 10,
                    'selector': {'criteria': [
                        {'type': 'IPV4_SRC', 'ip': f"{_ip(s)}/32"},
                        {'type': 'IPV4_DST', 'ip': f"{_ip(d)}/32"},
                        {'type': 'TCP_DST', 'tcpPort': 5001},
                    ]},
                })
            return {'flows': flows}

        for expected_path, dport in (([4, 9, 10, 13], 5001),
                                     ([6, 13], 5001),
                                     ([11, 12, 9], 5001)):
            s, d = expected_path[0], expected_path[-1]
            _onos_get = lambda _p, pn=expected_path, ss=s, dd=d: _mock_flows(pn, ss, dd)
            got_path = detect_active_path(s, d, dport=dport, wait=1)
            if got_path != expected_path:
                errors.append(
                    f"detect_active_path(h{s}->h{d}) returned {got_path} "
                    f"!= expected {expected_path}")
    finally:
        _onos_get = orig_get

    # 6. Summary counts per preset
    for preset in ('quick', 'part1', 'part2', 'full'):
        plan = _build_plan(preset)
        active = sum(1 for k, _ in plan if k != 'calm')
        calm = sum(1 for k, _ in plan if k == 'calm')
        print(f"  preset '{preset:<5}': {active:2d} active + {calm} calm = {len(plan)} cases")

    if errors:
        print("\nSELF-CHECK FAILED:")
        for e in errors:
            print(f"  - {e}")
        return 1
    print("\nSELF-CHECK PASSED: all paths, backups, capacities, and SERVICE_TABLE entries match.")
    return 0


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == '--check':
        sys.exit(self_check())
    elif len(sys.argv) >= 3 and sys.argv[1] == 'sink':
        sink(int(sys.argv[2]))
    elif len(sys.argv) >= 7 and sys.argv[1] == 'burst':
        burst(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]),
              int(sys.argv[5]), _parse_profile(sys.argv[6]))
    else:
        print(__doc__)
