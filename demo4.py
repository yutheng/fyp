#!/usr/bin/env python3
"""
demo4_degraded.py  —  DEGRADED reroute demo (lossy + unstable link)
                      v7: synced to ONOS's stats window + automatic retries

Degraded (safe_learning.py) = loss > 1% AND instability > 0.05 on a link
that is still UP. Here the loss comes from a UDP flood just ABOVE the
link's capacity (parser.py reports loss when measured throughput exceeds
capacity), the instability from the sudden jump.

WHY THE OLD VERSIONS WERE HIT-AND-MISS
  ONOS measures each link over ~5 s windows. If the flood started in the
  MIDDLE of a window, the first sample the controller saw was only partly
  flooded (e.g. 0.6-0.85, rising fast, no loss yet) -> labelled proactive
  or reactive -> h6->h8 was moved on the FIRST burst and the later bursts
  hit an empty link.

WHAT THIS VERSION DOES
  1. SYNC: before flooding, it watches ONOS's port counters for s6 and
     starts the flood the moment they refresh (a new 5 s window has just
     begun). The first sample then covers almost the whole overload, so
     loss + instability are visible at once -> degraded.
  2. RETRY: after each attempt it reads the controller's decision log
     (knowledge/decision_log/reroutes.csv) to see how h6->h8 was moved.
     If not degraded, it lets the network calm down, finds h6->h8's NEW
     route, and floods THAT link. Up to MAX_ATTEMPTS per run.

RUN (Mininet CLI, from your home folder; deploy.py running):
    mininet> py exec(open('./fyp/demo4_degraded.py').read(), globals())
    mininet> py run_demo4(net)
    mininet> py run_demo4(net, bw=22)          # other flood size (Mbps)
    ...
    mininet> py stop_demo4(net)

WATCH the deploy terminal for:
    [Reroute 🩹] (degraded) h6→h8 | s6→s5→s7→s8 → s6→s14→s11→s8
"""

import base64
import csv
import json
import os
import time
import urllib.request

TARGET_SRC   = 6     # h6
TARGET_DST   = 8     # h8
TARGET_BW    = 3     # Mbps, TCP
OVERSEND_BW  = 23    # Mbps UDP — just above the 20 Mbps link: loss, but
                     # not so much that ONOS loses its link checks (30+
                     # gave false "Link DOWN" = fault)
SETTLE_S     = 12    # let h6->h8 get installed before the first attempt
FLOOD_S      = 14    # one sustained flood per attempt
COOLDOWN_S   = 18    # between attempts: link calms, reroute cooldown ends
MAX_ATTEMPTS = 5
HOLD_S       = 20    # watch time after the result

ONOS         = "http://localhost:8181/onos/v1"
ONOS_AUTH    = ("onos", "rocks")
DETECT_WAIT  = 30
SYNC_WAIT    = 8     # max seconds to wait for a stats refresh
# where deploy.py writes its decision log (Mininet started from ~)
DECISION_LOGS = ['./fyp/knowledge/decision_log/reroutes.csv',
                 './knowledge/decision_log/reroutes.csv']

# route -> identifying switch, background flow over its FIRST link
ROUTES = {
    's3':  {'via': 3,  'bg': (6, 3),  'link': 's6->s3'},
    's5':  {'via': 5,  'bg': (6, 5),  'link': 's6->s5'},
    's14': {'via': 14, 'bg': (6, 14), 'link': 's6->s14'},
}


def _ip(i):
    return f"192.168.1.{i}"


def _get(path):
    tok = base64.b64encode(f"{ONOS_AUTH[0]}:{ONOS_AUTH[1]}".encode()).decode()
    req = urllib.request.Request(f"{ONOS}/{path}",
                                 headers={"Authorization": f"Basic {tok}"})
    return json.load(urllib.request.urlopen(req, timeout=3))


def _switch_no(device_id):
    try:
        return int(device_id.split(':')[-1], 16)
    except ValueError:
        return None


def detect_route(src=TARGET_SRC, dst=TARGET_DST, wait=DETECT_WAIT):
    """Route of h<src>->h<dst> from the controller's NEWEST rules."""
    want_src, want_dst = f"{_ip(src)}/32", f"{_ip(dst)}/32"
    end = time.time() + wait
    while time.time() < end:
        try:
            flows = _get('flows').get('flows', [])
        except Exception as e:
            print(f">>> (ONOS not reachable: {e}) retrying...")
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
            if crit.get('IPV4_SRC', {}).get('ip') == want_src and \
               crit.get('IPV4_DST', {}).get('ip') == want_dst:
                n = _switch_no(f.get('deviceId', ''))
                if n is not None:
                    life = float(f.get('life', 0) or 0)
                    age[n] = min(age.get(n, life), life)
        found = sorted((age[r['via']], name) for name, r in ROUTES.items()
                       if r['via'] in age)
        if found:
            return found[0][1]
        time.sleep(2)
    return None


def wait_stats_refresh(switch=TARGET_SRC, timeout=SYNC_WAIT):
    """Block until ONOS publishes NEW port statistics for s<switch> (a new
    ~5 s window has just started). True if a refresh was seen."""
    dev = f"of:{switch:016x}"

    def snap():
        try:
            for d in _get('statistics/delta/ports').get('statistics', []):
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


def _log_path():
    for p in DECISION_LOGS:
        if os.path.exists(p):
            return p
    return None


def reroutes_since(t0, src=TARGET_SRC, dst=TARGET_DST):
    """Triggers of h<src>->h<dst> reroutes logged after time t0."""
    p = _log_path()
    if p is None:
        return None
    out = []
    try:
        with open(p, errors='replace') as f:
            rows = csv.DictReader(f.read().replace('\0', '').splitlines())
            for r in rows:
                try:
                    if float(r.get('t') or 0) >= t0 and \
                       (r.get('flow') or '').startswith(f"h{src}→h{dst}"):
                        out.append(r.get('trigger'))
                except ValueError:
                    continue
    except OSError:
        return None
    return out


def run_demo4(net, route='auto', bw=None, attempts=MAX_ATTEMPTS):
    """Synced, retrying degraded demo. route='auto' follows h6->h8."""
    flood = OVERSEND_BW if bw is None else bw
    print("\n===== DEMO 4: DEGRADED reroute (synced + retries) =====")
    h_tgt, h_tdst = net.get(f"h{TARGET_SRC}"), net.get(f"h{TARGET_DST}")
    h_tdst.cmd(f"iperf -s -i 1 > /tmp/iperf_s{TARGET_DST}.log 2>&1 &")
    total = SETTLE_S + attempts * (FLOOD_S + COOLDOWN_S + 10) + HOLD_S
    print(f">>> starting target h{TARGET_SRC}->h{TARGET_DST} @ "
          f"{TARGET_BW}M (TCP)")
    h_tgt.cmd(f"iperf -c {_ip(TARGET_DST)} -t {total} -b {TARGET_BW}M "
              f"> /tmp/iperf_c{TARGET_SRC}_{TARGET_DST}.log 2>&1 &")
    print(f">>> settling {SETTLE_S}s")
    time.sleep(SETTLE_S)
    if _log_path() is None:
        print(">>> ⚠️  decision log not found — can't check results, so "
              "every attempt will run (watch the deploy terminal)")

    for n in range(1, attempts + 1):
        r_name = route if route != 'auto' else detect_route()
        if r_name not in ROUTES:
            print(">>> could not find h6->h8's route (is deploy.py "
                  "running?) — using 's5'")
            r_name = 's5'
        r = ROUTES[r_name]
        bsrc, bdst = r['bg']
        h_bg, h_bgdst = net.get(f"h{bsrc}"), net.get(f"h{bdst}")
        h_bgdst.cmd(f"iperf -s -u -i 1 > /tmp/iperf_s{bdst}_udp.log 2>&1 &")

        print(f"\n>>> ATTEMPT {n}/{attempts}: h6->h8 is on route "
              f"'{r_name}' — flooding {r['link']} with {flood}M UDP")
        synced = wait_stats_refresh()
        print(">>> " + ("ONOS stats just refreshed — flooding NOW, at the "
                        "start of a 5 s window" if synced else
                        "(couldn't see a stats refresh — flooding anyway)"))
        t0 = time.time()
        h_bg.cmd(f"iperf -c {_ip(bdst)} -u -t {FLOOD_S} -b {flood}M "
                 f"> /tmp/iperf_c{bsrc}_{bdst}_flood.log 2>&1 &")
        time.sleep(FLOOD_S + 1)

        got = reroutes_since(t0)
        if got is None:
            print(f">>> attempt {n} done (no decision log to check)")
        elif 'degraded' in got:
            print(f">>> ✅ DEGRADED reroute of h6->h8 on attempt {n}!")
            print(f">>> holding {HOLD_S}s")
            time.sleep(HOLD_S)
            print("===== demo 4 complete =====\n")
            return True
        elif got:
            print(f">>> attempt {n}: h6->h8 was moved as "
                  f"{', '.join(dict.fromkeys(got))} (not degraded)")
        else:
            print(f">>> attempt {n}: h6->h8 was not moved")
        if n < attempts:
            print(f">>> letting the network calm down {COOLDOWN_S}s, then "
                  f"trying again on h6->h8's current route")
            time.sleep(COOLDOWN_S)

    print(f"\n>>> no degraded reroute in {attempts} attempts — try again, "
          f"or a slightly different size: py run_demo4(net, bw=22)")
    print("===== demo 4 complete =====\n")
    return False


def stop_demo4(net):
    for i in (TARGET_SRC, TARGET_DST, 3, 5, 14):
        net.get(f"h{i}").cmd('pkill -f iperf 2>/dev/null')
    print(">>> demo 4 stopped.")
