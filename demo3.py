#!/usr/bin/env python3
"""
demo3_reactive.py  —  REACTIVE reroute demo (sudden overload)

Shows a REACTIVE reroute: a link's load JUMPS high in one step (no gradual
rise), so it is caught at the reactive stage, not proactively.

How reactive differs from proactive (safe_learning.py):
    proactive = congestion SCORE > 0.40 while util < 0.85 (a rise the
                detector sees coming)
    reactive  = util > 0.70 without a proactive score, or util >= 0.85
                (already busy / near full)
A UDP flood starts at full rate instantly (no TCP ramp), so the link
jumps straight to ~0.9: reactive.

TARGET: h11 -> h9 (UDP, TARGET_BW). It has two near-equal routes:
    via s12:  s11->s12->s9   (s11->s12 is 10 Mbps)
    via s10:  s11->s10->s9   (s11->s10 is 15 Mbps)
run_demo3() ASKS ONOS which route the controller installed, then floods
THAT route's first link with UDP, sized so the link ends at ~0.85-0.9
(including the target's own load) — near full but NOT over capacity.

WHY NOT OVER CAPACITY: a flood above the link speed (e.g. 13 Mbps on the
10 Mbps s11->s12) drops ONOS's link-discovery (LLDP) packets too, so ONOS
believes the link FAILED: false "Link DOWN" / "Link UP" flapping and
fault reroutes of the flood itself instead of a clean reactive reroute.

RUN (Mininet CLI, from your home folder):
    mininet> py exec(open('./fyp/demo3_reactive.py').read(), globals())
    mininet> py run_demo3(net)
    ...
    mininet> py stop_demo3(net)

WATCH the deploy terminal for:
    [Plan]    h11→h9 ... | s11→s12→s9
    [Reroute ⚠️] (reactive) h11→h9 ... | s11→s12→s9 → s11→s10→s9
and NO "Link DOWN" lines.

TUNING
  * shows (proactive) 🔮 instead of reactive -> raise TARGET_UTIL
    (0.82 -> 0.88) so the jump lands clearly in the reactive zone
  * "Link DOWN" still appears             -> lower TARGET_UTIL (-> 0.78)
  * shows (degraded) 🩹 instead of reactive -> the link dropped packets:
    lower TARGET_UTIL a little (0.82 -> 0.80)
"""

import base64
import json
import time
import urllib.request

TARGET_SRC = 11    # h11
TARGET_DST = 9     # h9
TARGET_BW  = 4     # Mbps, UDP (steady rate — see below)
# WHY UDP (not TCP) for the target: TCP sends in BURSTS. With the link
# already ~0.85 full, a TCP burst overflows the link's queue -> the switch
# port counts dropped packets -> parser reports loss > 1% and, with the
# sudden jump making the link unstable, labels it DEGRADED (which beats
# reactive). UDP sends at a constant rate: the same load, no burst drops,
# so the link is labelled REACTIVE as intended.
SETTLE_S   = 12    # let the target flow get installed before flooding
FLOOD_S    = 60    # how long the flood lasts
HOLD_S     = 50    # watch time after the flood starts

# Total load on the flooded link (target + flood), as a fraction of its
# capacity. Real traffic measures ~10% above the iperf setting (headers),
# so 0.82 nominal lands at ~0.9 measured: reactive, but below capacity.
TARGET_UTIL = 0.82

ONOS_FLOWS  = "http://localhost:8181/onos/v1/flows"
ONOS_AUTH   = ("onos", "rocks")
DETECT_WAIT = 30

# route name -> identifying switch, flood (src,dst) that loads its first
# link, that link, and its capacity (Mbps, from the Mininet start output)
ROUTES = {
    's12': {'via': 12, 'flood': (11, 12), 'link': 's11->s12', 'cap': 10},
    's10': {'via': 10, 'flood': (11, 10), 'link': 's11->s10', 'cap': 15},
}


def _ip(i):
    return f"192.168.1.{i}"


def _switch_no(device_id):
    try:
        return int(device_id.split(':')[-1], 16)
    except ValueError:
        return None


def detect_route(src=TARGET_SRC, dst=TARGET_DST, wait=DETECT_WAIT):
    """Which route did the CONTROLLER install for h<src> -> h<dst>?
    (its priority-50000 rules matching the two IPs)"""
    tok = base64.b64encode(f"{ONOS_AUTH[0]}:{ONOS_AUTH[1]}".encode()).decode()
    want_src, want_dst = f"{_ip(src)}/32", f"{_ip(dst)}/32"
    end = time.time() + wait
    while time.time() < end:
        try:
            req = urllib.request.Request(
                ONOS_FLOWS, headers={"Authorization": f"Basic {tok}"})
            flows = json.load(urllib.request.urlopen(req, timeout=3)
                              ).get('flows', [])
        except Exception as e:
            print(f">>> (ONOS not reachable: {e}) retrying...")
            time.sleep(2)
            continue
        # switch -> age (s) of the YOUNGEST matching rule on it. Right
        # after the controller moves a flow, the OLD route's rules stay in
        # ONOS for a few seconds (idle timeout), so both routes can appear
        # at once — pick the route whose rules are NEWEST (smallest age).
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
        found = [(age[r['via']], name) for name, r in ROUTES.items()
                 if r['via'] in age]
        if found:
            found.sort()
            name = found[0][1]
            newest = found[0][0]
            path = "->".join(f"s{n}" for n in sorted(age)
                             if age[n] <= newest + 3)
            others = [nm for _, nm in found[1:]]
            print(f">>> detected h{src}->h{dst} on switches {{{path}}} "
                  f"=> route '{name}'"
                  + (f"  (ignored older rules of {others})" if others
                     else ""))
            return name
        time.sleep(2)
    return None


def run_demo3(net, route='auto'):
    """Sudden UDP overload of the target's route -> REACTIVE reroute."""
    print("\n===== DEMO 3: REACTIVE reroute (sudden overload) =====")
    h_tgt  = net.get(f"h{TARGET_SRC}")
    h_tdst = net.get(f"h{TARGET_DST}")
    h_tdst.cmd(f"iperf -s -u -i 1 > /tmp/iperf_s{TARGET_DST}.log 2>&1 &")

    print(f">>> starting target h{TARGET_SRC}->h{TARGET_DST} "
          f"@ {TARGET_BW}M (UDP)")
    h_tgt.cmd(f"iperf -c {_ip(TARGET_DST)} -u -t {SETTLE_S + HOLD_S + 30} "
              f"-b {TARGET_BW}M > /tmp/iperf_c{TARGET_SRC}_{TARGET_DST}.log "
              f"2>&1 &")
    print(f">>> settling {SETTLE_S}s (link calm, no trend)")
    time.sleep(SETTLE_S)

    if route == 'auto':
        route = detect_route()
        if route is None:
            print(">>> could not find the controller's h11->h9 rules "
                  "(is deploy.py running?). Falling back to 's12'.")
            route = 's12'
    if route not in ROUTES:
        print(f">>> unknown route '{route}' — use 's12' or 's10'")
        return

    r = ROUTES[route]
    fsrc, fdst = r['flood']
    flood_bw = round(max(1.0, TARGET_UTIL * r['cap'] - TARGET_BW), 1)
    h_f, h_fdst = net.get(f"h{fsrc}"), net.get(f"h{fdst}")
    h_fdst.cmd(f"iperf -s -u -i 1 > /tmp/iperf_s{fdst}_udp.log 2>&1 &")
    time.sleep(1)

    total = TARGET_BW + flood_bw
    print(f">>> FLOOD: {flood_bw}M UDP h{fsrc}->h{fdst} on {r['link']} "
          f"({r['cap']} Mbps) — link jumps to ~{total:.1f}/{r['cap']} Mbps "
          f"(~{total / r['cap']:.2f} + headers), instantly")
    print(f">>> expect a REACTIVE reroute of h{TARGET_SRC}->h{TARGET_DST} "
          f"off {r['link']} (and no 'Link DOWN')")
    h_f.cmd(f"iperf -c {_ip(fdst)} -u -t {FLOOD_S} -b {flood_bw}M "
            f"> /tmp/iperf_c{fsrc}_{fdst}_flood.log 2>&1 &")

    print(f">>> HOLDING {HOLD_S}s — watch h{TARGET_SRC}->h{TARGET_DST} "
          f"reroute off the flooded link")
    time.sleep(HOLD_S)
    print("===== demo 3 complete =====\n")


def stop_demo3(net):
    for i in (TARGET_SRC, TARGET_DST, 10, 12):
        net.get(f"h{i}").cmd('pkill -f iperf 2>/dev/null')
    print(">>> demo 3 stopped.")
