#!/usr/bin/env python3
"""
demo_proactive.py  —  PROACTIVE REROUTE live demo helper

Drives a GRADUAL staircase ramp on s9->s10 so it rises through the
proactive band (util ~0.55-0.70) slowly enough that the controller
polls it several times while still RISING — building the duration
score so it fires PROACTIVE before crossing the reactive line (0.70).

Target flow h4->h13 (s4->s9->s10->s13) then reroutes to s4->s9->s12->s13.

HOW TO RUN (Mininet CLI, from ~/fyp) — AUTO route detection:
        mininet> py exec(open('demo_proactive.py').read()); run_demo(net)

  h4->h13 has three near-equal routes and the controller may pick any of
  them. run_demo() now ASKS ONOS which route the controller actually
  installed for h4->h13 (its priority-50000 rules), then congests THAT
  route, with the ramp scaled to that link's capacity. No need to read
  the [Plan] line and edit anything.

  Manual override (skip detection):  run_demo(net, route='s12')

  (B) If you start mininet from your own script that keeps the `net`
      object, just `from demo_proactive import run_demo` and call
      run_demo(net) before CLI(net).

WATCH the deploy terminal for:
    [Cong] ... s9->s10(p)
    [Reroute] (proactive) h4->h13 | s4->s9->s10->s13 -> s4->s9->s12->s13

TUNING (edit STEPS below):
  - shows REACTIVE instead of proactive -> rose too fast: lower the
    last step's bw (6 -> 4) and/or increase PAUSE (8 -> 12).
  - never flags at all -> VM throttling UDP: raise last step (6 -> 8).
"""

import base64
import json
import time
import urllib.request

# (label, ADDED bandwidth this step in Mbps, pause AFTER it in seconds)
# Using TCP (not UDP) for the background load — like traffic.py does in
# training. TCP RAMPS UP gradually (slow-start -> congestion-avoidance)
# instead of jumping to its rate instantly, so the link RISES through the
# proactive band (util 0.55-0.70) over several seconds. That gradual rise
# is exactly the "rising in band" state the proactive detector needs to
# OBSERVE across multiple polls — which is why training (TCP) showed many
# proactive flags while instant-on UDP kept skipping straight past the
# band into reactive/degraded. Trade-off: TCP backs off on congestion, so
# it may need a couple of tries to sustain in-band; training shows it
# works often enough.
#
# GROWING (accelerating) ramp — each step ADDS MORE than the last, so the
# util CHANGE itself increases. This deliberately drives two score factors:
#   - acceleration (0.25 weight): rewards a rising rate-of-change
#   - rate_anomaly (0.20 weight): rewards each jump being bigger than the norm
# A growing ramp makes the 4-factor score climb faster/higher than a flat
# ramp, which helps it clear the (now 0.40) congestion threshold decisively.
#
# IMPORTANT — keep the CUMULATIVE total inside the band. On a 15 Mbps link
# the proactive band is util 0.55-0.70 = ~8.2-10.5 Mbps. So the steps grow
# but the SUM stays <= ~10.5M:
#   +2 -> +2 -> +3 -> +3.5  = cumulative 2,4,7,10.5M (util 0.13,0.27,0.47,0.70)
# The last step lands at the TOP of the band (rising, accelerating) without
# crossing 0.70 into reactive/saturation. (Do NOT use e.g. +7 on the last
# step — 2+3+4+7=16M would be util>1.0 = saturation = reactive/degraded.)
STEPS = [
    ("step 1: +2M  (util ~0.13, gentle base)",                2.0, 10),
    ("step 2: +2M  (cumulative ~4M, util ~0.27, rising)",     2.0, 10),
    ("step 3: +3M  (cumulative ~7M, util ~0.47, accelerating)", 3.0, 12),
    ("step 4: +3.5M (cumulative ~10.5M, util ~0.70 IN BAND top)", 3.5, 15),
]

# ---- AUTO route detection --------------------------------------------
ONOS_FLOWS   = "http://localhost:8181/onos/v1/flows"
ONOS_AUTH    = ("onos", "rocks")
DETECT_WAIT  = 30    # seconds to wait for the controller to install h4->h13

# Each route of h4->h13: the switch that identifies it, the background
# flow that congests its key link, that link, and its capacity (Mbps,
# from the Mininet startup output: "(20.00Mbit ...) (s9, s10)" etc.)
ROUTES = {
# 'util' = how full the link WOULD get with the target still on it (see
# TARGET_UTIL below for why each route has its own value).
    's10': {'via': 10, 'bg': (9, 10), 'link': 's9->s10', 'cap': 20,
            'util': 0.80},
    's12': {'via': 12, 'bg': (9, 12), 'link': 's9->s12', 'cap': 10,
            'util': 0.90},
    's5':  {'via': 5,  'bg': (5, 6),  'link': 's5->s6',  'cap': 20,
            'util': 0.80},
}
# Ramp so the congested link WOULD end at about this utilisation if the
# controller did nothing (counting the target flow's own load).
# 0.85 nominal = ~0.93 measured (+~10% headers): the link really IS
# heading to saturation, so a proactive warning on the way up is a TRUE
# prediction (evaluate.py counts a warning correct only if the link would
# have reached 0.85). It stays below capacity (no LLDP loss / false
# Link DOWN). The old 0.75 (~0.83 measured) plateaued just under 0.85, so
# a warning there was scored a false alarm.
TARGET_UTIL  = 0.85   # default; each route's own 'util' (ROUTES) wins
#
# Per-route values: a warning only counts as CORRECT if
#     background + the moved target flow  >= 0.85   (would-be util)
# and for a CLEAN demo the background ALONE should stay below 0.85, so the
# link settles below full after the reroute (no reactive flags afterwards).
#   20 Mbps links (s10, s5): the target is only ~0.22 of the link, and
#     this link measures higher than the iperf settings (a 0.85 goal gave
#     background-alone ~0.86) -> 0.80: background ~0.79, would-be ~1.0.
#   10 Mbps link (s12): the target is ~0.44 of the link, background alone
#     stays ~0.5 anyway. This link measures ~AT the iperf settings (no
#     +10%): 0.85 gave a would-be peak of 0.849 — a hair under the line ->
#     0.90 (would-be ~0.90; with a reroute the link never gets there).
# If a [Reroute] then appears as reactive or the warning scores FALSE
# ALARM, nudge that route's 'util' up by 0.02-0.03.

TARGET_SRC   = 4     # h4
TARGET_DST   = 13    # h13  -> flow takes s4->s9->(s10 OR s12)->s13
# h4->h13 has TWO near-equal routes from s9: via s10 or via s12. Dijkstra
# picks whichever is marginally cheaper, so it VARIES run to run. The
# background flow MUST congest the link h4->h13 ACTUALLY took, or the
# reroute can't happen (you'd be congesting an empty path).
#
# Set BG_DST to match the route h4->h13 took THIS run (check the
# [Plan] h4->h13 line in the deploy terminal):
#     [Plan] h4->h13 | s4->s9->s10->s13   -> set BG_DST = 10
#     [Plan] h4->h13 | s4->s9->s12->s13   -> set BG_DST = 12
BG_SRC       = 9     # h9
BG_DST       = 10    # h10 -> congests s9->s10  (CHANGE to 12 if route via s12)
TARGET_BW    = 4     # Mbps for the target flow (TCP)
SETTLE_S     = 12    # let target flow establish before ramping
HOLD_S       = 60    # hold AFTER the ramp so the reroute + the flow on its
                     # NEW path stay observable (raise if you need more time)


def _ip(host_idx):
    # NSFNET hosts use 192.168.1.<host_idx>
    return f"192.168.1.{host_idx}"


def _switch_no(device_id):
    """'of:000000000000000a' -> 10 (Mininet dpid = switch number)."""
    try:
        return int(device_id.split(':')[-1], 16)
    except ValueError:
        return None


def detect_route(src=TARGET_SRC, dst=TARGET_DST, wait=DETECT_WAIT):
    """
    Which route did the CONTROLLER install for h<src> -> h<dst>?
    Reads ONOS flow rules with priority >= 50000 (the RL controller's
    rules) matching IPV4_SRC/IPV4_DST, collects the switches they are on,
    and returns 's10' / 's12' / 's5' (None if not found in `wait` s).
    """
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


def _scaled_steps(route):
    """Scale STEPS so the congested link ends near the route's util."""
    cap = ROUTES[route]['cap']
    target_util = ROUTES[route].get('util', TARGET_UTIL)
    goal = max(1.0, target_util * cap - TARGET_BW)   # background Mbps
    total = sum(bw for _, bw, _ in STEPS)
    k = goal / total
    out, cum = [], 0.0
    for i, (_, bw, pause) in enumerate(STEPS, 1):
        add = round(bw * k, 1)
        cum += add
        util = (cum + TARGET_BW) / cap
        out.append((f"step {i}: +{add}M (link ~{cum + TARGET_BW:.1f}/"
                    f"{cap}M, util ~{util:.2f})"
                    + ("  <- heading to saturation (if not rerouted)"
                       if i == len(STEPS) else ""),
                    add, pause))
    return out


def run_demo(net, route='auto'):
    """
    Proactive-reroute demo. route='auto' (default): start the target flow,
    ask ONOS which route the controller installed, then congest THAT
    route. Or force one: route='s10' | 's12' | 's5'.
    """
    h_target = net.get(f"h{TARGET_SRC}")
    h_tdst   = net.get(f"h{TARGET_DST}")
    h_tdst.cmd(f"iperf -s -i 1 > /tmp/iperf_s{TARGET_DST}.log 2>&1 &")

    print(f"\n===== PROACTIVE REROUTE DEMO (route={route}) =====")
    print(f">>> starting target h{TARGET_SRC}->h{TARGET_DST} @ {TARGET_BW}M")
    h_target.cmd(
        f"iperf -c {_ip(TARGET_DST)} -t 400 -b {TARGET_BW}M "
        f"> /tmp/iperf_c{TARGET_SRC}_{TARGET_DST}.log 2>&1 &")
    print(f">>> settling {SETTLE_S}s")
    time.sleep(SETTLE_S)

    if route == 'auto':
        route = detect_route()
        if route is None:
            print(">>> could not find the controller's h4->h13 rules "
                  "(is deploy.py running?). Falling back to 's10'.")
            route = 's10'
    if route not in ROUTES:
        print(f">>> unknown route '{route}' — use 's10', 's12' or 's5'")
        return

    r = ROUTES[route]
    bsrc, bdst = r['bg']
    print(f">>> congesting {r['link']} ({r['cap']} Mbps) with "
          f"h{bsrc}->h{bdst} — expect h4->h13 to reroute OFF {r['link']}")
    h_bg    = net.get(f"h{bsrc}")
    h_bgdst = net.get(f"h{bdst}")
    h_bgdst.cmd(f"iperf -s -i 1 > /tmp/iperf_s{bdst}.log 2>&1 &")

    for (label, bw, pause) in _scaled_steps(route):
        print(f">>> {label}")
        h_bg.cmd(
            f"iperf -c {_ip(bdst)} -t 250 -b {bw}M "
            f"> /tmp/iperf_c{bsrc}_{bdst}_{bw}.log 2>&1 &")
        if "IN BAND" in label:
            print(">>> WATCH NOW for a proactive reroute of h4->h13")
        time.sleep(pause)

    print(f">>> ramp done. HOLDING {HOLD_S}s — watch the flow on its NEW path.")
    time.sleep(HOLD_S)
    print("===== demo sequence complete =====\n")


def stop_demo(net):
    """Kill all iperf clients/servers started by the demo (all routes)."""
    for idx in (TARGET_SRC, TARGET_DST, 9, 10, 12, 5, 6):
        h = net.get(f"h{idx}")
        h.cmd('pkill -f iperf 2>/dev/null')
    print(">>> demo flows stopped.")


def run_demo_both(net):
    """
    Robust variant: congest BOTH of h4->h13's possible second hops
    (s9->s10 AND s9->s12) at once, so it doesn't matter which route
    Dijkstra picked — the link the flow is actually on WILL be hit, and
    the flow reroutes to the other. Use this when you don't want to
    check the [Plan] line and edit BG_DST each run.

    Note: this congests two links, so the [Cong] line will show two
    proactive edges; the reroute still moves h4->h13 off whichever one
    it was using onto the (now also rising, but cheaper-for-it) other —
    if BOTH get heavily congested the reroute may not help, so keep the
    final step moderate (edit STEPS down if it tips to reactive).
    """
    print("\n===== PROACTIVE REROUTE DEMO (congest both s10 & s12) =====")
    h_target = net.get(f"h{TARGET_SRC}")
    h_tdst   = net.get(f"h{TARGET_DST}")
    h_bg     = net.get(f"h{BG_SRC}")
    h10      = net.get("h10")
    h12      = net.get("h12")

    h_tdst.cmd(f"iperf -s -i 1 > /tmp/iperf_s{TARGET_DST}.log 2>&1 &")
    h10.cmd("iperf -s -i 1 > /tmp/iperf_s10.log 2>&1 &")
    h12.cmd("iperf -s -i 1 > /tmp/iperf_s12.log 2>&1 &")

    print(f">>> starting target h{TARGET_SRC}->h{TARGET_DST} @ {TARGET_BW}M")
    h_target.cmd(
        f"iperf -c {_ip(TARGET_DST)} -t 400 -b {TARGET_BW}M "
        f"> /tmp/iperf_c{TARGET_SRC}_{TARGET_DST}.log 2>&1 &")
    print(f">>> settling {SETTLE_S}s")
    time.sleep(SETTLE_S)

    # ramp BOTH s9->s10 and s9->s12 together, gently
    for (label, bw, pause) in STEPS:
        print(f">>> {label}  (on BOTH s9->s10 and s9->s12)")
        h_bg.cmd(f"iperf -c {_ip(10)} -t 250 -b {bw}M "
                 f"> /tmp/iperf_c9_10_{bw}.log 2>&1 &")
        h_bg.cmd(f"iperf -c {_ip(12)} -t 250 -b {bw}M "
                 f"> /tmp/iperf_c9_12_{bw}.log 2>&1 &")
        if "IN BAND" in label:
            print(">>> WATCH NOW for s9->s10(p)/s9->s12(p) + proactive reroute")
        time.sleep(pause)
    print(">>> hold — proactive reroute should have fired. Stop adding load.")
    print("===== demo sequence complete =====\n")
