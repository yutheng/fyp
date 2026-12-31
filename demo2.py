#!/usr/bin/env python3
"""
demo2_linkdown.py  —  LINK-DOWN reroute demo (FAULT trigger)

Shows the controller reroute a flow OFF a link that goes physically
down. NOTE on the label: a physically DOWN link triggers the FAULT
reason (icon 💔), NOT 'reactive'. 'reactive' is the label for a link
that is highly UTILISED (not down). So this demo produces a FAULT
reroute — the hard-guarantee case where the controller MUST move the
flow because its current path is broken.

(If you specifically want a REACTIVE reroute — high utilisation, link
still up — that is what demo_proactive.py's traffic produces when the
load is pushed past the proactive band into the reactive zone; tell me
and I can make a demo3-style 'overload fast' variant.)

WHAT IT DOES:
  - starts a flow  h4->h2 whose path is s4->s1->s2 (uses link s1<->s2)
  - brings s1<->s2 DOWN  -> controller sees is_down, FORCES a reroute
    of  h4->h2 onto s4->s1->s3->s2 (verified alternative)
  - brings it back UP so you can show recovery

RUN (from mininet CLI):
    mininet> py exec(open('./fyp/demo2_linkdown.py').read(), globals())
    mininet> py run_demo2(net)

WATCH the deploy terminal for:
    [Parser] Link DOWN: s1->s2
    [Reroute 💔] (fault)  h4->h2 | s4->s1->s2 -> s4->s1->s3->s2
    [Parser] Link UP: s1->s2
    ... and NO reroute back: s1->s2 just failed, so reliability memory
    makes it expensive; the flow stays on the healthy detour.
"""

import time

SRC      = 4      # h4
DST      = 2      # h2  -> path s4->s1->s2 (uses s1<->s2)
BW       = 4      # Mbps steady. Kept BELOW the proactive band on the 10 Mbps
                  # detour link s3->s2: at 5 Mbps iperf (~5.6 Mbps measured
                  # with overhead = 0.56 util) the rerouted flow's OWN load
                  # made s3->s2 look like rising congestion (score ~0.38-0.4).
                  # That warning also lowered s3->s2's reliability, so after
                  # recovery the flow was moved back ("proactive"). At 4 Mbps
                  # (~4.5 measured = 0.45 util, score ~0.31) the detour stays
                  # quiet, and the recently-failed s1->s2 — now penalised by
                  # reliability memory — is avoided: the flow stays on the
                  # stable detour after recovery.
DOWN_AT  = 20     # drop AFTER the flow is well-established (more polls see it active)
DOWN_FOR = 40     # hold down longer so the reroute definitely gets a poll
TOTAL    = 120    # outlast settle+down+recovery


def _ip(i):
    return f"192.168.1.{i}"


def run_demo2(net, link=('s1', 's2')):
    """Link-down (fault) reroute demo on  h4->h2 over s1<->s2."""
    a, b = link
    print(f"\n===== DEMO 2: LINK-DOWN reroute (fault) on {a}<->{b} =====")

    h_src = net.get(f"h{SRC}")
    h_dst = net.get(f"h{DST}")

    h_dst.cmd(f"iperf -s -i 1 > /tmp/iperf_s{DST}.log 2>&1 &")
    print(f">>> starting h{SRC}->h{DST} @ {BW}M (path should be s4->s1->s2)")
    h_src.cmd(
        f"iperf -c {_ip(DST)} -t {TOTAL} -b {BW}M "
        f"> /tmp/iperf_c{SRC}_{DST}.log 2>&1 &")

    print(f">>> letting it establish {DOWN_AT}s "
          f"(check [Plan]  h4->h2 = s4->s1->s2)")
    time.sleep(DOWN_AT)

    print(f">>> bringing {a}<->{b} DOWN — expect a FAULT reroute now")
    net.configLinkStatus(a, b, 'down')
    time.sleep(DOWN_FOR)

    print(f">>> bringing {a}<->{b} back UP (recovery)")
    net.configLinkStatus(a, b, 'up')

    hold = TOTAL - DOWN_AT - DOWN_FOR
    if hold > 0:
        time.sleep(hold)
    print("===== demo 2 complete =====\n")


def stop_demo2(net):
    for i in (SRC, DST):
        net.get(f"h{i}").cmd('pkill -f iperf 2>/dev/null')
    # make sure the link is left UP
    net.configLinkStatus('s1', 's2', 'up')
    print(">>> demo 2 stopped; link left UP.")
