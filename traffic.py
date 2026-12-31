# traffic.py
#
# Generates CONCURRENT multi-flow traffic so the RL sees realistic
# network states with several active links at once.
#
# TUNING NOTE (important):
# Two iterations ago the rates were too LOW (links never crossed the 0.7
# congestion threshold; nothing congested). The next iteration over-shot:
# rates of 12-18 Mbps on 10-20 Mbps links, PLUS link flapping during the
# already-saturated scenarios, made TCP collapse — flows stalled to
# 0 Mbit/s and threw catch-up bursts, so throughput was noise.
#
# This version aims for the MIDDLE: links that sit busy (~70-95%) and
# STAY there steadily, so congestion is real but flows don't die.
#   - congestion-scenario rates dropped to ~9-12 Mbps
#   - flapping moved to its OWN light-traffic scenario (instability tested
#     in isolation, not on top of collapse)
#   - the single clean failure (scenario 4) kept, at moderate load
# Still TCP so each flow has one clean client log for ground-truth tp.

import time
import random


class TrafficGenerator:
    def __init__(self, net):
        self.net      = net
        self.servers  = {}
        self._running = True

    # ------------------------------------------------------------------
    # iperf helpers
    # ------------------------------------------------------------------

    def _start_server(self, host_idx):
        if host_idx in self.servers:
            return
        host = self.net.get(f'h{host_idx}')
        host.popen(
            f'iperf -s -i 1 '
            f'> /tmp/iperf_s{host_idx}.log 2>&1'
        )
        self.servers[host_idx] = True
        print(f"[Traffic] Server on h{host_idx}")
        time.sleep(0.3)

    def _start_flow(self, src_idx, dst_idx, bw_mbps, duration):
        self._start_server(dst_idx)
        src    = self.net.get(f'h{src_idx}')
        dst_ip = f'192.168.1.{dst_idx}'
        src.cmd(
            f'iperf -c {dst_ip} -b {bw_mbps}M '
            f'-t {duration} -i 1 '
            f'> /tmp/iperf_c{src_idx}_{dst_idx}.log 2>&1 &'
        )
        print(f"[Traffic]   h{src_idx}→h{dst_idx} "
              f"@ {bw_mbps}Mbps for {duration}s")

    def _stop_clients(self):
        for i in range(1, 15):
            host = self.net.get(f'h{i}')
            host.cmd('pkill -f "iperf -c" 2>/dev/null')

    def _stop_all(self):
        self._stop_clients()
        for i in range(1, 15):
            host = self.net.get(f'h{i}')
            host.cmd('pkill -f "iperf" 2>/dev/null')
        self.servers.clear()
        self._running = False

    # ------------------------------------------------------------------
    # Scenarios
    # ------------------------------------------------------------------

    def _scenario_normal_mix(self, duration=60):
        """5 light flows, well below capacity — stays uncongested
        (contrast case so the reward sees healthy links). Rates kept LOW
        so this is a genuine 'calm baseline' — no link should flag."""
        print("\n[Traffic] ═══ Scenario 1: Normal mixed traffic ═══")
        flows = [
            (2,  1,  3),    # lowered (was 5)
            (4,  5,  3),    # lowered (was 6)
            (6,  9,  4),
            (1,  14, 4),
            (7,  11, 4),
        ]
        for src, dst, bw in flows:
            self._start_flow(src, dst, bw, duration)
        time.sleep(duration + 2)
        self._stop_clients()

    def _scenario_concurrent_congestion(self, duration=60):
        """2 flows sharing the SAME corridor (s3→s6) so they create a
        single coherent bottleneck — a clean congestion test. Removed the
        unrelated h4→h5 flow (it was on a different link, doing nothing for
        this scenario). Both flows head east through s3→s6, so that shared
        link fills; rates kept moderate so it congests without saturating
        into VM resets.

        NOTE: if BOTH flows reroute the instant the shared link flags, that
        is the 'thundering herd' the controller-side wait-and-see logic is
        meant to damp — that is a routing-logic concern, handled separately
        from this traffic scenario."""
        print("\n[Traffic] ═══ Scenario 2: Concurrent congestion "
              "(shared s3→s6 corridor) ═══")
        flows = [
            (1,  14, 6),    # h1→h14 via s1→s3→s6→s14
            (2,  13, 6),    # h2→h13 via s2→s3→s6→s13  (shares s3→s6)
        ]
        for src, dst, bw in flows:
            self._start_flow(src, dst, bw, duration)
        time.sleep(duration + 2)
        self._stop_clients()

    def _scenario_burst_overload(self, spike_bw=12, spikes=3,
                                 spike_s=12, gap_s=10):
        """Repeated SPIKES on ONE link (s8→s11) — observe how the score
        and reliability respond to repeated bursts on the same link.

        Previously this fired 4 flows at different destinations at once
        (many links, hard to read). Per design, it now hits a SINGLE link
        and spikes it `spikes` times: each spike drives s8→s11 hard for a
        few seconds, then backs off, then spikes again. This lets you watch
        on ONE link: (a) the congestion score rise on each spike, and (b)
        the reliability memory react to the repeated stress (watch
        [Reliability-DBG]). h8→h11 is forced directly over s8→s11."""
        print("\n[Traffic] ═══ Scenario 3: Repeated SPIKES on s8→s11 "
              f"({spikes}× burst) ═══")
        self._start_server(11)
        for i in range(spikes):
            if not self._running:
                break
            print(f"[Traffic]   spike {i+1}/{spikes}: h8→h11 @ "
                  f"{spike_bw}Mbps for {spike_s}s (burst on s8→s11)")
            self._start_flow(8, 11, spike_bw, spike_s)
            time.sleep(spike_s)
            if not self._running:
                break
            print(f"[Traffic]   ... back off {gap_s}s (link recovers, "
                  f"then spikes again)")
            self._stop_clients()
            time.sleep(gap_s)
        self._stop_clients()

    def _scenario_link_failure(self, duration=80):
        """Steady traffic + ONE clean down/up of s8↔s11, held DOWN long
        enough (30s) that several controller episodes observe is_down=1 and
        fire a FAULT reroute, then observe recovery on the way back up.

        h2→h11 is the key flow: its shortest path is s2→s8→s11, so it USES
        the failed link — when s8↔s11 drops there is an active flow on it to
        reroute (to s2→s3→s6→s14→s11). (A fault on an UNUSED link reroutes
        nothing and looks like 'no reaction', which is why the flow must
        cross the failed link.) Verified: h2→h11 has a valid alternative
        when s8↔s11 is down. Removed the old unrelated h4→h5 / h3→h10
        flows — they did not touch the failed link."""
        print("\n[Traffic] ═══ Scenario 4: Link failure mid-flow "
              "(s8↔s11) ═══")
        flows = [
            (2,  11, 8),    # h2→h11 uses s8→s11 directly — the link we fail
            (1,  14, 5),    # light background elsewhere
        ]
        for src, dst, bw in flows:
            self._start_flow(src, dst, bw, duration)

        time.sleep(20)
        print("[Traffic] >>> Bringing s8↔s11 DOWN (held 30s)")
        self.net.configLinkStatus('s8', 's11', 'down')
        time.sleep(30)   # long enough for episodes to sample is_down
        print("[Traffic] >>> Bringing s8↔s11 UP")
        self.net.configLinkStatus('s8', 's11', 'up')

        time.sleep(duration - 50 + 2)
        self._stop_clients()

    def _scenario_random_diverse(self, duration=90):
        """6 random flows at moderate rates for graph diversity."""
        print("\n[Traffic] ═══ Scenario 5: Random diverse flows ═══")
        random.seed(42)
        pairs = []
        while len(pairs) < 6:
            src = random.randint(1, 14)
            dst = random.randint(1, 14)
            if src == dst or (src, dst) in pairs:
                continue
            pairs.append((src, dst))
        rates = [5, 5, 6, 5, 5, 6]
        for (src, dst), bw in zip(pairs, rates):
            self._start_flow(src, dst, bw, duration)
        time.sleep(duration + 2)
        self._stop_clients()

    def _scenario_link_flapping(self, duration=80,
                                flap_link=('s6', 's13'),
                                flap_cycles=3,
                                up_s=6, down_s=4):
        """
        Repeated link FLAPPING on s6↔s13, on an otherwise LIGHT network —
        exercises the reliability memory (an UNSTABLE link should accrue a
        reliability penalty and be avoided).

        Background is LIGHT so instability is tested IN ISOLATION (not
        tangled with heavy congestion). At least one flow (h6→h13, direct
        over s6→s13, and h3→h13) crosses the flapping link, so the churn
        actually affects live traffic.

        How it exercises the signal: each down/up cycle marks s6↔s13 as a
        fault while down; KnowledgeBase.update_reliability demerits it each
        time, so its reliability drops and get_reliability_penalty raises
        its cost — routing then avoids it. Watch [Reliability-DBG] for
        s6→s13 / s13→s6 reliability falling across the cycles.

        CAVEAT for the report: Mininet's configLinkStatus 'down' is a clean
        admin down, so this trains reaction to repeated up/down CHURN, not
        a physically degrading cable.
        """
        a, b = flap_link
        print("\n[Traffic] ═══ Scenario 6: "
              f"Link FLAPPING on {a}↔{b} (light bg) ═══")

        # LIGHT background, with flows crossing the flap link s6↔s13
        flows = [
            (6,  13, 5),    # h6→h13 — direct over s6→s13 (the flap link)
            (3,  13, 4),    # h3→h13 — also crosses s6→s13
        ]
        for src, dst, bw in flows:
            self._start_flow(src, dst, bw, duration)

        time.sleep(8)   # let traffic establish

        for c in range(flap_cycles):
            if not self._running:
                break
            print(f"[Traffic] >>> FLAP {c+1}/{flap_cycles} {a}↔{b} DOWN")
            self.net.configLinkStatus(a, b, 'down')
            time.sleep(down_s)
            if not self._running:
                break
            print(f"[Traffic] >>> FLAP {c+1}/{flap_cycles} {a}↔{b} UP")
            self.net.configLinkStatus(a, b, 'up')
            time.sleep(up_s)

        self.net.configLinkStatus(a, b, 'up')   # leave it UP
        remaining = duration - 8 - flap_cycles * (up_s + down_s)
        if remaining > 0:
            time.sleep(remaining + 2)
        self._stop_clients()

    def _scenario_gradual_ramp(self, step_gap=15):
        """
        Scenario 7 (REMADE) — PATH-DIVERSE proactive reroute on h1→h10.

        The old version ramped many flows to s14 on a chokepoint corridor,
        so it only ever showed DETECTION (the corridor had no alternative).
        Remade as a clean REROUTE demo using a genuinely path-diverse pair:

            h1→h10 route A: s1→s4→s9→s10        (via the west/s4 side)
            h1→h10 route B: s1→s2→s8→s11→s10    (via the north/s8 side)

        The two routes are edge-disjoint and differ at the FIRST hop
        (s1→s4 vs s1→s2). We send h1→h10 (which takes route A's s1→s4) and
        then gradually pile background load onto s4→s5 / the s4 region so
        the s1→s4 / s4→s9 corridor congests. As its cost rises, route B
        becomes cheaper and h1→h10 should REROUTE onto it — a visible
        proactive/cost-driven reroute that actually changes the path.

        Watch the [Plan] h1→h10 line: it should start on s1→s4→s9→s10 and
        switch to s1→s2→s8→s11→s10 once the s4 corridor is congested. (If
        on your run h1→h10 starts on route B instead, congest the s2/s8
        side instead — check the [Plan] line.)
        """
        print("\n[Traffic] ═══ Scenario 7: PATH-DIVERSE reroute "
              "(h1→h10, gradual) ═══")
        self._start_server(10)
        # target flow — takes route A (s1→s4→s9→s10) by default
        print("[Traffic]   target: h1→h10 @ 3Mbps (watch [Plan] for route)")
        self._start_flow(1, 10, 3, 200)
        time.sleep(4)
        # gradually congest route A's s4 corridor with rising background
        # on s4→s9 (via h4→h9) so route A becomes expensive and B wins
        n_steps = 5
        for i in range(n_steps):
            if not self._running:
                break
            agg = 2.0 * (i + 1)
            print(f"[Traffic]   ramp {i+1}/{n_steps}: +h4→h9 @ 2Mbps "
                  f"(s4 corridor load ≈ {agg:.0f}Mbps, rising -> route A "
                  f"gets expensive)")
            self._start_flow(4, 9, 2.0, step_gap * (n_steps - i) + 60)
            time.sleep(step_gap)
        time.sleep(30)   # hold so the reroute outcome is observable
        self._stop_clients()

    def _scenario_normal_rise(self, dst=13, src=2,
                              levels=(3, 4, 5, 5, 4),
                              step_gap=12):
        """
        Scenario A — NORMAL rising load that should NOT trigger proactive.

        Load on the s2→...→s13 corridor rises GENTLY and then PLATEAUS /
        eases off, staying within a normal range (util ~0.3-0.5). It
        never accelerates toward saturation. This is ordinary traffic
        variation, not oncoming congestion.

        CORRECT behaviour: proactive should NOT fire here. A reroute on
        this would be a FALSE ALARM — disrupting traffic that was never
        going to congest. Pair this with Scenario C (targeted ramp on
        s8→s11) to show the detector distinguishes 'normal rise
        that's fine' from 'genuine oncoming congestion'.

        It steps the SAME flow's rate up and back down gradually so the
        4-factor score sees a mild, decelerating rise — acceleration and
        deviation stay low, so congestion_score should stay under the
        proactive threshold.
        """
        print("\n[Traffic] ═══ Scenario A: "
              f"NORMAL rise on s{src}→s{dst} (should NOT trigger) ═══")
        self._start_server(dst)
        total = len(levels) * step_gap + 10
        for i, bw in enumerate(levels):
            if not self._running:
                break
            print(f"[Traffic]   level {i+1}/{len(levels)}: "
                  f"h{src}→h{dst} @ {bw}Mbps (gentle, within normal)")
            # restart the flow at the new rate (one flow, changing rate)
            self.net.get(f'h{src}').cmd('pkill -f "iperf -c" 2>/dev/null')
            self._start_flow(src, dst, bw, step_gap + 5)
            time.sleep(step_gap)
        time.sleep(8)
        self._stop_clients()

    def _scenario_corridor_ramp(self, step_gap=15):
        """
        Scenario C — TARGETED proactive demo on a NAMED link: s8→s11.

        Every flow originates at h8 (or h7), and s8 (node 7) connects
        ONLY to s2, s7, and s11. So any traffic from h8 heading toward
        the eastern cluster (s11 / s12 / s14) is FORCED to exit s8 via
        the single eastward link s8→s11 — there is no alternative first
        hop. This removes the routing ambiguity of the earlier version
        (where indirect pairs like h1→h11 could be routed around s8→s11
        entirely): here the load lands on s8→s11 by construction, every
        time, so the link's utilisation climbs PREDICTABLY and you can
        watch it by name in the [Cong] log.

        Why s8→s11:
          - it is the SOLE eastward exit from s8, so h8→east is forced
            over it (guaranteed load, no routing escape);
          - it is only 15 Mbps, so small 3 Mbps steps lift util ~0.2
            each, climbing 0.2 → 0.4 → 0.6 → 0.8 gradually THROUGH the
            proactive zone instead of leaping past it;
          - the DESTINATIONS still have alternative inbound routes
            (s11/s12/s14 are reachable via the southern s9→s10 path and
            via s6→s14), so when proactive fires the controller can move
            a flow OFF s8→s11 onto another path and you SEE the save.

        Forced flows (each MUST cross s8→s11):
            h8→h11 : s8→s11                 (direct, 1 hop)
            h8→h12 : s8→s11→s12
            h7→h11 : s7→s8→s11
            h8→h14 : s8→s11→s14

        Added one at a time, ~15s apart (slow enough for the controller's
        ~4-5s sampling to watch s8→s11 climb between steps). Expected: as
        the 2nd→3rd flow lands, s8→s11 utilisation crosses ~0.55, the
        4-factor score trips while util is still below the 0.7 reactive
        line, and you see

            [Cong] ... s8→s11(p)        <- proactive flag on the NAMED link
            [Reroute 🔮] ... → ...alt path...   <- the save

        and s8→s11 then does NOT reach full saturation. That is the
        clean, nameable proactive demonstration.
        """
        print("\n[Traffic] ═══ Scenario C: "
              "TARGETED ramp on link s8→s11 (proactive demo) ═══")
        # (src_host, dst_host, bw) — every flow is FORCED over s8→s11
        # because s8's only eastward neighbour is s11.
        #
        # Sizing matters for PROACTIVE (vs reactive): the link is 15 Mbps.
        # We use 4 Mbps steps so cumulative load climbs
        #   1 flow  ~4/15  = 0.27   (calm)
        #   2 flows ~8/15  = 0.53   (rising — entering proactive band)
        #   3 flows ~12/15 = 0.80   (high — but proactive should already
        #                            have fired at the 2-flow stage)
        # The KEY change from the 3 Mbps version: every flow runs LONG
        # enough that they all overlap, so the link HOLDS at ~0.5-0.6 for
        # several controller samples instead of briefly touching it and
        # expiring. Proactive needs the link to SIT in the rising band
        # long enough for the 4-factor score to build and cross threshold
        # BEFORE util reaches the 0.7 reactive line. Short flows (the old
        # version) let util spike past 0.7 between samples -> reactive.
        ramp = [
            (8,  11, 3),   # h8→h11  s8→s11 (direct)      ~3 Mbps  0.20
            (8,  12, 3),   # h8→h12  s8→s11→s12  cumulative ~6 Mbps 0.40
            (7,  11, 3),   # h7→h11  s7→s8→s11   cumulative ~9 Mbps 0.60
        ]
        # 3 flows × 3 Mbps = ~9 Mbps cumulative on the 15 Mbps s8→s11 link
        # ≈ 0.60 util — inside the proactive band (0.55-0.70). The earlier
        # 3×4=12 Mbps version hit ~0.80 util (past the 0.70 reactive line),
        # so it overshot into reactive. 3 Mbps each holds it in-band so
        # duration_score accumulates while staying proactive.
        # start servers for the distinct destinations
        for dst in {d for _, d, _ in ramp}:
            self._start_server(dst)

        # all flows long enough to stay concurrent through the whole ramp
        # + a long hold, so the link sits in the proactive band and the
        # detector has many samples to catch the climb.
        total_window = len(ramp) * step_gap + 60
        for i, (src, dst, bw) in enumerate(ramp):
            if not self._running:
                break
            dur = total_window - i * step_gap   # later flows still long
            print(f"[Traffic]   step {i+1}/{len(ramp)}: "
                  f"h{src}→h{dst} @ {bw}Mbps "
                  f"(forced over s8→s11, util rising & HELD)")
            self._start_flow(src, dst, bw, dur)
            # let the controller take several samples of s8→s11 climbing
            time.sleep(step_gap)

        # long hold at peak so the proactive reroute outcome is clearly
        # observable (link sits in the band, score builds, 🔮 fires)
        time.sleep(45)
        self._stop_clients()

    def _scenario_accel_ramp(self, base_gap=16):
        """
        Scenario E — ACCELERATION-driven proactive demo on s6→s13.

        Moved off s8→s11 (which C already demos) to s6→s13 for topology
        coverage — a different region (central-east). s6→s13 is a 15 Mbps
        link, so the proactive band is the same ≈ 8.2–10.5 Mbps (util
        0.55–0.70): duration_score gates at 0.55, reactive trips at 0.70.

        Targets Factor 2 (acceleration, weight 0.25): increments GROW so
        the util change itself increases. Levels 2 → 4 → 6 → 9 Mbps gives
        positive acceleration into the band; peak 9 Mbps ≈ 0.60 util stays
        inside 0.55–0.70 so duration_score accumulates while remaining
        proactive. h6→h13 is forced over s6→s13 (direct, 1 hop).
        """
        print("\n[Traffic] ═══ Scenario E: "
              "ACCELERATING ramp on s6→s13 (proactive demo) ═══")
        self._start_server(13)
        levels = [2, 4, 6, 9]            # peak 9 Mbps ≈ 0.60 util (in band)
        total  = len(levels) * base_gap + 50
        for i, bw in enumerate(levels):
            if not self._running:
                break
            dur = total - i * base_gap
            print(f"[Traffic]   level {i+1}/{len(levels)}: "
                  f"h6→h13 @ {bw}Mbps (acceleration rising, into band)")
            self._start_flow(6, 13, bw, dur)
            time.sleep(base_gap)
        time.sleep(45)
        self._stop_clients()

    def _scenario_quiet_then_rise(self, quiet_s=40, step_gap=4):
        """
        Scenario F — PATH-DIVERSE PROACTIVE reroute demo (h1→h7),
        ORGANIC-GROWTH congestion.

        NOTE on the name: still called `_scenario_quiet_then_rise` (its
        original label) so the run-list reference keeps working, but its
        BEHAVIOUR is the path-diverse organic-growth reroute below.

        WHY ORGANIC GROWTH (the realism point): real congestion does not
        jump in big steps and then sit flat — it builds as MORE FLOWS
        ARRIVE over time, so the link's utilisation climbs CONTINUOUSLY
        (and a little noisily) upward. The proactive score's dominant
        factor, duration_score, only accumulates while util > 0.55 AND
        RISING — which is correct (a link that has plateaued is stable,
        not an emergency, so it should NOT keep being flagged). A big-step-
        then-hold ramp fails this: it plateaus (rising=False) so the score
        freezes. So here we emulate real growth: many SMALL flows over the
        same link (h2→h8, all forced across s2→s8) started a few seconds
        apart, so the AGGREGATE on s2→s8 rises smoothly and continuously
        through the proactive band over several consecutive samples —
        keeping 'rising' True so duration_score builds and proactive fires
        BEFORE util crosses 0.70.

        s2→s8 is 15 Mbps (band: util 0.55 = 8.2 Mbps, 0.70 = 10.5 Mbps).
        We add ~1.2 Mbps every ~step_gap seconds, so the link climbs
        ~0 → 9-10 Mbps gradually (util 0 → ~0.63), passing UP through the
        band over many rising samples. step_gap is small (~4s, ~2 polls)
        so each poll sees a higher value (rising=True).

        Sequence:
          1. Start target flow h1→h7 (modest, steady). WATCH the first
             [Plan] h1→h7 line to see which route Dijkstra chose.
          2. Organically grow load on Route A's link s2→s8 (many small
             h2→h8 flows arriving over time) — continuous rise through band.
          3. h1→h7 should reroute proactively to Route B:
                 [Reroute 🔮] h1→h7 | s1→s2→s8→s7 → s1→s4→s5→s7

        ROUTE-SELECTION NOTE: we cannot know in advance which route
        Dijkstra picks. This congests Route A (s2→s8). If h1→h7 STARTED on
        Route B, congesting A won't move it — not a failure, just already
        on the clean route. If so, change the background flows below from
        h2→h8 (s2→s8) to h4→h5 (s4→s5) and rerun. Congest whichever route
        the [Plan] line shows.
        """
        print("\n[Traffic] ═══ Scenario F: "
              "PATH-DIVERSE PROACTIVE reroute (h1→h7, organic growth) ═══")
        self._start_server(7)
        # 1. target flow we want to watch reroute (steady, modest)
        print("[Traffic]   target flow: h1→h7 @ 3Mbps "
              "(watch which route it takes in [Plan])")
        self._start_flow(1, 7, 3, 200)
        time.sleep(step_gap)

        # 2. ORGANIC GROWTH on Route B's link s4→s5 (via h4→h5).
        #    CRITICAL sizing note: the target flow h1→h7 ALSO crosses
        #    s4→s5 (its path is s1→s4→s5→s7), and TCP ACK/reverse traffic
        #    adds ~30% more. So the TOTAL load on s4→s5 is
        #    (background + h1→h7 + ACKs), not just the background. To land
        #    the link in the proactive band (util ~0.55-0.70 on the 20 Mbps
        #    link = 11-14 Mbps) and NOT saturate it to 1.0 (which would
        #    cause loss -> DEGRADED, pre-empting proactive), the background
        #    must stay light: ~6 Mbps total. With h1→h7 (~3) + ACK overhead
        #    that brings s4→s5 to ~0.59 util — in band, holding, so the
        #    proactive score crosses threshold while util is still moderate
        #    and proactive fires BEFORE the link saturates/degrades.
        #    (The earlier 12.8 Mbps background drove s4→s5 to util 1.0 in a
        #    few samples — it saturated and went DEGRADED before the
        #    EWMA-smoothed proactive score could cross. Hence the lighter,
        #    gentler ramp here.)
        self._start_server(5)
        n_flows   = 6          # successive small flows
        per_flow  = 1.0        # Mbps each -> ~6 Mbps background aggregate
        cap_s4s5  = 20.0
        for i in range(n_flows):
            if not self._running:
                break
            agg = per_flow * (i + 1)
            print(f"[Traffic]   organic growth on s4→s5 (Route B): "
                  f"+1 flow (h4→h5 @ {per_flow}Mbps), "
                  f"bg aggregate ≈ {agg:.1f}Mbps "
                  f"(+h1→h7 +ACKs -> s4→s5 climbing into band)")
            # each flow long enough to persist through the rest of the ramp
            self._start_flow(4, 5, per_flow,
                             step_gap * (n_flows - i) + 90)
            time.sleep(step_gap)

        # 3. hold at the top so the proactive reroute of h1→h7 is clearly
        #    observable, then stop. (Aggregate ~9.6 Mbps, util ~0.64 —
        #    in band, under the 0.70 reactive line.)
        time.sleep(50)
        self._stop_clients()

    def _scenario_steady_then_jump(self, steady_s=45, step_gap=10):
        """
        Scenario G — RATE-ANOMALY-driven proactive demo on s8→s11.

        Targets Factor 4 (rate_anomaly, weight 0.20): current util-change
        relative to the link's TYPICAL change. We first establish a
        "normal" of small, steady changes, then introduce one change much
        larger than that norm — which reads as anomalous.

        Shape: several tiny steps (2 → 2.5 → 3 Mbps, small even changes)
        to build a low average-change baseline, then a single LARGER jump
        (3 → 6 Mbps). Because the link's typical change has been ~0.5
        Mbps, a sudden 3 Mbps jump is a big rate anomaly, lifting the
        score. The final ~6 Mbps ≈ 0.40 util stays under the reactive
        line, so it trips proactive. Demonstrates sensitivity to UNUSUAL
        change, not just level or trend.
        """
        print("\n[Traffic] ═══ Scenario G: "
              "STEADY-then-JUMP on s2→s8 (proactive demo) ═══")
        self._start_server(8)
        # establish a low, steady rate-of-change baseline (small even
        # steps). Kept modest so the jump is clearly anomalous; these sit
        # below the 0.55 gate so the score stays quiet until the jump.
        # Moved off s8→s11 (C's link) to s2→s8 — a different region (north)
        # for topology coverage. s2→s8 is 15 Mbps, same band logic.
        for i, bw in enumerate([3.0, 3.5, 4.0]):
            if not self._running:
                break
            print(f"[Traffic]   steady {i+1}/3: h2→h8 @ {bw}Mbps "
                  f"(small even changes -> low normal)")
            self._start_flow(2, 8, bw, steady_s + 60 - i * step_gap)
            time.sleep(step_gap)
        time.sleep(steady_s - 3 * step_gap if steady_s > 3 * step_gap
                   else 5)
        # the anomaly: one jump much larger than the established norm,
        # landing INSIDE the proactive band (10 Mbps ≈ 0.67 util on the
        # 15 Mbps link — big rate anomaly AND duration_score now builds,
        # still under the 0.70 reactive line).
        print("[Traffic]   JUMP: h2→h8 @ 10Mbps "
              "(large change vs the small-change norm -> anomaly, into band)")
        self._start_flow(2, 8, 10, 45)
        time.sleep(45)
        self._stop_clients()

    def _scenario_multi_region_congestion(self, step_gap=14):
        """DENSE multi-region congestion — for RICH per-edge learning.

        Most scenarios congest only ONE link, so each training step has
        very few congested edges and often no clean congested-vs-healthy
        contrast (sparse signal -> noisy/`nan` [RL-learn], slow learning).
        This scenario congests SEVERAL links in DIFFERENT parts of the
        topology at once, each via a flow that HAS path diversity (so the
        agent's learned cost can actually trigger reroutes, and there are
        many congested edges alongside many healthy ones every step).

        Targets (spread across west / north / east), each rising into the
        proactive band, using multi-hop flows with alternative routes:
          - h1→h14 over s1→s3→s6→s14   (congests the s3→s6 / s6→s14 west
                                         corridor; alt via s1→s2→s8→s11→s14)
          - h2→h13 over s2→s3→s6→s13   (congests s3→s6 region; alt via
                                         s2→s8→s11→s12→s13)
          - h9→h12 over s9→s10→s11→s12 (congests the east s10→s11/s11→s12;
                                         alt via s9→s12 direct)
        Rates kept in the busy-but-not-saturating range so links sit in the
        proactive band (rising) rather than slamming to 1.0 (which would
        cause degraded/resets and drown the proactive signal).
        """
        print("\n[Traffic] ═══ Scenario M: MULTI-REGION congestion "
              "(dense proactive learning) ═══")
        # (src, dst, per-step bw) — three separated corridors
        corridors = [
            (1, 14, 2.0),   # west corridor toward s14
            (2, 13, 2.0),   # west-central toward s13
            (9, 12, 2.0),   # east region
        ]
        n_steps = 5
        for step in range(n_steps):
            if not self._running:
                break
            agg = 2.0 * (step + 1)
            print(f"[Traffic]   multi-region step {step+1}/{n_steps}: "
                  f"+{2.0}Mbps per corridor (≈{agg:.1f}Mbps each, rising "
                  f"into band across 3 regions)")
            for (src, dst, bw) in corridors:
                # each step adds another flow on the same corridor so the
                # aggregate on the shared links RISES continuously (keeps
                # the duration/trend factors building for proactive)
                self._start_flow(
                    src, dst, bw,
                    step_gap * (n_steps - step) + 60)
            time.sleep(step_gap)
        self._stop_clients()


    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self):
        print("\n[Traffic] Generator started ✅")
        scenarios = [
            self._scenario_normal_mix,
            self._scenario_concurrent_congestion,
            self._scenario_burst_overload,
            self._scenario_link_failure,
            self._scenario_random_diverse,
            self._scenario_link_flapping,
            self._scenario_gradual_ramp,
            self._scenario_normal_rise,     # A: should NOT trigger
            self._scenario_corridor_ramp,   # C: targeted on s8→s11 east (SHOULD trigger)
            self._scenario_accel_ramp,      # E: acceleration on s6→s13 (SHOULD trigger)
            self._scenario_quiet_then_rise, # F: path-diverse reroute h1→h7 (SHOULD reroute visibly)
            self._scenario_steady_then_jump,# G: rate-anomaly on s2→s8 (SHOULD trigger)
            self._scenario_multi_region_congestion,  # M: dense multi-region
                                            # congestion for rich per-edge
                                            # learning (many congested +
                                            # healthy edges each step)
        ]
        iteration = 0
        while self._running:
            iteration += 1
            print(f"\n[Traffic] ═══════════════════════")
            print(f"[Traffic] Iteration {iteration}")
            print(f"[Traffic] ═══════════════════════")
            random.shuffle(scenarios)
            for scenario in scenarios:
                if not self._running:
                    break
                try:
                    scenario()
                except Exception as e:
                    print(f"[Traffic] Error: {e}")
                # gap between scenarios: let the previous scenario's
                # flows go idle and their ONOS fwd rules expire before
                # the next scenario starts, so discovery doesn't pick up
                # stale pairs. (The byte filter in flow_monitor already
                # excludes idle rules; this just keeps the table tidier.)
                print("[Traffic] ── cooldown between scenarios (10s) ──")
                time.sleep(10)
        self._stop_all()
        print("[Traffic] Generator stopped ✅")
