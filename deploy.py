# deploy.py
#
# INFERENCE-ONLY deployment of the trained self-healing controller.
#
# This reuses the SAME proven single-threaded loop as train.py
# (observe -> GNN -> agent -> safe layer -> Dijkstra -> install), but
# with ALL learning removed:
#   - no reward calculation
#   - no agent.update() / no gradient steps
#   - no knowledge episode logging / no convergence check
#   - no shortest-path baseline
#
# The trained actor is loaded and run frozen (inference). The hybrid
# safe layer still applies (is_down hard-override = guaranteed fault
# avoidance; congestion/degraded handled by the learned policy), and the
# learned reliability memory is loaded so chronically-bad links stay
# de-prioritised. Reliability is still UPDATED during deployment (it is a
# running memory of link health, not a learned weight), but the neural
# policy itself does not change.
#
# Run continuously; it reacts to real traffic and link failures on each
# poll (~poll_interval seconds), rerouting flows off failed/congested
# links exactly as during training.

import os
import sys
import time
import torch

from parser        import NSFNETProcessor
from map           import GNN
from agent         import Agent
from safe_learning import SafeLearning
from dijkstra      import dijkstra
from execute       import FlowExecutor
from knowledge     import KnowledgeBase, DecisionLogger
from live_state    import LiveState, LogTee
from flow_coordinator import FlowCoordinator
from flow_monitor     import (FlowMonitor, FlowKey, pair_key,
                              PORT_AWARE, BehaviourTracker,
                              describe_service_table)

# same fallback pairs as training — used only if discovery finds nothing
FALLBACK_PAIRS = [(0, 13), (1, 12), (5, 13)]


# ----------------------------------------------------------------------
# helpers (identical semantics to train.py)
# ----------------------------------------------------------------------

def build_edge_reasons(cong_reasons, edge_index):
    """Map {edge_idx: reason} -> {(u, v): reason} via edge_index."""
    out = {}
    for i, r in cong_reasons.items():
        u = edge_index[0][i].item()
        v = edge_index[1][i].item()
        out[(u, v)] = r
    return out


def path_trigger(path, congested_edges, edge_reasons):
    """
    Does `path` cross a congested edge? Returns
    (crosses, trigger, force). Same logic as training: a DOWN link (fault)
    and a PREDICTED-OVERLOAD link both force a reroute even for a
    just-installed flow and bypass the hysteresis margin.
    """
    order     = {'proactive': 1, 'reactive': 2,
                 'degraded': 4, 'fault': 5}
    trigger   = None
    force     = False
    for h in range(len(path) - 1):
        edge = (path[h], path[h + 1])
        if edge in congested_edges:
            r = edge_reasons.get(edge, 'reactive')
            if r == 'fault':
                force = True
            if trigger is None or \
               order.get(r, 0) > order.get(trigger, 0):
                trigger = r
    return (trigger is not None, trigger, force)


class RepeatWarningFilter:
    """
    Stops REPEAT proactive warnings on a link the controller has ALREADY
    handled (it moved a flow off that link).

    Why: after a reroute the link usually stays busy-but-steady (e.g. 0.74
    with only the background traffic left). The congestion score can keep
    flagging it, but those warnings predict nothing new — the risk was
    already dealt with — and they never come true (false alarms).

    Rule, per link:
      * HANDLED  when a flow is rerouted OFF it while it is flagged.
      * While handled and NOT rising, a proactive warning is QUIETED:
          - util still above the reactive line (0.70): it stays flagged,
            but as 'reactive' (busy now), not as a prediction;
          - otherwise: not flagged at all.
        Link costs are untouched, so routing is the same as before — only
        the repeated prediction is dropped.
      * The link warns normally again as soon as it
          - RISES again (util up >= RISE over the last LOOKBACK polls — a
            new load arriving is a new warning). Rises during the first
            GRACE polls after the reroute don't count: the load that was
            already ramping when the warning fired keeps arriving for a
            while (and ONOS stats lag ~5 s) — that rise is the one the
            handled warning predicted; or
          - goes CALM (util < CALM): the episode is over; a later rise is
            a new event.
    Fault, degraded and reactive flags are never touched.
    """
    RISE     = 0.05   # util increase that counts as "rising again"
    LOOKBACK = 3      # polls (~6 s, so at least one ONOS stats refresh)
    CALM     = 0.55   # below this (for CALM_POLLS polls) the period is over
    CALM_POLLS = 3    # right after a flow is moved off, the load DROPS
                      # sharply and the congestion score (which reacts to
                      # big changes either way) can briefly spike — one
                      # calm poll must not end the episode, or that spike
                      # leaks out as a proactive warning on an EMPTYING link
    GRACE    = 10     # polls (~20 s) after a reroute before a rise re-arms

    def __init__(self, util_threshold=0.7):
        self.util_threshold = util_threshold
        self.handled = {}       # (u, v) -> step it was handled
        self.hist = {}          # (u, v) -> recent util values
        self.announced = set()  # (u, v) already printed for this episode
        self.calm_n = {}        # (u, v) -> consecutive polls below CALM
        self.on_quiet = None    # callback(text) — dashboard event

    def mark_handled(self, edges, step):
        for e in edges:
            self.handled[e] = step
            self.announced.discard(e)
            self.calm_n[e] = 0

    def apply(self, cong_reasons, congested, raw_edge, edge_index,
              step=0):
        """Returns (cong_reasons, congested, log_reasons). log_reasons is
        the same as cong_reasons except quieted links are 'quiet' (so
        evaluate.py can count what was suppressed)."""
        log_reasons = dict(cong_reasons)
        for i in range(edge_index.shape[1]):
            e = (int(edge_index[0][i]), int(edge_index[1][i]))
            util = float(raw_edge[i, 2])
            h = self.hist.setdefault(e, [])
            h.append(util)
            del h[:-(self.LOOKBACK + 1)]
            if e not in self.handled:
                continue
            if util < self.CALM:
                self.calm_n[e] = self.calm_n.get(e, 0) + 1
                if self.calm_n[e] >= self.CALM_POLLS:
                    self.handled.pop(e)      # busy period over
                    continue
            else:
                self.calm_n[e] = 0
            rising = len(h) > self.LOOKBACK and util - h[0] >= self.RISE
            if rising and step - self.handled[e] > self.GRACE:
                self.handled.pop(e)          # new load -> warn normally
                continue
            if cong_reasons.get(i) != 'proactive':
                continue
            log_reasons[i] = 'quiet'
            if util > self.util_threshold:
                cong_reasons[i] = 'reactive'
            else:
                del cong_reasons[i]
                congested[i] = False
            if e not in self.announced and util >= self.CALM:
                self.announced.add(e)
                msg = (f"s{e[0] + 1}→s{e[1] + 1}: already handled (flow "
                       f"moved off at step {self.handled[e]}), steady at "
                       f"{util:.2f} — not repeating the warning")
                print(f"  [Quiet 🔕] {msg}")
                if self.on_quiet:
                    self.on_quiet(msg, e, util, self.handled[e])
        return cong_reasons, congested, log_reasons


# ----------------------------------------------------------------------

def deploy(poll_interval=2, model_path='./models/'):
    # save everything printed to knowledge/logs/<run>.log (documentation);
    # the terminal output is unchanged
    tee = LogTee(sys.stdout)
    sys.stdout = tee

    # ================================================
    # SETUP — load the trained model, no learning objects
    # ================================================
    processor    = NSFNETProcessor()
    # the SAME fixed GNN encoder the actor was trained with (see
    # train.make_gnn) — a different random GNN would feed the actor
    # embeddings it has never seen
    torch.manual_seed(0)
    gnn          = GNN(node_dim=2, edge_dim=16, hidden_dim=32)
    agent        = Agent(emb_dim=32)
    safe_layer   = SafeLearning()
    executor     = FlowExecutor()
    knowledge    = KnowledgeBase(path='./knowledge/')
    flow_monitor = FlowMonitor()
    behaviour    = BehaviourTracker()

    # load reliability memory (learned link health carries into deployment)
    knowledge.load()

    # load the TRAINED policy — REQUIRED. If it's missing we must not
    # silently run an untrained agent, so we fail loudly.
    try:
        agent.load(model_path)
    except Exception as e:
        print(f"[Deploy] ❌ Could not load trained model from "
              f"{model_path}: {e}")
        print("[Deploy] Refusing to deploy an untrained model. "
              "Train first (python3 train.py) or check the path.")
        return
    try:
        gnn.load_state_dict(torch.load(f"{model_path}gnn.pth"))
        print(f"[Deploy] GNN encoder loaded from {model_path}gnn.pth ✅")
    except Exception:
        print(f"[Deploy] ⚠️  {model_path}gnn.pth not found — using the "
              f"seed-0 encoder. Models trained BEFORE the GNN fix used an "
              f"unknown random encoder; retrain for a consistent model.")

    # INFERENCE MODE: freeze the networks, disable gradient tracking.
    # We never call agent.update() here, but eval()+no_grad make the
    # intent explicit and slightly faster, and prevent any accidental
    # state change (e.g. dropout/batchnorm if added later).
    agent.actor.eval()
    agent.critic.eval()
    gnn.eval()

    # ---- connect to ONOS ----
    # Wait for the FULL NSFNET (all switches and links in nsfnet.py).
    # Right after ONOS / Mininet start, ONOS has only discovered part of
    # it; starting then gives a half topology (e.g. 8 switches, 12 edges)
    # and routes to hosts that "don't exist" yet.
    # (expected size read from nsfnet.py, the same map the parser uses)
    from nsfnet import LINK_CAPACITY_MAP
    EXPECTED_EDGES    = len(LINK_CAPACITY_MAP)
    EXPECTED_SWITCHES = len({d for edge in LINK_CAPACITY_MAP for d in edge})
    print("[Deploy] Connecting to ONOS...")
    while True:
        try:
            data = processor.get_gnn_state()
            n_sw = int(data.x[:, 0].sum().item()) if data.x.shape[0] > 0 else 0
            n_e  = len(processor.prev_edge_set)
            if n_sw >= EXPECTED_SWITCHES and n_e >= EXPECTED_EDGES:
                print(f"[Deploy] Connected ✅ Switches: {n_sw} Edges: {n_e}")
                break
            if n_sw == 0:
                print(f"[Deploy] No Mininet switches up "
                      f"(0/{EXPECTED_SWITCHES} available, "
                      f"{n_e}/{EXPECTED_EDGES} live links) — waiting...")
            else:
                print(f"[Deploy] ONOS still discovering the network "
                      f"({n_sw}/{EXPECTED_SWITCHES} available switches, "
                      f"{n_e}/{EXPECTED_EDGES} live links) — waiting...")
            # the parser builds its topology ONCE, on the first call —
            # start it fresh so it rebuilds from the complete network
            processor = NSFNETProcessor()
        except Exception as e:
            print(f"[Deploy] Waiting for ONOS... {e}")
            processor = NSFNETProcessor()
        time.sleep(5)

    # ---- verify fallback pairs (same as training) ----
    print("\n[Deploy] Verifying fallback pairs...")
    costs          = torch.ones(data.edge_index.shape[1])
    valid_fallback = []
    for src, dst in FALLBACK_PAIRS:
        path, _ = dijkstra(
            data.x.shape[0], data.edge_index, costs, src, dst)
        if path:
            valid_fallback.append(pair_key(src, dst))
    print(f"[Deploy] Fallback pairs: "
          f"{[(k.src, k.dst) for k in valid_fallback]}")
    print(f"[Deploy] Behaviour holds: "
          f"{'ON (proactive bursts may be held)' if os.environ.get('BEHAVIOUR_ACT', '1') == '1' else 'OFF (observe only)'}")
    print(f"[Deploy] Flow identity: "
          f"{'PORT-AWARE (5-tuple)' if PORT_AWARE else 'host pair'}")
    if PORT_AWARE:
        print("[Deploy] Service table (server address + port → class):")
        for line in describe_service_table():
            print(line)

    # one-time clear of any stale RL rules from a previous process
    cleared = executor.clear_all_flows()
    print(f"[Deploy] Cleared {cleared} stale RL rules at startup")

    print("\n[Deploy] Controller running (inference-only). "
          "Ctrl-C to stop.\n")

    # ================================================
    # CONTROL LOOP — observe, decide, act. NO learning.
    # ================================================
    # ANTI-THRASH: after a flow reroutes, lock it for REROUTE_COOLDOWN
    # steps so it cannot reroute again immediately. Without this, when
    # several of a flow's routes are congested at once the flow bounces
    # between them every poll (rerouting endlessly at 0 Mbps, never
    # settling). The cooldown lets a just-moved flow stay put long enough
    # to see whether its new path is actually better, matching how real
    # controllers damp route flapping. A DOWN-link fault still overrides
    # the cooldown (a dead link must be left immediately).
    REROUTE_COOLDOWN = 5            # polls a flow must wait between reroutes
    reroute_cooldown = {}          # FlowKey -> step index it may reroute again
    # DEMO MODE: set False to suppress the synthetic fallback flows
    # (h1->h14, h2->h13, h6->h14) so the controller acts ONLY on the real
    # iperf flows you start — cleaner demo output. Set True for normal
    # always-on operation where you want baseline traffic.
    USE_FALLBACK = False
    # BEHAVIOUR (see flow_monitor.BehaviourTracker): learns each service's
    # throughput rhythm and predicts whether a proactive warning is just
    # the usual burst (will clear by itself) or real congestion.
    #   BEHAVIOUR_ACT = False -> OBSERVE ONLY: logs what it WOULD do
    #                            ([Behaviour 👀]); routing is unchanged.
    #   BEHAVIOUR_ACT = True  -> proactive reroutes of predicted-transient
    #                            bursts are HELD ([Hold ⏸]). Fault,
    #                            degraded and reactive are never held.
    # Default ON. Turn OFF (observe only) for one run without editing:
    #     BEHAVIOUR_ACT=0 python3 deploy.py
    BEHAVIOUR_ACT = os.environ.get('BEHAVIOUR_ACT', '1') == '1'
    # DECISION LOG: record every poll's link state + every reroute to
    # knowledge/decision_log/ so evaluate.py can measure PROACTIVE
    # PRECISION / RECALL afterwards (logging only, no effect on routing).
    DECISION_LOG = True
    decisions = DecisionLogger() if DECISION_LOG else None
    # QUIET REPEATS: after the controller moves a flow off a flagged link,
    # don't keep re-warning (proactive) about that link while it stays
    # steady — it warns again if it rises or after it calms down. Reduces
    # false alarms; routing costs unchanged. Turn OFF for one run (e.g. a
    # "before" comparison) without editing:   QUIET_REPEATS=0 python3 deploy.py
    QUIET_REPEATS = os.environ.get('QUIET_REPEATS', '1') == '1'
    repeat_filter = RepeatWarningFilter(safe_layer.util_threshold)
    print(f"[Deploy] Repeat-warning filter: "
          f"{'ON' if QUIET_REPEATS else 'OFF'}")
    # LIVE STATE for the web dashboard (dashboard.py): knowledge/live/
    # Output only — no effect on routing.
    live = LiveState(run=decisions.run if decisions is not None else '',
                     settings={'behaviour_act': BEHAVIOUR_ACT,
                               'quiet_repeats': QUIET_REPEATS,
                               'port_aware': PORT_AWARE})
    live_step = [0]
    tee.open(f"./knowledge/logs/{live.run or 'run'}.log")
    live.log_source = tee.between
    print(f"[Deploy] Log saved to {tee.path}")
    repeat_filter.on_quiet = lambda m, e, u, since: live.event(
        'quiet', live_step[0], m, link=[e[0] + 1, e[1] + 1],
        util=round(u, 2), since=since)
    behaviour_logged = {}          # FlowKey -> (verdict, step) last printed
    mininet_down = False
    step = 0
    while True:
        step += 1
        live_step[0] = step
        try:
            # ---- 1. OBSERVE ----
            data     = processor.get_gnn_state()
            raw_edge = processor.last_raw_edge_attr

            if data.edge_index.shape[1] == 0:
                time.sleep(poll_interval)
                continue

            n_up = int(data.x[:, 0].sum().item()) if data.x.shape[0] > 0 else 0
            if n_up == 0:
                if not mininet_down:
                    print(f"[Deploy] No Mininet switches up "
                          f"(0/{EXPECTED_SWITCHES} available) — waiting...")
                    mininet_down = True
                time.sleep(poll_interval)
                continue
            if mininet_down:
                print(f"[Deploy] Mininet switches back up "
                      f"({n_up}/{EXPECTED_SWITCHES} available) ✅")
                mininet_down = False

            flow_monitor.update_id_map(processor.id_map)
            executor.sync_active_flows()
            behaviour.update()     # per-service history, [Class]/[Rhythm]

            # ---- 2. DISCOVER live flows (fallback only if none) ----
            # During a live DEMO you only want the controller acting on the
            # real iperf flows you start — the synthetic fallback pairs
            # (h1->h14 etc.) just add noise and, worse, occupy the planner
            # when discovery briefly finds nothing. Set USE_FALLBACK=False
            # (below, near the top of deploy()) to suppress them for demos.
            fwd_pairs = flow_monitor.get_fwd_pairs()
            if fwd_pairs:
                # heaviest (data-direction) flow first
                disc = flow_monitor.last_discovery_bytes
                active_pairs = sorted(
                    fwd_pairs, key=lambda k: disc.get(k, 0),
                    reverse=True)
            elif USE_FALLBACK:
                active_pairs = list(valid_fallback)
            else:
                active_pairs = []      # demo mode: act only on real flows

            # ---- 3. DECIDE (frozen GNN + actor) ----
            with torch.no_grad():
                node_emb, edge_emb = gnn(data)
                action = agent.select_action(edge_emb)

            congestion_bias = knowledge.get_congestion_bias(
                num_edges=data.edge_index.shape[1])
            reliability_penalty = knowledge.get_reliability_penalty(
                data.edge_index)

            base_cost, congested, cong_reasons = safe_layer(
                action, raw_edge, data.edge_index, congestion_bias,
                reliability_penalty=reliability_penalty)
            # drop repeat proactive warnings on already-handled links
            # (costs unchanged — see RepeatWarningFilter)
            log_reasons = cong_reasons
            if QUIET_REPEATS:
                cong_reasons, congested, log_reasons = repeat_filter.apply(
                    cong_reasons, congested.clone(), raw_edge,
                    data.edge_index, step)

            edge_reasons    = build_edge_reasons(
                cong_reasons, data.edge_index)
            # (u, v) -> edge index, for the dashboard's event details
            edge_pos = {(int(a), int(b)): i for i, (a, b) in enumerate(
                zip(data.edge_index[0].tolist(),
                    data.edge_index[1].tolist()))}

            def link_info(path, only=None):
                """flagged links on `path` with their load, for events"""
                out = []
                for a, b in zip(path, path[1:]):
                    r = edge_reasons.get((a, b))
                    if r is None or (only and r != only):
                        continue
                    i = edge_pos.get((a, b))
                    out.append({'u': a + 1, 'v': b + 1, 'reason': r,
                                'util': round(float(raw_edge[i, 2]), 2)
                                if i is not None else None})
                return out
            congested_edges = safe_layer.get_congested_edges(
                congested, data.edge_index)

            # keep reliability memory current (running health memory,
            # NOT a learned weight — fine to update in deployment)
            knowledge.update_reliability(
                congested_edges, data.edge_index)

            coordinator = FlowCoordinator(
                edge_index     = data.edge_index,
                raw_edge_attr  = raw_edge,
                capacity_map   = processor.link_capacities,
                id_map_reverse = processor.id_map_reverse,
                verbose        = False,
            )
            if decisions is not None:
                decisions.log_links(step, raw_edge, data.edge_index,
                                    log_reasons, coordinator.capacity)

            # nominal per-flow bw for load-aware costing (same as train)
            prev_link_tp = []
            if processor.last_raw_edge_attr is not None:
                col = processor.last_raw_edge_attr[:, 0]
                prev_link_tp = [
                    float(x) for x in col if float(x) > 0.05]
            nominal_bw = (sum(prev_link_tp) / len(prev_link_tp)
                          if prev_link_tp else 1.0)
            last_flow_tp = getattr(
                flow_monitor, '_last_flow_tp', {}) or {}

            def flow_bw(key):
                v = last_flow_tp.get(key, 0.0)
                return max(v, nominal_bw) if v > 0.05 else nominal_bw

            # ---- 4a. PLAN new flows ----
            planned_this_step = set()
            for key in active_pairs:
                if key in executor.active_flows:
                    continue
                # Port-aware: the reverse (ACK) direction of a connection
                # we already installed is covered by that flow's symmetric
                # reverse rules — don't plan it as a separate flow.
                if key.port_aware and key.reverse() in executor.active_flows:
                    continue
                src, dst = key.src, key.dst
                bw   = flow_bw(key)
                cost = coordinator.adjust_costs(base_cost, bw)
                path, _ = dijkstra(
                    num_nodes  = data.x.shape[0],
                    edge_index = data.edge_index,
                    costs      = cost,
                    src        = src,
                    dst        = dst,
                    id_map_reverse = processor.id_map_reverse,
                )
                if not path:
                    continue
                coordinator.commit_path(path, bw)
                if executor.push_path(
                        path, processor.id_map_reverse,
                        processor.port_map, verbose=False, flow=key):
                    pstr = "→".join(f"s{n+1}" for n in path)
                    print(f"[Plan] {key.label()} | {pstr}")
                    live.event('plan', step, f"{key.label()} | {pstr}",
                               flow=key.label(),
                               path=[int(n) + 1 for n in path])
                planned_this_step.add(key)

            reroute_cost = coordinator.adjust_costs(base_cost, nominal_bw)

            # ---- 4b. REROUTE established flows off trouble ----
            # per-flow-tp-aware: reroute the heaviest flow first (most
            # relief per reroute), sorting by measured throughput desc.
            flows_by_tp = sorted(
                executor.active_flows.items(),
                key=lambda kv: last_flow_tp.get(kv[0], 0.0),
                reverse=True,
            )
            cur_reroute_cost = reroute_cost
            for key, old_path in flows_by_tp:
                src, dst = key.src, key.dst
                crosses, trigger, force = path_trigger(
                    old_path, congested_edges, edge_reasons)
                if not crosses:
                    continue
                if key in planned_this_step and not force:
                    continue
                # ANTI-THRASH cooldown: if this flow rerouted recently,
                # leave it put to settle — UNLESS this is a fault (a down
                # link must be vacated immediately, cooldown or not).
                if not force and step < reroute_cooldown.get(key, 0):
                    continue
                # BEHAVIOUR check — proactive warnings only (there is still
                # headroom, so waiting is safe). Fault/degraded/reactive
                # always act immediately.
                if trigger == 'proactive' and PORT_AWARE:
                    verdict, svc, cls, why = behaviour.verdict(key)
                    # Print ONLY when behaviour changes the outcome: a hold,
                    # or the reroute that ends a hold. A plain "reroute" is
                    # the controller's normal action — the [Reroute] line
                    # already shows it, so nothing extra is printed.
                    if BEHAVIOUR_ACT:
                        if verdict == 'HOLD':
                            print(f"  [Hold ⏸] {key.label()}: {why}")
                            live.event('hold', step,
                                       f"{key.label()}: {why}",
                                       flow=key.label(), why=why,
                                       path=[int(n) + 1 for n in old_path],
                                       links=link_info(old_path,
                                                       'proactive'))
                            if decisions is not None:
                                decisions.log_hold(
                                    step, key.label(), old_path,
                                    [(old_path[h], old_path[h + 1])
                                     for h in range(len(old_path) - 1)
                                     if edge_reasons.get(
                                         (old_path[h], old_path[h + 1]))
                                     == 'proactive'])
                            continue
                        if behaviour.last_changed:
                            last = behaviour_logged.get(key)
                            if (last is None or last[0] != 'END'
                                    or step - last[1] >= 5):
                                behaviour_logged[key] = ('END', step)
                                print(f"  [Decision ➡] {key.label()}: {why}")
                                live.event('decision', step,
                                           f"{key.label()}: {why}",
                                           flow=key.label())
                    elif verdict == 'HOLD':
                        # observe-only: show what it WOULD have held
                        last = behaviour_logged.get(key)
                        if last is None or step - last[1] >= 5:
                            behaviour_logged[key] = (verdict, step)
                            print(f"  [Behaviour 👀] {key.label()}: "
                                  f"would hold — {why}")
                this_tp = last_flow_tp.get(key, 0.0)
                new_path, _ = dijkstra(
                    num_nodes  = data.x.shape[0],
                    edge_index = data.edge_index,
                    costs      = cur_reroute_cost,
                    src        = src,
                    dst        = dst,
                    id_map_reverse = processor.id_map_reverse,
                )
                if new_path is None or new_path == old_path:
                    continue
                # TRIGGER-AWARE hysteresis. push_path only switches if the
                # new path is at least (1-hysteresis) cheaper. The default
                # 0.7 demands a big (30%) improvement — fine for reactive/
                # degraded (the bad link's cost is huge, easily clears it),
                # but TOO STRICT for PROACTIVE: a link caught early in the
                # band has only a MODERATE cost bump, so the alternative is
                # only slightly cheaper and the switch is blocked — which is
                # why proactive "fired but never rerouted". Proactive is
                # meant to act EARLY on a small gap, so we relax its
                # threshold (0.92 = switch on a ~8% improvement). Reactive/
                # degraded/fault keep the strict 0.7.
                hyst = 0.92 if trigger == 'proactive' else 0.7
                switched = executor.push_path(
                    new_path, processor.id_map_reverse,
                    processor.port_map, verbose=False,
                    cost=cur_reroute_cost, edge_index=data.edge_index,
                    hysteresis=hyst, allow_fault_override=force,
                    flow=key)
                if switched:
                    # start this flow's anti-thrash cooldown
                    reroute_cooldown[key] = step + REROUTE_COOLDOWN
                    # the flagged links this flow left are now HANDLED:
                    # don't repeat their proactive warning while steady
                    left = set(zip(old_path, old_path[1:])) - \
                        set(zip(new_path, new_path[1:]))
                    repeat_filter.mark_handled(
                        [e for e in left if e in congested_edges
                         and edge_reasons.get(e) != 'fault'], step)
                    # sequential awareness: release old path (vacated link
                    # gets cheaper), commit new path (loaded link gets
                    # dearer), recompute so the next flow sees the truth.
                    move_bw = this_tp if this_tp > 0 else nominal_bw
                    try:
                        coordinator.release_path(old_path, move_bw)
                        coordinator.commit_path(new_path, move_bw)
                        cur_reroute_cost = coordinator.adjust_costs(
                            base_cost, nominal_bw)
                    except Exception:
                        cur_reroute_cost = reroute_cost
                    icon = {'proactive': '🔮', 'reactive': '⚠️',
                            'degraded': '🩹',
                            'fault': '💔'}.get(trigger, '🔄')
                    ostr = "→".join(f"s{n+1}" for n in old_path)
                    nstr = "→".join(f"s{n+1}" for n in new_path)
                    print(f"  [Reroute {icon}] ({trigger}) "
                          f"{key.label()} | {ostr} → {nstr}")
                    live.event('reroute', step,
                               f"({trigger}) {key.label()} | {ostr} → {nstr}",
                               trigger=trigger, flow=key.label(),
                               old=[int(n) + 1 for n in old_path],
                               new=[int(n) + 1 for n in new_path],
                               links=link_info(old_path))
                    if decisions is not None:
                        flagged = [
                            (old_path[h], old_path[h + 1],
                             edge_reasons.get((old_path[h], old_path[h + 1]),
                                              "reactive"))
                            for h in range(len(old_path) - 1)
                            if (old_path[h], old_path[h + 1])
                            in congested_edges]
                        rate = behaviour.conn_rate(key)
                        if rate is None and this_tp > 0.05:
                            rate = this_tp
                        decisions.log_reroute(step, key.label(), trigger,
                                              old_path, new_path,
                                              flagged, rate)

            # live snapshot for the dashboard (after this poll's actions)
            live.snapshot(step, data.x.shape[0], data.edge_index, raw_edge,
                          log_reasons, coordinator.capacity,
                          dict(executor.active_flows), last_flow_tp)

            # periodic heartbeat so you can see it's alive
            if step % 20 == 0:
                n_cong = len(congested_edges)
                print(f"[Deploy] step {step} | active flows: "
                      f"{len(executor.active_flows)} | "
                      f"congested edges: {n_cong}")

            # persist reliability memory occasionally
            if step % 50 == 0:
                knowledge.save()

            time.sleep(poll_interval)

        except KeyboardInterrupt:
            live.flush()               # keep incidents still recording
            print("\n[Deploy] Stopping (Ctrl-C). "
                  "Saving reliability memory...")
            knowledge.save()
            print("[Deploy] Stopped ✅")
            sys.stdout = tee.stream
            break
        except Exception as e:
            print(f"[Deploy] step {step} error: {e}")
            time.sleep(poll_interval)
            continue


if __name__ == "__main__":
    deploy()
