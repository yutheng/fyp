# train.py
import os
import csv
import time
import torch
from parser           import NSFNETProcessor
from map              import GNN
from agent            import Agent
from reward           import CausalRewardCalculator
from safe_learning    import SafeLearning
from dijkstra         import dijkstra
from execute          import FlowExecutor
from knowledge        import KnowledgeBase
from flow_coordinator import FlowCoordinator
from flow_monitor     import (FlowMonitor, FlowKey, pair_key,
                              PORT_AWARE)

# fallback pairs used when no real traffic is detected
FALLBACK_PAIRS = [(0, 13), (1, 12), (5, 13)]

# ----------------------------------------------------------------------
# EVALUATION SUPPORT (logging only — does NOT change reward or learning)
# ----------------------------------------------------------------------
# GNN CONSISTENCY: the GNN encoder is not trained (only actor + critic
# are), so it is a FIXED encoder. It must be the SAME encoder every run:
# the actor learns to read ITS embeddings. Before this fix no seed was set
# and the GNN was never saved, so each train restart / deploy built a
# DIFFERENT random GNN and the actor received embeddings it had never
# seen. Now: seeded, saved to models/gnn.pth once, and reloaded by every
# later train/deploy run.
GNN_SEED = 0
MODEL_DIR = './models/'
CKPT_DIR  = './models/ckpt/'          # per-checkpoint copies for evaluate.py
TRAIN_LOG = './knowledge/train_log.csv'      # one row per episode
EVAL_STATES = './knowledge/eval_states.pt'   # frozen states for replay
MAX_EVAL_STATES = 400
# stop when the reward plateaus? OFF: see the note at the convergence check
EARLY_STOP = False


def make_gnn():
    """Build the fixed GNN encoder; reuse the saved one if it exists."""
    torch.manual_seed(GNN_SEED)
    gnn = GNN(node_dim=2, edge_dim=16, hidden_dim=32)
    path = f"{MODEL_DIR}gnn.pth"
    if os.path.exists(path):
        gnn.load_state_dict(torch.load(path))
        print(f"[Train] GNN encoder loaded from {path} ✅")
    else:
        os.makedirs(MODEL_DIR, exist_ok=True)
        torch.save(gnn.state_dict(), path)
        print(f"[Train] GNN encoder created (seed {GNN_SEED}) "
              f"and saved to {path}")
    return gnn


def save_checkpoint(agent, gnn, ep):
    """Copy actor/critic/gnn to models/ckpt/epNNNN/ for evaluate.py."""
    d = f"{CKPT_DIR}ep{ep:04d}/"
    os.makedirs(d, exist_ok=True)
    torch.save(agent.actor.state_dict(),  f"{d}actor.pth")
    torch.save(agent.critic.state_dict(), f"{d}critic.pth")
    torch.save(gnn.state_dict(),          f"{d}gnn.pth")


REWARD_PARTS = ['balance_pen', 'health', 'credit', 'total']
LOG_FIELDS = (['ep', 'new_flows', 'reroutes', 'rl_max',
               'max_util', 'n_congested']
              + REWARD_PARTS
              # PRICING GAP, measured EVERY episode on the deterministic
              # actor output (no exploration noise):
              #   a_unhealthy / a_healthy / gap : the [RL-learn] definition
              #       (congested OR down OR low reliability vs calm)
              #   a_risky / a_calm / gap_risk   : the REWARD's definition
              #       (true_risk = max(congestion, instability, down)
              #        > 0.30 vs < 0.10, down links excluded) — this is
              #       exactly what the reward teaches the actor to price
              + ['a_unhealthy', 'a_healthy', 'gap',
                 'a_risky', 'a_calm', 'gap_risk',
                 # correlation between the actor's price and each link's
                 # HEALTH COST (the reward's pricing target) over this
                 # episode's up links: >0 = busier/shakier links priced
                 # higher
                 'health_corr', 'learn_src'])


def _mean_or_blank(t, mask):
    return round(float(t[mask].mean()), 4) if bool(mask.any()) else ''


def pricing_gap(a_det, raw_edge, rel_pen):
    """Actor price on unhealthy vs healthy edges (both definitions)."""
    score, stab, down = raw_edge[:, 4], raw_edge[:, 3], raw_edge[:, 5]
    rel = rel_pen if torch.is_tensor(rel_pen) else torch.zeros_like(score)
    unh  = (score > 0.35) | (down > 0.5) | (rel > 0.20)
    heal = (score <= 0.10) & (down < 0.5) & (rel <= 0.05)
    risk = torch.maximum(torch.maximum(score, stab), down)
    risky = (risk > 0.30) & (down < 0.5)
    calm  = (risk < 0.10) & (down < 0.5)
    out = {'a_unhealthy': _mean_or_blank(a_det, unh),
           'a_healthy': _mean_or_blank(a_det, heal),
           'a_risky': _mean_or_blank(a_det, risky),
           'a_calm': _mean_or_blank(a_det, calm)}
    out['gap'] = (round(out['a_unhealthy'] - out['a_healthy'], 4)
                  if '' not in (out['a_unhealthy'], out['a_healthy'])
                  else '')
    out['gap_risk'] = (round(out['a_risky'] - out['a_calm'], 4)
                       if '' not in (out['a_risky'], out['a_calm'])
                       else '')
    return out


def health_corr(a_det, health, raw_edge):
    """Pearson correlation of price vs health cost over up links."""
    up = raw_edge[:, 5] < 0.5
    a, h = a_det[up].float(), health[up].float()
    if a.numel() < 3 or float(a.std()) < 1e-6 or float(h.std()) < 1e-6:
        return ''
    return round(float(torch.corrcoef(torch.stack([a, h]))[0, 1]), 4)


def log_episode(row):
    new = not os.path.exists(TRAIN_LOG)
    os.makedirs(os.path.dirname(TRAIN_LOG), exist_ok=True)
    if not new:
        # an older log with different columns: keep it aside, start fresh
        with open(TRAIN_LOG) as f:
            header = f.readline().strip().split(',')
        if header != LOG_FIELDS:
            os.replace(TRAIN_LOG, TRAIN_LOG + '.old')
            new = True
    with open(TRAIN_LOG, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def save_eval_states(states):
    os.makedirs(os.path.dirname(EVAL_STATES), exist_ok=True)
    torch.save(states, EVAL_STATES)


# ----------------------------------------------------------------------
# helpers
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
    (crosses, trigger, force). `trigger` is the most urgent reason on the
    path for logging; `force` means the reroute MUST be attempted even if
    the flow was just installed and even bypassing the hysteresis margin
    — true only for a DOWN link (fault). Congestion (proactive) reroutes
    SOFTLY via cost: the learned cost on a congested link rises so an
    alternative becomes cheaper and Dijkstra picks it through normal cost
    comparison. If no alternative path exists, Dijkstra returns the same
    path and the flow stays — no cost can create a path that does not exist.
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
                # only a DOWN link forces the reroute (hard guarantee).
                # congestion (proactive) reroutes SOFTLY via cost — the
                # alternative wins through normal cost comparison, not by
                # bypassing hysteresis.
                force = True
            if trigger is None or \
               order.get(r, 0) > order.get(trigger, 0):
                trigger = r
    return (trigger is not None, trigger, force)


# ----------------------------------------------------------------------

def train(episodes=1000, poll_interval=2, save_interval=50):

    # ================================================
    # SETUP
    # ================================================
    processor    = NSFNETProcessor()
    gnn          = make_gnn()          # fixed + saved (see make_gnn)
    agent        = Agent(emb_dim=32)
    reward_calc  = CausalRewardCalculator()
    safe_layer   = SafeLearning()
    executor     = FlowExecutor()
    knowledge    = KnowledgeBase(path='./knowledge/')
    flow_monitor = FlowMonitor()

    knowledge.load()
    try:
        agent.load()
        print("[Train] Loaded previous model ✅")
    except Exception:
        print("[Train] Starting fresh training")

    # frozen network states for offline evaluation (evaluate.py)
    try:
        eval_states = torch.load(EVAL_STATES, weights_only=False)
    except Exception:
        eval_states = []

    # ---- connect to ONOS ----
    print("[Train] Connecting to ONOS...")
    while True:
        try:
            data = processor.get_gnn_state()
            print(
                f"[Train] Connected ✅ "
                f"Switches: {data.x.shape[0]} "
                f"Edges: {data.edge_index.shape[1]}"
            )
            break
        except Exception as e:
            print(f"[Train] Waiting for ONOS... {e}")
            time.sleep(5)

    # ---- verify fallback pairs ----
    print("\n[Train] Verifying fallback pairs...")
    costs          = torch.ones(data.edge_index.shape[1])
    valid_fallback = []
    for src, dst in FALLBACK_PAIRS:
        path, _ = dijkstra(
            data.x.shape[0], data.edge_index, costs, src, dst)
        if path:
            print(f"  s{src+1}→s{dst+1}: {path} ✅")
            valid_fallback.append(pair_key(src, dst))
        else:
            print(f"  s{src+1}→s{dst+1}: no path ❌")
    if not valid_fallback:
        print("[Train] No valid fallback pairs ❌")
        return

    # ---- one-time clear of stale rules ----
    cleared = executor.clear_all_flows()
    print(f"[Train] Cleared {cleared} stale RL rules at startup")

    # NOTE: the interceptor thread is intentionally NOT started during
    # training. The main loop does discovery + planning + rerouting in
    # ONE thread (consistent temporal features). Run the interceptor
    # only for DEPLOYMENT, from a separate process.

    print(f"\n[Train] Ready — fallback: "
          f"{[(k.src, k.dst) for k in valid_fallback]} | flow identity: "
          f"{'PORT-AWARE (5-tuple)' if PORT_AWARE else 'host pair'}\n")
    print(
        f"{'Ep':>5} | {'Flows':<35} | {'Reward':>8} | "
        f"{'AvgR':>8} | {'Cong':>4} | {'Press':>6} | "
        f"{'CritL':>7} | {'ActL':>7} | {'Src':<8}"
    )
    print("-" * 107)

    # ================================================
    # TRAINING LOOP
    # ================================================
    # checkpoint of the model BEFORE this run's learning (the "start"
    # point of the evaluation curve)
    save_checkpoint(agent, gnn, 0)

    for ep in range(episodes):

        # ---- Step 1 — MONITOR (single sampler) ----
        try:
            data     = processor.get_gnn_state()
            raw_edge = processor.last_raw_edge_attr
        except Exception as e:
            print(f"[Train] ep{ep} ONOS error: {e}")
            time.sleep(poll_interval)
            continue

        if data.edge_index.shape[1] == 0:
            print(f"[Train] ep{ep} no edges")
            time.sleep(poll_interval)
            continue

        flow_monitor.update_id_map(processor.id_map)
        executor.sync_active_flows()

        # ---- planning bandwidth (ONOS-sourced, PER-FLOW) ----
        # Flows are committed to the load tally (coordinator) at their
        # REAL bandwidth, so load-aware costs and the overload penalty see
        # the true load.
        #
        # We can't measure THIS episode's throughput before planning, so
        # we use each flow's bandwidth measured at the END of the PREVIOUS
        # episode (flow_monitor._last_flow_tp, ONOS-sourced). New flows
        # with no history fall back to the average busy-link nominal.
        prev_link_tp = []
        if processor.last_raw_edge_attr is not None:
            col = processor.last_raw_edge_attr[:, 0]   # tp per link
            prev_link_tp = [
                float(x) for x in col if float(x) > 0.05]
        nominal_bw = (sum(prev_link_tp) / len(prev_link_tp)
                      if prev_link_tp else 1.0)
        next_flow_bw = nominal_bw

        # per-flow bandwidth measured last episode (ONOS byte-counters)
        last_flow_tp = getattr(flow_monitor, '_last_flow_tp', {}) or {}

        def flow_bw(key):
            """Real measured bw for this flow if known, else nominal.
            Floor at a small value so a momentarily-idle flow doesn't
            commit zero load and vanish from the pressure comparison."""
            v = last_flow_tp.get(key, 0.0)
            return max(v, nominal_bw) if v > 0.05 else nominal_bw

        # ---- DISCOVERY (no interceptor thread) ----
        fwd_pairs    = flow_monitor.get_fwd_pairs()
        # Fallback pairs are a SAFETY NET for when ONOS discovery finds
        # no real traffic at all (e.g. before the generator starts). When
        # real flows ARE present we should manage ONLY those — unioning
        # the fallbacks in every episode meant phantom pairs like s6→s14
        # were always being planned at nominal load even though no
        # scenario sent them, cluttering the logs and the load tally.
        if fwd_pairs:
            # heaviest (data-direction) flow first
            disc = flow_monitor.last_discovery_bytes
            active_pairs = sorted(
                fwd_pairs, key=lambda k: disc.get(k, 0), reverse=True)
            pair_source  = "live"
        else:
            active_pairs = list(valid_fallback)
            pair_source  = "fallback"

        # ---- Step 2 — ANALYZE (ONE pricing for the episode) ----
        node_emb, edge_emb = gnn(data)

        # ---- DIAGNOSTIC: where is the congested-vs-healthy signal? ----
        # Flat learning means the actor's INPUT (edge_emb) may not differ
        # between congested and healthy edges. We trace the signal at THREE
        # points to find where it dies:
        #   (1) GNN INPUT  (data.edge_attr) — does the normalized feature
        #       fed to the GNN differ for congested vs healthy edges?
        #   (2) GNN OUTPUT (edge_emb)       — does the embedding differ?
        #   (3) raw score  (sanity: the edges really are different)
        # If (1) is ~0, the cross-edge normalization erased the signal
        # before the GNN (fix the feature pipeline). If (1) is big but (2)
        # is ~0, the GNN collapses it (fix the encoder). If both are big,
        # the block is downstream in the actor/critic.
        if ep % 25 == 0 and processor.last_raw_edge_attr is not None:
            with torch.no_grad():
                sc = processor.last_raw_edge_attr[:, 4]
                cong_mask = sc > 0.35
                heal_mask = sc <= 0.10
                if cong_mask.any() and heal_mask.any():
                    inp = data.edge_attr
                    in_gap = (inp[cong_mask].mean(0)
                              - inp[heal_mask].mean(0)).abs().mean().item()
                    em_gap = (edge_emb[cong_mask].mean(0)
                              - edge_emb[heal_mask].mean(0)
                              ).abs().mean().item()
                    sc_gap = (sc[cong_mask].mean()
                              - sc[heal_mask].mean()).abs().item()
                    print(f"  [signal-trace] ep{ep} "
                          f"score_gap={sc_gap:.3f} "
                          f"gnn_input_gap={in_gap:.4f} "
                          f"gnn_emb_gap={em_gap:.4f}  "
                          f"(input or emb ~0 = signal lost there)")
                else:
                    print(f"  [signal-trace] ep{ep} "
                          f"(no congested+healthy edges this step)")

        coordinator = FlowCoordinator(
            edge_index     = data.edge_index,
            raw_edge_attr  = raw_edge,
            capacity_map   = processor.link_capacities,
            id_map_reverse = processor.id_map_reverse,
            verbose        = False,
        )
        congestion_bias = knowledge.get_congestion_bias(
            num_edges=data.edge_index.shape[1])
        reliability_penalty = knowledge.get_reliability_penalty(
            data.edge_index)

        # TRAINING plays the actor's price + small exploration noise (so the
        # critic learns what higher/lower prices earn); a_det is the clean
        # policy, used for every measurement/log below.
        action = agent.select_action(edge_emb.detach(), explore=True)
        with torch.no_grad():
            a_det = agent.select_action(edge_emb.detach())
        gap_row = pricing_gap(a_det, raw_edge, reliability_penalty)
        base_cost, congested, cong_reasons = safe_layer(
            action, raw_edge, data.edge_index, congestion_bias,
            reliability_penalty=reliability_penalty)

        # ---- LEARNING MEASUREMENT: is the RL pricing UNHEALTHY links? ----
        # Prove (or disprove) that the agent LEARNED to price UNHEALTHY
        # links high. "Unhealthy" = a link that is risky for ANY reason:
        #   - congested        (high congestion score), OR
        #   - down / fault     (is_down flag), OR
        #   - flapping/unstable (low reliability — a link that keeps going
        #                        down/recovering accrues a reliability
        #                        penalty, so this captures the flapping
        #                        s9<->s10 type links too).
        # We compare the agent's RAW action on unhealthy vs healthy links.
        # If learning succeeded, the unhealthy-link action should be
        # markedly HIGHER than the healthy-link action (a positive,
        # growing gap). Printed every 25 episodes.
        if ep % 25 == 0 and processor.last_raw_edge_attr is not None:
            with torch.no_grad():
                score_col = processor.last_raw_edge_attr[:, 4]
                down_col  = processor.last_raw_edge_attr[:, 5]
                # reliability_penalty is per-edge in [0,1]; higher = less
                # reliable (more flapping/failure history).
                rel_pen   = reliability_penalty.detach() \
                    if torch.is_tensor(reliability_penalty) \
                    else torch.zeros_like(score_col)
                a = a_det
                # UNHEALTHY: congested OR down OR flapping(low reliability)
                unhealthy_mask = (
                    (score_col > 0.35)
                    | (down_col > 0.5)
                    | (rel_pen > 0.20)
                )
                # HEALTHY: calm on every axis — low score, up, reliable
                heal_mask = (
                    (score_col <= 0.10)
                    & (down_col < 0.5)
                    & (rel_pen <= 0.05)
                )
                a_unh = float(a[unhealthy_mask].mean()) \
                    if unhealthy_mask.any() else float('nan')
                a_heal = float(a[heal_mask].mean()) \
                    if heal_mask.any() else float('nan')
                print(f"  [RL-learn] ep{ep} action on unhealthy="
                      f"{a_unh:.3f} vs healthy={a_heal:.3f} "
                      f"(gap={a_unh - a_heal:+.3f}; "
                      f"positive & growing = learning to price risk)")

        edge_reasons    = build_edge_reasons(
            cong_reasons, data.edge_index)
        congested_edges = safe_layer.get_congested_edges(
            congested, data.edge_index)

        # update reliability memory from THIS episode's congestion
        knowledge.update_reliability(
            congested_edges, data.edge_index)

        # ---- DEBUG: is the flapping/reliability mechanism working? ----
        # Show, for any link whose reliability has dropped below 1.0 (i.e.
        # it has flapped/failed/been congested before), its current
        # reliability and the resulting COST PENALTY the safe layer adds.
        # If a flapping link (e.g. s9<->s10) shows reliability < 1.0 and a
        # growing penalty, the mechanism is working — flapping is being
        # penalised and routing is being pushed away from it. Printed every
        # 10 episodes to keep the log readable.
        if ep % 10 == 0:
            rel_items = []
            for (u, v), r in knowledge.reliability.items():
                if r < 0.999:                       # has been demerited
                    pen = (1.0 - r) * 0.6           # matches penalty weight
                    cost_add = pen * (100.0 - 1.0)  # added to link cost
                    rel_items.append(
                        (r, u, v, pen, cost_add))
            if rel_items:
                rel_items.sort()                    # worst (lowest r) first
                shown = ", ".join(
                    f"s{u+1}→s{v+1}:rel={r:.2f}(+{c:.0f}cost)"
                    for (r, u, v, p, c) in rel_items[:6])
                print(f"  [Reliability-DBG] ep{ep} unreliable links: "
                      f"{shown}")
            else:
                print(f"  [Reliability-DBG] ep{ep} "
                      f"all links fully reliable (none flapped yet)")

        # ================================================
        # PHASE 1 — PLAN NEW FLOWS ONLY
        # ================================================
        episode_paths   = []
        planned_this_ep = set()
        planned_demands = []   # (src, dst, bw) of flows committed here
        new_count       = 0

        for key in active_pairs:
            if key in executor.active_flows:
                continue  # established — handled in PHASE 2
            # Port-aware: the reverse (ACK) direction of an installed
            # connection is covered by its symmetric reverse rules.
            if key.port_aware and key.reverse() in executor.active_flows:
                continue
            src, dst = key.src, key.dst

            # load-aware: each new flow sees prior commitments. Use this
            # flow's REAL measured bandwidth (per-flow) so the load tally
            # reflects reality.
            bw   = flow_bw(key)
            cost = coordinator.adjust_costs(base_cost, bw)
            path, total_cost = dijkstra(
                num_nodes  = data.x.shape[0],
                edge_index = data.edge_index,
                costs      = cost,
                src        = src,
                dst        = dst,
                id_map_reverse = processor.id_map_reverse,
            )
            if not path:
                continue

            # commit at the same real bandwidth (planned_demands also feeds
            # the frozen evaluation states used by evaluate.py)
            coordinator.commit_path(path, bw)
            executor.push_path(
                path, processor.id_map_reverse,
                processor.port_map, verbose=False, flow=key)

            episode_paths.append((src, dst, path, total_cost))
            planned_this_ep.add(key)
            planned_demands.append((src, dst, bw))
            new_count += 1
            if new_count <= 8:
                pstr = "→".join(f"s{n+1}" for n in path)
                print(
                    f"[Plan] ⚡ NEW {key.label()} | "
                    f"{pstr} cost={total_cost:.1f}"
                )

        reroute_cost = coordinator.adjust_costs(base_cost, next_flow_bw)

        # ---- congestion visibility log ----
        n_cong = len(congested_edges)
        if n_cong > 0:
            p_cnt = sum(1 for r in cong_reasons.values()
                        if r == 'proactive')
            r_cnt = sum(1 for r in cong_reasons.values()
                        if r == 'reactive')
            d_cnt = sum(1 for r in cong_reasons.values()
                        if r == 'degraded')
            f_cnt = sum(1 for r in cong_reasons.values()
                        if r == 'fault')
            if ep % 10 == 0 or p_cnt > 0:
                cstr = ", ".join(
                    f"s{u+1}→s{v+1}"
                    f"({edge_reasons.get((u, v), '?')[0]})"
                    for u, v in list(congested_edges)[:5])
                print(
                    f"  [Cong] ep{ep} {n_cong} edges "
                    f"[P:{p_cnt} R:{r_cnt} D:{d_cnt} F:{f_cnt}]: {cstr}"
                    + ("..." if n_cong > 5 else "")
                )

        # ================================================
        # PHASE 2 — REROUTE ESTABLISHED FLOWS
        # ================================================
        # PER-FLOW-TP-AWARE ordering: when several flows cross congested
        # links, reroute the HEAVIEST flow first — moving the biggest
        # contributor off a loaded link gives the most relief per reroute,
        # and avoids uselessly moving a tiny flow while a large one stays.
        # We sort the active flows by their measured throughput
        # (last_flow_tp, ONOS-sourced) descending, so high-tp flows are
        # considered before low-tp ones. Flows with no measurement yet
        # sort last (treated as ~0 until measured).
        reroutes = 0
        flows_by_tp = sorted(
            executor.active_flows.items(),
            key=lambda kv: last_flow_tp.get(kv[0], 0.0),
            reverse=True,
        )
        # SEQUENTIAL-AWARE rerouting. All reroutes in one episode previously
        # used a SINGLE cost map (reroute_cost) computed once before the
        # loop. So when flow 1 rerouted off a congested link onto another,
        # the cost map did NOT update — flow 2 then rerouted using stale
        # costs, blind to flow 1's move. Result: two flows could swap onto
        # each other's just-vacated / just-loaded paths (the "thundering
        # herd" you observed: h2→h13 left s3→s6, h1→h14 then fled ONTO it).
        # Fix: after each successful reroute, COMMIT the new path's load to
        # the coordinator and RECOMPUTE the cost map, so the NEXT flow's
        # decision accounts for what the previous flow just did — a
        # sequential, wait-and-see coordination.
        cur_reroute_cost = reroute_cost
        for key, old_path in flows_by_tp:
            src, dst = key.src, key.dst

            crosses, trigger, force = path_trigger(
                old_path, congested_edges, edge_reasons)
            if not crosses:
                continue
            if key in planned_this_ep and not force:
                continue  # just installed — don't immediately reroute

            # per-flow tp of THIS flow (for logging / relief estimate)
            this_tp = last_flow_tp.get(key, 0.0)

            new_path, new_cost = dijkstra(
                num_nodes  = data.x.shape[0],
                edge_index = data.edge_index,
                costs      = cur_reroute_cost,
                src        = src,
                dst        = dst,
                id_map_reverse = processor.id_map_reverse,
            )
            if new_path is None or new_path == old_path:
                continue

            # trigger-aware hysteresis: proactive acts early on a small
            # cost gap (0.92 ≈ 8% improvement), reactive/degraded/fault
            # keep the strict 0.7 (30%). See deploy.py for the rationale.
            hyst = 0.92 if trigger == 'proactive' else 0.7
            switched = executor.push_path(
                new_path, processor.id_map_reverse,
                processor.port_map, verbose=False,
                cost=cur_reroute_cost, edge_index=data.edge_index,
                hysteresis=hyst, allow_fault_override=force,
                flow=key)

            if switched:
                reroutes += 1
                # ---- sequential awareness: update the load tally so the
                # NEXT flow's reroute sees the true picture.
                #   RELEASE the old path  -> the link this flow LEFT loses
                #                            its load, so its cost DROPS
                #                            (e.g. s3→s6 gets cheaper).
                #   COMMIT the new path   -> the link this flow moved ONTO
                #                            gains load, so its cost RISES
                #                            (e.g. s8→s11 gets dearer).
                # Then recompute the cost map. This stops flows from
                # swapping onto each other's just-vacated / just-loaded
                # paths (the thundering herd).
                move_bw = this_tp if this_tp > 0 else next_flow_bw
                try:
                    coordinator.release_path(old_path, move_bw)
                    coordinator.commit_path(new_path, move_bw)
                    cur_reroute_cost = coordinator.adjust_costs(
                        base_cost, next_flow_bw)
                except Exception:
                    # if the coordinator can't update, fall back to the
                    # original cost map (still correct, just not
                    # sequentially aware) — never break the reroute.
                    cur_reroute_cost = reroute_cost
                icon = {'proactive': '🔮', 'reactive': '⚠️',
                        'degraded': '🩹',
                        'fault': '💔'}.get(trigger, '🔄')
                ostr = "→".join(f"s{n+1}" for n in old_path)
                nstr = "→".join(f"s{n+1}" for n in new_path)
                print(
                    f"  [Reroute {icon}] ep{ep} ({trigger}) "
                    f"{key.label()} ({this_tp:.1f}Mbps) "
                    f"| {ostr} → {nstr}"
                )
                episode_paths.append((src, dst, new_path, new_cost))

        # LEARN EVERY EPISODE. Before, an episode with no new/rerouted flow
        # was skipped entirely (no reward, no learning) — in a 1000-episode
        # run only 154 episodes learned. The network state and the actor's
        # prices still exist on those polls, so we score the flows that
        # are already active on their current paths. If nothing is active,
        # the per-edge pricing lesson (price each link by its risk) still
        # applies, with an empty path list.
        learn_src = 'new/reroute'
        if not episode_paths:
            learn_src = 'active'
            for k_, p_ in executor.active_flows.items():
                episode_paths.append((k_.src, k_.dst, p_, 0.0))
        if not episode_paths:
            learn_src = 'idle'

        # representative path (kept for logging only)
        if episode_paths:
            src, dst, path, total_cost = episode_paths[-1]
        else:
            src, dst, path, total_cost = None, None, [], 0.0
        pressure = coordinator.pressure_summary()

        # ---- measure per-pair throughput for the SUMMARY (ONOS only) ----
        # This is for reporting; the control loop + reward use per-link
        # current_tp from the parser. measure_pair_tp samples ONOS flow
        # byte-counters window_s apart. The sleep IS the episode window.
        flow_tp_measured = flow_monitor.measure_pair_tp(
            processor, window_s=poll_interval)
        avg_tp_measured  = flow_monitor.get_avg_tp(flow_tp_measured)

        # ---- Step 5 — NEXT STATE (critic bootstrap) ----
        try:
            next_data     = processor.get_gnn_state()
            next_raw_edge = processor.last_raw_edge_attr
        except Exception as e:
            print(f"[Train] ep{ep} next state error: {e}")
            continue
        _, next_edge_emb = gnn(next_data)

        # ---- Step 6 — REWARD (baseline-relative, raw) ----
        all_paths  = [p for _, _, p, _ in episode_paths]
        raw_reward = reward_calc.compute(
            edge_attr_raw     = raw_edge,
            action            = action,
            paths             = all_paths,
            edge_index        = data.edge_index,
            pressure          = pressure,
            reliability_penalty = reliability_penalty,
        )

        # ---- CENTER the reward before learning ----
        # subtract the recent running mean so the signal is ~zero-mean.
        # this stops the critic's value target from inflating (the cause
        # of the rising critic loss + actor pinned at -1.0 last run).
        baseline_r      = knowledge.get_avg_reward(last_n=50)
        centered_reward = raw_reward - baseline_r

        # ---- Step 7 — LEARN (per-edge reward credit assignment) ----
        # The reward calculator produced a scalar (raw_reward, logged) AND
        # a PER-EDGE reward vector (last_per_edge_reward) carrying each
        # edge's own good/bad signal. We center the per-edge vector by the
        # same baseline and pass it to the agent, whose critic trains each
        # edge's value on its OWN reward — solving credit assignment so the
        # agent learns which edge priced well vs badly, instead of sharing
        # one scalar across all 42 edges.
        per_edge_reward = getattr(
            reward_calc, 'last_per_edge_reward', None)
        if per_edge_reward is not None:
            per_edge_reward = per_edge_reward - baseline_r

        # each link's TRUE risk (same definition the reward uses); the agent
        # uses it to balance risky vs calm links in its update. Down links
        # are marked -1: their cost is hard-overridden, nothing to learn.
        link_risk = reward_calc.last_health.clone()   # health cost [0,1]
        link_risk = torch.where(raw_edge[:, 5] > 0.5,
                                torch.full_like(link_risk, -1.0), link_risk)
        critic_loss, actor_loss = agent.update(
            edge_emb.detach(), action.detach(),
            centered_reward, next_edge_emb.detach(), step=ep,
            per_edge_reward=per_edge_reward, risk=link_risk)

        # ---- EVALUATION LOG (no effect on learning) ----
        bd = reward_calc.last_breakdown
        log_episode({
            'ep'         : ep,
            'new_flows'  : len(planned_demands),
            'reroutes'   : reroutes,
            'rl_max'     : round(pressure.get('max_pressure', 0.0), 4),
            'max_util'   : round(float(raw_edge[:, 2].max()), 4),
            'n_congested': int(congested.sum()),
            **{k: bd.get(k) for k in REWARD_PARTS},
            **gap_row,
            'health_corr': health_corr(a_det, reward_calc.last_health,
                                       raw_edge),
            'learn_src'  : learn_src,
        })
        # freeze this state (inputs + the new-flow demands) so every
        # checkpoint can later be replayed on EXACTLY the same situations
        if planned_demands:
            eval_states.append({
                'ep'             : ep,
                'data'           : data,
                'raw_edge'       : raw_edge.clone(),
                'congestion_bias': dict(congestion_bias)
                                   if isinstance(congestion_bias, dict)
                                   else congestion_bias,
                'reliability_pen': reliability_penalty.clone()
                                   if torch.is_tensor(reliability_penalty)
                                   else reliability_penalty,
                'capacity_map'   : dict(processor.link_capacities),
                'id_map_reverse' : dict(processor.id_map_reverse),
                'demands'        : list(planned_demands),
            })
            eval_states = eval_states[-MAX_EVAL_STATES:]

        # ---- Step 8 — REMEMBER (log the RAW reward) ----
        knowledge.update(
            episode       = ep,
            reward        = raw_reward,
            path          = all_paths,
            total_cost    = total_cost,
            edge_attr_raw = raw_edge,
            congested     = congested,
            edge_index    = data.edge_index,
            src           = src,
            dst           = dst,
        )

        # ---- Step 9 — LOGGING ----
        if ep % 10 == 0 or reroutes > 0:
            avg_reward = knowledge.get_avg_reward(last_n=10)
            actor_str  = (f"{actor_loss:>7.4f}"
                          if actor_loss is not None else "   skip")
            flows_str  = " ".join(
                f"s{s+1}→s{d+1}"
                for s, d, _, _ in episode_paths)
            reroute_str = f" [R:{reroutes}]" if reroutes > 0 else ""
            print(
                f"{ep:>5} | {flows_str:<35.35} | {raw_reward:>8.4f} | "
                f"{avg_reward:>8.4f} | {int(congested.sum()):>4} | "
                f"{pressure['max_pressure']:>6.3f} | "
                f"{critic_loss:>7.4f} | {actor_str} | "
                f"{pair_source:<8}{reroute_str}"
            )

        if ep % 50 == 0:
            flow_monitor.summary(
                executor.active_flows, flow_tp=flow_tp_measured)
            print(f"  [Reward parts] {reward_calc.last_breakdown}")
            # show the least-reliable links (reliability memory at work)
            worst = sorted(
                knowledge.reliability.items(),
                key=lambda kv: kv[1])[:5]
            if worst:
                wstr = ", ".join(
                    f"s{u+1}→s{v+1}:{r:.2f}"
                    for (u, v), r in worst)
                print(f"  [Reliability] least reliable: {wstr}")

        if ep % save_interval == 0 and ep > 0:
            agent.save()
            knowledge.save()
            save_checkpoint(agent, gnn, ep)
            save_eval_states(eval_states)
            print(f"[Train] Saved ep {ep} ✅ (+ checkpoint, "
                  f"{len(eval_states)} eval states)")

        # convergence = the smoothed reward has PLATEAUED (stopped
        # rising), compared window-over-window. drift < 0.10 between the
        # last two 50-episode windows means the policy has stabilised.
        # min_episodes is high so it trains a good while before it can
        # early-stop — we want a real plateau, not an early flat patch.
        # EARLY STOP is OFF by default: the total reward is mostly decided
        # by the traffic (low_loss, credit ...), so it flattens long before
        # the PRICING has been learned — a flat reward is not "done".
        # Training now runs all `episodes`.
        if EARLY_STOP and knowledge.is_converged(
                last_n=50, threshold=0.10, min_episodes=300):
            print(f"\n[Train] Converged (reward plateaued) at ep {ep} ✅")
            break

    # ================================================
    # END
    # ================================================
    agent.save()
    knowledge.save()
    save_checkpoint(agent, gnn, ep)
    save_eval_states(eval_states)
    knowledge.summary()
    print("\n[Train] Training complete ✅")


if __name__ == "__main__":
    train()
