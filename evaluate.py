#!/usr/bin/env python3
"""
evaluate.py — evaluate what the RL learned and how the system performs.

Runs OFFLINE on files train.py writes — no ONOS / Mininet needed:
    knowledge/train_log.csv     one row per training episode
    knowledge/eval_states.pt    frozen network states + new-flow demands
    models/ckpt/epNNNN/         actor/critic/gnn saved at each checkpoint

PART 1 — what the actor learned, from the training log
          (python3 evaluate.py log)
    1b  pricing gap: price on risky links minus price on calm links
    1c  health pricing: correlation of price with each link's health cost

PART 2 — fixed replay  (python3 evaluate.py replay)
    Training reward is noisy because every episode has different traffic.
    Here EVERY checkpoint is replayed on EXACTLY the same frozen states,
    so differences come from the policy only. Per checkpoint we compare
    the RL routing (GNN + actor + safe layer + load-aware coordinator +
    Dijkstra, as in training) against:
      SP     — naive shortest hop count
      no-RL  — the SAME pipeline but with a flat action (0.5 everywhere),
               i.e. everything except the learned pricing. RL vs no-RL
               isolates what the LEARNING adds.
    Metrics: peak link pressure, top-3 average pressure, and load spread
    (sum of squared pressures over all links; lower = more even).
    "Opportunity" states = SP would push some link to pressure >= 0.6
    (decided by the baseline, so the split cannot favour the RL).

    The ep0000 checkpoint is the model before this training run, so
    ep0000 -> last shows the effect of training on identical situations,
    with a bootstrap 95% confidence interval.

PART 3 — proactive precision / recall  (python3 evaluate.py precision)
    Uses knowledge/decision_log/ written by deploy.py (DECISION_LOG=True).
    Question: when the controller raised a PROACTIVE warning, was
    congestion really coming?
      event      = one BUSY PERIOD of a link: from its first warning (or
                   first crossing of TARGET) until util drops below CALM
                   (0.55). Re-flags / re-crossings inside it are the same
                   event, so a link hovering near the line counts once.
      warning    = a busy period that starts with a 'proactive' flag
      correct    = within the next H polls the link reaches the
                   near-saturation line (util >= TARGET, 0.85 = the
                   safe layer's proactive ceiling — what proactive is
                   meant to prevent)
      false alarm= it never got there (it calmed down by itself)
      missed     = a link reached TARGET with NO proactive warning in the
                   H polls before
    precision = correct / (correct + false alarms)
    recall    = correct / (correct + missed)
    Reroute precision = the same test for every proactive REROUTE.

    The catch: a successful proactive reroute REMOVES the load, so the
    link never saturates and would look like a false alarm. So we judge
    each link by its WOULD-BE utilisation: what we observed PLUS the flows
    the controller moved off it since the warning (their measured rate /
    link capacity). That assumes a moved flow would have kept its rate —
    an approximation, stated as such.

Run all (default):  python3 evaluate.py
Outputs: results/*.csv and results/*.png for the report.
"""

import csv
import glob
import io
import os
import random
import sys

import torch

RESULTS = './results/'
TRAIN_LOG = './knowledge/train_log.csv'
EVAL_STATES = './knowledge/eval_states.pt'
CKPT_DIR = './models/ckpt/'
OPPORTUNITY_PRESSURE = 0.6      # congested-state threshold for Part 2
WINDOW = 50                     # episodes per window in part 1
TIE = 1e-3                      # |difference| below this counts as a tie

# chart colours (validated categorical slots 1-2 + neutral ink)
C_BLUE, C_ORANGE = '#2a78d6', '#eb6834'
C_SURF, C_INK, C_INK2, C_GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'


# ----------------------------------------------------------------------
# small stats helpers
# ----------------------------------------------------------------------

def mean(xs):
    return sum(xs) / len(xs) if xs else float('nan')


def wtl(xs):
    """(wins, ties, losses) for a list of RL-minus-baseline differences."""
    w = sum(1 for x in xs if x > TIE)
    l = sum(1 for x in xs if x < -TIE)
    return w, len(xs) - w - l, l


def bootstrap_ci(xs, n=2000, seed=0):
    """95% CI of the mean by resampling (no normality assumption)."""
    if len(xs) < 2:
        return float('nan'), float('nan')
    rng = random.Random(seed)
    k = len(xs)
    ms = sorted(sum(rng.choice(xs) for _ in range(k)) / k
                for _ in range(n))
    return ms[int(0.025 * n)], ms[int(0.975 * n) - 1]


def fmt(x, nd=4):
    return 'n/a' if x != x else f"{x:+.{nd}f}"


def _style(ax, title, ylabel, xlabel):
    ax.set_facecolor(C_SURF)
    ax.set_title(title, color=C_INK, fontsize=11, loc='left')
    ax.set_ylabel(ylabel, color=C_INK2, fontsize=9)
    ax.set_xlabel(xlabel, color=C_INK2, fontsize=9)
    ax.tick_params(colors=C_INK2, labelsize=8)
    ax.grid(axis='y', color=C_GRID, linewidth=0.8)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(C_GRID)


def _plt():
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        print("  (matplotlib not installed — skipping charts: "
              "pip install matplotlib)")
        return None


# ----------------------------------------------------------------------
# PART 1 — training log
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# PART 1b — pricing gap (did the actor learn to price risky links higher?)
# ----------------------------------------------------------------------

def analyse_gap(path=TRAIN_LOG):
    """
    Uses the per-episode gap columns train.py logs (deterministic actor,
    no exploration noise):
      gap_risk = price on RISKY links - price on CALM links, with the
                 REWARD's own risk definition (what it teaches)
      gap      = the [RL-learn] definition (congested/down/unreliable vs
                 calm)
    Learning = the gap starts near 0 and rises clearly above it.
    """
    if not os.path.exists(path):
        return
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            if 'gap_risk' not in r:
                print("\n[gap] this train_log.csv has no gap columns "
                      "(older train.py) — retrain with the new version.")
                return
            try:
                rows.append({
                    'ep': int(r['ep']),
                    'gap_risk': float(r['gap_risk'])
                    if r['gap_risk'] != '' else None,
                    'gap': float(r['gap']) if r['gap'] != '' else None,
                })
            except ValueError:
                continue
    if not rows:
        return

    windows = []
    start = rows[0]['ep']
    while start <= rows[-1]['ep']:
        sel = [r for r in rows if start <= r['ep'] < start + WINDOW]
        gr = [r['gap_risk'] for r in sel if r['gap_risk'] is not None]
        gu = [r['gap'] for r in sel if r['gap'] is not None]
        if sel:
            windows.append({'window_start': start,
                            'n_risk': len(gr), 'gap_risk': mean(gr),
                            'n_unhealthy': len(gu), 'gap': mean(gu)})
        start += WINDOW

    print("\n================ PART 1b: pricing gap ================")
    print("actor price on risky links minus price on calm links "
          "(0 = no difference, >0 = risky priced higher)")
    print(f"  {'episodes':>11} | {'gap (reward def)':>16} | "
          f"{'gap ([RL-learn] def)':>20}")
    for wd in windows:
        print(f"  {wd['window_start']:>4}-{wd['window_start'] + WINDOW - 1:<6}"
              f"| {fmt(wd['gap_risk'], 3):>10} (n={wd['n_risk']:<3})"
              f"| {fmt(wd['gap'], 3):>10} (n={wd['n_unhealthy']:<3})")

    # first vs last window (each with its own 95% CI)
    def win_vals(w0, key):
        return [r[key] for r in rows
                if w0 <= r['ep'] < w0 + WINDOW and r[key] is not None]
    first = next((w for w in windows if w['n_risk']), None)
    last = next((w for w in reversed(windows) if w['n_risk']), None)
    if first and last and first is not last:
        a = win_vals(first['window_start'], 'gap_risk')
        b = win_vals(last['window_start'], 'gap_risk')
        la, ha = bootstrap_ci(a)
        lb, hb = bootstrap_ci(b)
        print(f"\n  first window: {fmt(mean(a), 3)}  95% CI "
              f"[{fmt(la, 3)}, {fmt(ha, 3)}]")
        print(f"  last window : {fmt(mean(b), 3)}  95% CI "
              f"[{fmt(lb, 3)}, {fmt(hb, 3)}]")
        if lb == lb and lb > 0 and lb > ha:
            print("  -> the actor LEARNED to price risky links higher "
                  "(last CI above 0 and above the first CI)")
        elif lb == lb and lb > 0:
            print("  -> risky links priced higher at the end, but the "
                  "change from the start is not clear-cut")
        else:
            print("  -> no clear learned gap")

    os.makedirs(RESULTS, exist_ok=True)
    with open(f"{RESULTS}pricing_gap.csv", 'w', newline='') as f:
        w_ = csv.DictWriter(f, fieldnames=list(windows[0].keys()))
        w_.writeheader()
        w_.writerows(windows)

    plt = _plt()
    if plt is None:
        return
    xs = [wd['window_start'] + WINDOW / 2 for wd in windows]
    fig, ax = plt.subplots(figsize=(7, 3.6), facecolor=C_SURF)
    ax.axhline(0, color=C_INK2, linewidth=0.8)
    ax.plot(xs, [wd['gap_risk'] for wd in windows], color=C_BLUE,
            linewidth=2, marker='o', markersize=5,
            label="reward's risk definition")
    ax.plot(xs, [wd['gap'] for wd in windows], color=C_ORANGE,
            linewidth=2, marker='o', markersize=5,
            label='[RL-learn] definition')
    _style(ax, 'Learned pricing gap: risky minus calm links',
           'price gap (action)', f'training episode ({WINDOW}-episode '
           f'windows)')
    ax.legend(frameon=False, fontsize=8, labelcolor=C_INK2)
    fig.tight_layout()
    fig.savefig(f"{RESULTS}pricing_gap.png", dpi=160)
    print(f"\n  saved {RESULTS}pricing_gap.png, {RESULTS}pricing_gap.csv")


# ----------------------------------------------------------------------
# PART 1c — health pricing (the simplified reward's main lesson)
# ----------------------------------------------------------------------

def analyse_health(path=TRAIN_LOG):
    """
    health_corr = correlation between the actor's price and each link's
    HEALTH COST (load, congestion, loss, instability, reliability) in one
    episode. 0 = price ignores health; >0 = busier/shakier links priced
    higher. Unlike the risky-vs-calm gap, this works on a QUIET network,
    because link loads always differ.
    """
    if not os.path.exists(path):
        return
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            if 'health_corr' not in r:
                return                     # older train.py log
            if r['health_corr'] not in ('', None):
                rows.append((int(r['ep']), float(r['health_corr'])))
    if not rows:
        return
    windows = []
    start = rows[0][0]
    while start <= rows[-1][0]:
        v = [c for ep, c in rows if start <= ep < start + WINDOW]
        if v:
            windows.append({'window_start': start, 'n': len(v),
                            'health_corr': mean(v)})
        start += WINDOW
    print("\n================ PART 1c: health pricing ================")
    print("correlation of price with link health cost "
          "(0 = ignores health, >0 = unhealthier links priced higher)")
    for wd in windows:
        print(f"  {wd['window_start']:>4}-{wd['window_start'] + WINDOW - 1:<6}"
              f"| {fmt(wd['health_corr'], 3):>8} (n={wd['n']})")
    first = [c for ep, c in rows if ep < rows[0][0] + WINDOW]
    last = [c for ep, c in rows if ep >= rows[-1][0] - WINDOW + 1]
    la, ha = bootstrap_ci(first)
    lb, hb = bootstrap_ci(last)
    print(f"\n  first window: {fmt(mean(first), 3)}  95% CI "
          f"[{fmt(la, 3)}, {fmt(ha, 3)}]")
    print(f"  last window : {fmt(mean(last), 3)}  95% CI "
          f"[{fmt(lb, 3)}, {fmt(hb, 3)}]")
    if lb == lb and lb > 0 and (ha != ha or lb > ha):
        print("  -> the actor LEARNED to price links by health "
              "(last CI above 0 and above the first)")
    elif lb == lb and lb > 0:
        print("  -> prices follow health at the end, but the change from "
              "the start is not clear-cut")
    else:
        print("  -> no clear health pricing learned")

    os.makedirs(RESULTS, exist_ok=True)
    with open(f"{RESULTS}health_pricing.csv", 'w', newline='') as f:
        w_ = csv.DictWriter(f, fieldnames=list(windows[0].keys()))
        w_.writeheader()
        w_.writerows(windows)
    plt = _plt()
    if plt is None:
        return
    fig, ax = plt.subplots(figsize=(7, 3.6), facecolor=C_SURF)
    ax.axhline(0, color=C_INK2, linewidth=0.8)
    ax.plot([wd['window_start'] + WINDOW / 2 for wd in windows],
            [wd['health_corr'] for wd in windows], color=C_BLUE,
            linewidth=2, marker='o', markersize=5)
    _style(ax, 'Learned health pricing: price vs link health cost',
           'correlation', f'training episode ({WINDOW}-episode windows)')
    fig.tight_layout()
    fig.savefig(f"{RESULTS}health_pricing.png", dpi=160)
    print(f"\n  saved {RESULTS}health_pricing.png, "
          f"{RESULTS}health_pricing.csv")


# ----------------------------------------------------------------------
# PART 2 — fixed replay of checkpoints
# ----------------------------------------------------------------------

def _pressures(coord):
    used = coord.current_tp + coord.committed
    p = (used / (coord.capacity + 1e-6)).clamp(0.0, 2.0)
    top = sorted(p.tolist(), reverse=True)[:3]
    # (peak, top-3 average, load spread = sum of squared pressures)
    return p.max().item(), sum(top) / len(top), (p ** 2).sum().item()


def _route(state, base_cost, load_aware=True):
    """Route the state's demands under base_cost; return (peak, top3)."""
    from flow_coordinator import FlowCoordinator
    from dijkstra import dijkstra
    data = state['data']
    coord = FlowCoordinator(
        edge_index=data.edge_index, raw_edge_attr=state['raw_edge'],
        capacity_map=state['capacity_map'],
        id_map_reverse=state['id_map_reverse'], verbose=False)
    for s, d, bw in state['demands']:
        cost = coord.adjust_costs(base_cost, bw) if load_aware \
            else base_cost
        path, _ = dijkstra(
            num_nodes=data.x.shape[0], edge_index=data.edge_index,
            costs=cost, src=s, dst=d,
            id_map_reverse=state['id_map_reverse'] if load_aware else None)
        if path:
            coord.commit_path(path, bw)
    return _pressures(coord)


def _eval_checkpoint(ckpt, states, safe, sp_cache, norl_cache):
    from map import GNN
    from agent import Agent
    gnn = GNN(node_dim=2, edge_dim=16, hidden_dim=32)
    gnn.load_state_dict(torch.load(f"{ckpt}gnn.pth"))
    agent = Agent(emb_dim=32)
    agent.actor.load_state_dict(torch.load(f"{ckpt}actor.pth"))
    gnn.eval()
    agent.actor.eval()

    out = []
    with torch.no_grad():
        for i, st in enumerate(states):
            data = st['data']
            _, emb = gnn(data)
            action = agent.select_action(emb)
            cost, _, _ = safe(action, st['raw_edge'], data.edge_index,
                              st['congestion_bias'],
                              reliability_penalty=st['reliability_pen'])
            rl = _route(st, cost)
            if i not in sp_cache:
                sp_cache[i] = _route(
                    st, torch.ones(data.edge_index.shape[1]),
                    load_aware=False)
                flat = torch.full_like(action, 0.5)
                fcost, _, _ = safe(flat, st['raw_edge'], data.edge_index,
                                   st['congestion_bias'],
                                   reliability_penalty=st['reliability_pen'])
                norl_cache[i] = _route(st, fcost)
            sp, nr = sp_cache[i], norl_cache[i]
            out.append({
                'opp': sp[0] >= OPPORTUNITY_PRESSURE,
                'vs_sp': sp[0] - rl[0],          # peak-pressure reduction
                'vs_sp_top3': sp[1] - rl[1],
                'vs_norl': nr[0] - rl[0],
                'vs_norl_top3': nr[1] - rl[1],
                # load SPREAD: >0 = RL spread the
                # load more evenly
                'spread_vs_sp': sp[2] - rl[2],
                'spread_vs_norl': nr[2] - rl[2],
            })
    return out


def replay():
    from safe_learning import SafeLearning
    if not os.path.exists(EVAL_STATES):
        print(f"[replay] {EVAL_STATES} not found — run train.py "
              f"(new version) first.")
        return
    states = torch.load(EVAL_STATES, weights_only=False)
    ckpts = sorted(glob.glob(f"{CKPT_DIR}ep*/"))
    if not states or not ckpts:
        print("[replay] need eval states and at least one checkpoint.")
        return
    n_opp = None
    safe = SafeLearning()
    sp_cache, norl_cache = {}, {}
    rows, per_ckpt = [], {}
    print("\n================ PART 2: fixed replay ================")
    print(f"{len(states)} frozen states x {len(ckpts)} checkpoints")
    for ck in ckpts:
        ep = int(os.path.basename(ck.rstrip('/'))[2:])
        res = _eval_checkpoint(ck, states, safe, sp_cache, norl_cache)
        per_ckpt[ep] = res
        opp = [r for r in res if r['opp']]
        n_opp = len(opp)
        w, t, l = wtl([r['vs_sp'] for r in opp])
        rows.append({
            'checkpoint_ep': ep,
            'states': len(res),
            'opportunity_states': len(opp),
            'vs_sp_all': mean([r['vs_sp'] for r in res]),
            'vs_sp_opp': mean([r['vs_sp'] for r in opp]),
            'vs_sp_top3_opp': mean([r['vs_sp_top3'] for r in opp]),
            'vs_norl_opp': mean([r['vs_norl'] for r in opp]),
            'vs_norl_top3_opp': mean([r['vs_norl_top3'] for r in opp]),
            'win_rate_vs_sp_opp': (w / len(opp)) if opp else float('nan'),
            'spread_vs_sp_all': mean([r['spread_vs_sp'] for r in res]),
            'spread_vs_norl_all': mean([r['spread_vs_norl'] for r in res]),
        })

    print(f"opportunity states: {n_opp} of {len(states)}\n")
    print(f"  {'ckpt':>6} | {'vs SP all':>9} | {'vs SP opp':>9} | "
          f"{'top3 opp':>8} | {'vs noRL':>8} | {'win %':>5}")
    for r in rows:
        wr = r['win_rate_vs_sp_opp']
        print(f"  ep{r['checkpoint_ep']:<4} | {fmt(r['vs_sp_all'], 3):>9} | "
              f"{fmt(r['vs_sp_opp'], 3):>9} | "
              f"{fmt(r['vs_sp_top3_opp'], 3):>8} | "
              f"{fmt(r['vs_norl_opp'], 3):>8} | "
              f"{'n/a' if wr != wr else f'{100 * wr:.0f}':>5}")

    # LOAD SPREAD on ALL states — works even when
    # nothing is congested: >0 = RL spreads the load more evenly
    print("\n  load spread (sum of squared pressures), ALL states — "
          ">0 = RL spreads load better:")
    print(f"  {'ckpt':>6} | {'vs SP':>8} | {'vs noRL':>8}")
    for r in rows:
        print(f"  ep{r['checkpoint_ep']:<4} | "
              f"{fmt(r['spread_vs_sp_all'], 4):>8} | "
              f"{fmt(r['spread_vs_norl_all'], 4):>8}")
    last_res = per_ckpt[max(per_ckpt)]
    for key, name in (('spread_vs_sp', 'shortest path'),
                      ('spread_vs_norl', 'same pipeline without RL')):
        vals = [r[key] for r in last_res]
        lo, hi = bootstrap_ci(vals)
        verdict = ("SIGNIFICANTLY better" if lo > 0 else
                   "SIGNIFICANTLY worse" if hi < 0 else
                   "not significantly different") if lo == lo else "n/a"
        print(f"  final model vs {name}: {fmt(mean(vals))}  95% CI "
              f"[{fmt(lo)}, {fmt(hi)}] -> {verdict}")

    # before vs after training on IDENTICAL states (paired)
    first, last = min(per_ckpt), max(per_ckpt)
    if first != last:
        a = per_ckpt[first]
        b = per_ckpt[last]
        diff = [bb['vs_sp'] - aa['vs_sp']
                for aa, bb in zip(a, b) if aa['opp']]
        lo, hi = bootstrap_ci(diff)
        print(f"\ntraining effect ep{first} -> ep{last} "
              f"(opportunity states, paired):")
        print(f"  change in peak-pressure reduction vs SP: {fmt(mean(diff))}  "
              f"95% CI [{fmt(lo)}, {fmt(hi)}]")
        if lo == lo:
            verdict = ("SIGNIFICANT improvement" if lo > 0 else
                       "SIGNIFICANT drop" if hi < 0 else
                       "not significant (CI contains 0)")
            print(f"  -> {verdict}")

    os.makedirs(RESULTS, exist_ok=True)
    with open(f"{RESULTS}eval_checkpoints.csv", 'w', newline='') as f:
        w_ = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w_.writeheader()
        w_.writerows(rows)

    plt = _plt()
    if plt is None:
        return
    xs = [r['checkpoint_ep'] for r in rows]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 6), sharex=True,
                                 facecolor=C_SURF)
    a1.axhline(0, color=C_INK2, linewidth=0.8)
    a1.plot(xs, [r['vs_sp_opp'] for r in rows], color=C_BLUE,
            linewidth=2, marker='o', markersize=5,
            label='vs shortest path')
    a1.plot(xs, [r['vs_norl_opp'] for r in rows], color=C_ORANGE,
            linewidth=2, marker='o', markersize=5,
            label='vs same pipeline without RL')
    _style(a1, 'Fixed-state evaluation of each checkpoint',
           'peak-pressure reduction', '')
    a1.legend(frameon=False, fontsize=8, labelcolor=C_INK2)
    a2.plot(xs, [100 * r['win_rate_vs_sp_opp'] for r in rows],
            color=C_BLUE, linewidth=2, marker='o', markersize=5)
    a2.set_ylim(0, 100)
    _style(a2, 'RL better than shortest path (opportunity states)',
           'win rate (%)', 'checkpoint (training episode)')
    fig.tight_layout()
    fig.savefig(f"{RESULTS}eval_checkpoints.png", dpi=160)
    print(f"\n  saved {RESULTS}eval_checkpoints.png, "
          f"{RESULTS}eval_checkpoints.csv")


# ----------------------------------------------------------------------
# PART 3 — proactive precision / recall
# ----------------------------------------------------------------------

DECISION_DIR = './knowledge/decision_log/'
TARGET  = 0.85     # near-saturation line (safe_learning proactive_ceiling)
HORIZON = 10       # polls to wait for the outcome (~20 s at 2 s polls)
CALM    = 0.55     # util below this ends a busy period (= deploy.py
                   # RepeatWarningFilter.CALM): one busy period = one event
# ONOS link statistics lag ~5 s (= ~3 polls of 2 s): for a few polls after
# a reroute the measured util STILL contains the moved flow, so its load is
# added back ("would-be" util) only from STATS_LAG polls after the reroute
# — adding it at once counted the flow twice (and showed a 0 s lead time).
STATS_LAG = 3


def _clean_rows(path):
    """CSV rows of `path`, tolerating damage from deploy.py being stopped
    mid-write (Ctrl+C / VM shutdown): NUL bytes are removed, and broken or
    half-written rows are skipped (counted and reported)."""
    with open(path, errors='replace') as f:
        text = f.read()
    nul = text.count('\0')
    rows = list(csv.DictReader(io.StringIO(text.replace('\0', ''))))
    return rows, nul


def _load_decisions():
    links, reroutes = {}, {}
    lp, rp = f"{DECISION_DIR}links.csv", f"{DECISION_DIR}reroutes.csv"
    if not os.path.exists(lp):
        return None, None
    rows, nul = _clean_rows(lp)
    bad = 0
    for r in rows:
        try:
            e, st = (int(r['u']), int(r['v'])), int(r['step'])
            util, cap, t = float(r['util']), float(r['cap']), float(r['t'])
            reason = r['reason']
            if not r['run'] or reason is None:
                raise ValueError
        except (TypeError, ValueError, KeyError):
            bad += 1
            continue
        run = links.setdefault(r['run'], {
            'util': {}, 'reason': {}, 'cap': {}, 't': {},
            'steps': set()})
        run['util'].setdefault(e, {})[st] = util
        run['reason'].setdefault(e, {})[st] = reason
        run['cap'][e] = cap or 10.0
        run['t'][st] = t
        run['steps'].add(st)
    if nul or bad:
        print(f"[precision] links.csv: removed {nul} NUL bytes, skipped "
              f"{bad} damaged rows (from deploy being stopped mid-write)")
    if os.path.exists(rp):
        rows, nul = _clean_rows(rp)
        bad = 0
        for r in rows:
            try:
                path_o = [int(x) for x in r['old_path'].split('-')]
                path_n = [int(x) for x in r['new_path'].split('-')]
                trig = []
                for item in filter(None, r['trigger_edges'].split(';')):
                    uv, reason = item.split(':')
                    u, v = uv.split('>')
                    trig.append(((int(u), int(v)), reason))
                rec = {
                    'step': int(r['step']), 'trigger': r['trigger'],
                    'flow': r['flow'],
                    'old': set(zip(path_o, path_o[1:])),
                    'new': set(zip(path_n, path_n[1:])),
                    'trig': trig,
                    'mbps': float(r['moved_mbps']) if r['moved_mbps']
                    else None,
                }
                if not r['run']:
                    raise ValueError
            except (TypeError, ValueError, KeyError, AttributeError):
                bad += 1
                continue
            reroutes.setdefault(r['run'], []).append(rec)
        if nul or bad:
            print(f"[precision] reroutes.csv: removed {nul} NUL bytes, "
                  f"skipped {bad} damaged rows")
    hp = f"{DECISION_DIR}holds.csv"
    holds = {}
    if os.path.exists(hp):
        rows, _ = _clean_rows(hp)
        for r in rows:
            try:
                edges = set()
                for item in filter(None, (r['edges'] or '').split(';')):
                    a, b = item.split('>')
                    edges.add((int(a), int(b)))
                if not r['run']:
                    raise ValueError
                holds.setdefault(r['run'], []).append(
                    {'step': int(r['step']), 'edges': edges,
                     'flow': r['flow']})
            except (TypeError, ValueError, KeyError, AttributeError):
                continue
    _load_decisions.holds = holds
    return links, reroutes


def _judge_run(L, R, target=None, H=()):
    target = TARGET if target is None else target
    util = L['util']
    def u(e, t):
        return util.get(e, {}).get(t, 0.0)
    def reason(e, t):
        return L['reason'].get(e, {}).get(t, 'none')
    last = max(L['steps'])

    # load the controller moved OFF each link (to rebuild would-be util)
    moved = {}
    for rr in R:
        for e in rr['old'] - rr['new']:
            m = rr['mbps']
            if m is None:     # unknown rate: estimate from the util drop
                s = rr['step']
                after = min(u(e, s + 1), u(e, s + 2))
                m = max(0.0, u(e, s) - after) * L['cap'].get(e, 10.0)
            moved.setdefault(e, []).append((rr['step'], m))

    def outcome(e, w):
        """(reached TARGET?, first step it did) using would-be util."""
        cap = L['cap'].get(e, 10.0)
        for t in range(w, w + HORIZON + 1):
            extra = sum(m for s, m in moved.get(e, [])
                        if w <= s and s + STATS_LAG <= t)
            if u(e, t) + extra / cap >= target:
                return True, t
        return False, None

    def peak(e, w):
        """highest would-be util in the outcome window."""
        cap = L['cap'].get(e, 10.0)
        return max(u(e, t) + sum(m for s, m in moved.get(e, [])
                                 if w <= s and s + STATS_LAG <= t) / cap
                   for t in range(w, w + HORIZON + 1))

    # ---- EVENT-LEVEL counting: one BUSY PERIOD = one event ----
    # A busy period on a link starts at its first proactive warning (or
    # quieted warning, or crossing of the target) and lasts until the link
    # goes CALM (util < CALM, the same line deploy.py's repeat filter
    # uses). Each period is judged ONCE:
    #   warned first and the link (would-be) reached target -> correct
    #   warned first but it never reached target in HORIZON  -> false alarm
    #   reached target with no proactive warning before      -> missed
    # Later flags / re-crossings inside the same period are the same event.
    tp = fp = fn = 0
    leads = []
    events = []       # per-event detail, printed under the table
    # DECISION accuracy per warning: did the controller do the right thing?
    #   reroute + link would have reached target  -> needed reroute
    #   reroute + it would not                    -> unnecessary reroute
    #   hold    + it did not reach target (burst ended by itself) -> correct
    #   hold    + it reached target               -> wrong hold
    dec = {'reroute_ok': 0, 'reroute_bad': 0, 'hold_ok': 0, 'hold_bad': 0}
    steps_all = range(min(L['steps']), last + 1)
    for e in L['reason']:
        busy = False
        for t in steps_all:
            ut, rt = u(e, t), reason(e, t)
            if busy and ut < CALM and rt not in ('proactive', 'quiet'):
                busy = False                     # period over
            if busy:
                continue
            if rt == 'proactive':
                busy = True
                if t + HORIZON > last:
                    continue                     # outcome not observed
                ok, t_hit = outcome(e, t)
                on_old = any(e in rr['old'] - rr['new'] for rr in R
                             if t <= rr['step'] <= t + HORIZON)
                on_new = any(e in rr['new'] - rr['old'] for rr in R
                             if t - HORIZON <= rr['step'] <= t)
                held = any(e in hh['edges'] for hh in H
                           if t - 2 <= hh['step'] <= t + HORIZON)
                moved_off = any(e in rr['old'] - rr['new'] for rr in R
                                if t - 2 <= rr['step'] <= t + HORIZON)
                if moved_off:
                    decision = 'reroute'
                elif held:
                    decision = 'hold'
                else:
                    decision = None          # nothing on the link to act on
                events.append({'edge': e, 'step': t, 'ok': ok,
                               'util0': ut, 'peak': peak(e, t),
                               'cap': L['cap'].get(e, 10.0),
                               'on_old': on_old, 'on_new': on_new,
                               'decision': decision,
                               'held_first': held and moved_off})
                if decision == 'reroute':
                    dec['reroute_ok' if ok else 'reroute_bad'] += 1
                elif decision == 'hold':
                    dec['hold_ok' if not ok else 'hold_bad'] += 1
                if ok:
                    tp += 1
                    if t_hit in L['t'] and t in L['t']:
                        leads.append(L['t'][t_hit] - L['t'][t])
                else:
                    fp += 1
            elif rt == 'quiet':
                # QUIETED warning (deploy.py RepeatWarningFilter) starting
                # a period: not counted — listed with what it WOULD score
                busy = True
                if t + HORIZON > last:
                    continue
                ok, _ = outcome(e, t)
                events.append({'edge': e, 'step': t, 'ok': ok, 'quiet': True,
                               'util0': ut, 'peak': peak(e, t),
                               'cap': L['cap'].get(e, 10.0),
                               'on_old': False, 'on_new': False})
            elif ut >= target and rt not in ('fault', 'degraded'):
                busy = True
                fn += 1
                handled = [rr['step'] for rr in R
                           if e in rr['old'] - rr['new'] and rr['step'] < t]
                events.append({'edge': e, 'step': t, 'missed': True,
                               'util0': ut, 'cap': L['cap'].get(e, 10.0),
                               'since_move': (t - max(handled))
                               if handled else None,
                               'reason_now': rt})

    rr_ok = rr_bad = 0
    for rr in R:
        if rr['trigger'] != 'proactive' or rr['step'] + HORIZON > last:
            continue
        pro = [e for e, r in rr['trig'] if r == 'proactive']
        if any(outcome(e, rr['step'])[0] for e in pro):
            rr_ok += 1
        else:
            rr_bad += 1
    return tp, fp, fn, rr_ok, rr_bad, leads, events, dec


def _print_events(run, events):
    """One line per proactive warning of a run: which link, how full it
    was when warned, the highest it got (would-be, i.e. as if the
    controller had not moved anything off it), and the verdict."""
    print(f"\n  events in {run}  (one per busy period; an early warning is "
          f"correct if the link reached {TARGET:.2f} within {HORIZON} polls)")
    if not events:
        print("    (no proactive warnings, nothing missed)")
    for ev in sorted(events, key=lambda x: x['step']):
        u, v = ev['edge']
        if ev.get('missed'):
            extra = (f"   [{ev['since_move']} polls after a flow was moved "
                     f"off it]" if ev['since_move'] is not None else '')
            if ev['reason_now'] in ('reactive', 'fault', 'degraded'):
                verdict = (f"CAUGHT by the {ev['reason_now']} alarm "
                           f"(sudden — no early warning)")
            else:
                verdict = "MISSED (no alarm at all)"
            print(f"    step {ev['step']:>4}  s{u + 1}->s{v + 1:<3} "
                  f"({ev['cap']:.0f} Mbps)  reached {ev['util0']:.2f} -> "
                  f"{verdict}" + extra)
            continue
        note = []
        if ev['on_old']:
            note.append('a flow was moved OFF it')
        if ev['on_new']:
            note.append('a flow was just moved ONTO it')
        if ev.get('quiet'):
            verdict = ("QUIETED (would have been "
                       f"{'correct' if ev['ok'] else 'a false alarm'})")
        else:
            verdict = 'CORRECT' if ev['ok'] else 'FALSE ALARM'
            if not ev['ok'] and not ev.get('decision'):
                verdict += ' (early warning only, no action taken)'
            d = ev.get('decision')
            if d == 'hold':
                verdict += ("  | HELD -> correct hold (burst ended by itself)"
                            if not ev['ok'] else
                            "  | HELD -> wrong hold (link did fill up)")
            elif d == 'reroute':
                verdict += ("  | REROUTED -> needed" if ev['ok'] else
                            "  | REROUTED -> unnecessary")
                if ev.get('held_first'):
                    verdict += " (after holding first)"
        print(f"    step {ev['step']:>4}  s{u + 1}->s{v + 1:<3} "
              f"({ev['cap']:.0f} Mbps)  util at warning "
              f"{ev['util0']:.2f}, peak {ev['peak']:.3f}  -> {verdict}"
              + (f"   [{', '.join(note)}]" if note else ''))
    q = [ev for ev in events if ev.get('quiet')]
    if q:
        bad = sum(not ev['ok'] for ev in q)
        print(f"    -> {len(q)} repeat warning(s) quieted by the filter; "
              f"{bad} of them would have been false alarms")


def _issues(L, R, target=None):
    """
    RECALL over every kind of real link ISSUE (not only congestion):
      congestion — the link reaches the target (would-be util, so a
                   problem PREVENTED by an early reroute still counts)
      fault      — the link went down
      degraded   — the link was losing packets while unstable
    An issue is CAUGHT if the controller raised the matching alarm for it:
      early   — a proactive warning before congestion arrived
      alarm   — the reactive / fault / degraded alarm on that link
    and MISSED if the link was in trouble with no alarm at all.
    One issue per busy period of a link (same CALM rule as precision); a
    fault / degraded event seen on both directions of a cable counts once.
    Returns (caught_early, caught_alarm, missed).
    """
    target = TARGET if target is None else target
    util = L['util']
    last = max(L['steps'])

    def u(e, t):
        return util.get(e, {}).get(t, 0.0)

    def reason(e, t):
        return L['reason'].get(e, {}).get(t, 'none')

    moved = {}
    for rr in R:
        for e in rr['old'] - rr['new']:
            if rr['mbps'] is not None:
                moved.setdefault(e, []).append((rr['step'], rr['mbps']))

    def would_reach(e, w):
        cap = L['cap'].get(e, 10.0)
        for t in range(w, min(w + HORIZON, last) + 1):
            extra = sum(m for s_, m in moved.get(e, [])
                        if w <= s_ and s_ + STATS_LAG <= t)
            if u(e, t) + extra / cap >= target:
                return True
        return False

    early = alarm = missed = 0
    seen_cable = []                       # (cable, kind, step) already counted
    for e in L['reason']:
        busy = False
        for t in range(min(L['steps']), last + 1):
            ut, rt = u(e, t), reason(e, t)
            if busy and ut < CALM and rt not in ('fault', 'degraded',
                                                 'proactive', 'quiet'):
                busy = False
            if busy:
                continue
            if rt in ('fault', 'degraded'):
                busy = True
                cable = tuple(sorted(e))
                if any(c == cable and k == rt and abs(st - t) <= 3
                       for c, k, st in seen_cable):
                    continue                  # other direction, same event
                seen_cable.append((cable, rt, t))
                alarm += 1
            elif rt in ('proactive', 'quiet') and would_reach(e, t):
                busy = True
                early += 1                    # warned before it arrived
            elif ut >= target:
                busy = True
                if any(reason(e, x) in ('proactive', 'quiet')
                       for x in range(t - HORIZON, t + 1)):
                    early += 1
                elif rt in ('reactive', 'fault', 'degraded'):
                    alarm += 1                # sudden: caught when it hit
                else:
                    missed += 1
    return early, alarm, missed


def _check_reroutes(L, R):
    """Every NON-proactive reroute of a run, checked against the logged
    state of the link it left at that moment: fault -> the link was down,
    degraded -> flagged degraded, reactive -> busy (reactive flag or util
    above 0.70). Returns (count per trigger, justified, total). Proactive
    reroutes are judged by their outcome in _judge_run instead."""
    cnt = {'fault': 0, 'degraded': 0, 'reactive': 0, 'proactive': 0}
    ok = n = 0
    for rr in R:
        trig = rr['trigger'] if rr['trigger'] in cnt else 'reactive'
        cnt[trig] += 1
        if trig == 'proactive':
            continue
        n += 1
        st = rr['step']

        def why(e):
            rs = [L['reason'].get(e, {}).get(x, 'none') for x in (st - 1, st)]
            us = [L['util'].get(e, {}).get(x, 0.0) for x in (st - 1, st)]
            if trig == 'fault':
                return 'fault' in rs
            if trig == 'degraded':
                return 'degraded' in rs
            return 'reactive' in rs or max(us) > 0.70
        if any(why(e) for e in rr['old'] - rr['new']):
            ok += 1
    return cnt, ok, n


def precision(only=None):
    """only: list of run-name prefixes (e.g. ['demo']) — the table and
    TOTAL then include just those runs, and each run's warnings are listed
    one by one."""
    links, reroutes = _load_decisions()
    print("\n============ PART 3: proactive precision / recall ============")
    if links is None:
        print(f"[precision] {DECISION_DIR}links.csv not found — run "
              f"deploy.py (DECISION_LOG = True) with traffic first.")
        return
    if only:
        links = {r: v for r, v in links.items()
                 if any(r.startswith(p) for p in only)}
        if not links:
            print(f"[precision] no runs start with {only}")
            return
    print(f"target = util >= {TARGET} within {HORIZON} polls of the "
          f"warning (would-be util, see header)")
    rows = []
    tot = [0, 0, 0, 0, 0]
    all_leads = []
    holds = getattr(_load_decisions, 'holds', {})
    details = []
    decs = []
    rtot = {'fault': 0, 'degraded': 0, 'reactive': 0, 'proactive': 0}
    rtot_ok = [0, 0]
    jt = {'TOTAL': (0, 0)}    # non-proactive reroutes: (justified, total)
    iss = {'TOTAL': (0, 0, 0)}  # issues: (caught early, caught by alarm, missed)
    for run in sorted(links):
        tp, fp, fn, ok, bad, leads, events, dec = _judge_run(
            links[run], reroutes.get(run, []), H=holds.get(run, []))
        details.append((run, events))
        decs.append((run, dec))
        for i, x in enumerate((tp, fp, fn, ok, bad)):
            tot[i] += x
        all_leads += leads
        cnt, j_ok, j_n = _check_reroutes(links[run], reroutes.get(run, []))
        # all reroutes: proactive ones judged by outcome (ok/bad), the
        # others by the link state they left
        r_ok, r_n = ok + j_ok, ok + bad + j_n
        for k in rtot:
            rtot[k] += cnt[k]
        rtot_ok[0] += r_ok
        rtot_ok[1] += r_n
        jt[run] = (j_ok, j_n)
        ie, ia, im = _issues(links[run], reroutes.get(run, []))
        iss[run] = (ie, ia, im)
        iss['TOTAL'] = tuple(a + b for a, b in zip(iss['TOTAL'],
                                                   (ie, ia, im)))
        jt['TOTAL'] = (jt['TOTAL'][0] + j_ok, jt['TOTAL'][1] + j_n)
        rows.append((run, tp, fp, fn, cnt, r_ok, r_n, leads))
    rows.append(('TOTAL', *tot[:3], rtot, rtot_ok[0], rtot_ok[1], all_leads))

    def ratio(a, b):
        return a / (a + b) if a + b else float('nan')

    def pct(x):
        return 'n/a' if x != x else f"{100 * x:.0f}%"

    dec_by_run = dict(decs)
    t_ = {'reroute_ok': 0, 'reroute_bad': 0, 'hold_ok': 0, 'hold_bad': 0}
    for _, d in decs:
        for k in t_:
            t_[k] += d[k]
    dec_by_run['TOTAL'] = t_

    def dec_counts(run):
        """ALL alarms acted on: proactive warnings (reroute / hold, judged
        by outcome) + fault / degraded / reactive alarms that led to a
        reroute (judged by the link state it left)."""
        d = dec_by_run[run]
        j_ok, j_n = jt[run]
        good = d['reroute_ok'] + d['hold_ok'] + j_ok
        return good, d['reroute_ok'] + d['hold_ok'] + d['reroute_bad'] + \
            d['hold_bad'] + j_n, d

    # ---------------- MAIN RESULT ----------------
    print("\n  MAIN RESULT (system level):")
    print("    decision precision = alarms that got the RIGHT action / all"
          " alarms acted on (every type)")
    print("        proactive: reroute when the link really would have filled,"
          " hold when it was a burst that ended by itself")
    print("        fault / degraded / reactive: reroute off a link that really"
          " was down / lossy / busy")
    print("    recall = real link issues the system caught / all real link"
          " issues (congestion, link down, lossy link)")
    print("        caught = early warning before congestion, or the matching"
          " alarm (reactive / fault / degraded); 'no issue' = nothing went"
          " wrong in that run")
    print("    reroutes F/D/R/P = every reroute: fault / degraded / reactive"
          " / proactive")
    print("    reroutes ok = had a real reason (link down / lossy / busy, or"
          " would have filled)")
    print(f"\n    {'run':<20} | {'decision precision':>18} | "
          f"{'recall':<11} | {'reroutes F/D/R/P':>16} | {'reroutes ok':>11}")
    out = []
    for run, tp, fp, fn, cnt, r_ok, r_n, leads in rows:
        good, n, d = dec_counts(run)
        ie, ia, im = iss[run]
        caught, n_iss = ie + ia, ie + ia + im
        dp, r = ratio(good, n - good), ratio(caught, im)
        rec = (f"{pct(r):>4} ({caught}/{n_iss})" if n_iss
               else "no issue")
        types = (f"{cnt['fault']}/{cnt['degraded']}/"
                 f"{cnt['reactive']}/{cnt['proactive']}")
        print(f"    {run:<20} | {pct(dp):>9} ({good}/{n}){'':>{max(0, 6 - len(f'{good}/{n}'))}} | "
              f"{rec:<11} | "
              f"{types:>16} | "
              f"{pct(ratio(r_ok, r_n - r_ok)):>5} ({r_ok}/{r_n})")
        out.append({'run': run,
                    'decision_precision': dp, 'decisions_right': good,
                    'decisions_total': n,
                    'reroute_needed': d['reroute_ok'],
                    'reroute_unnecessary': d['reroute_bad'],
                    'hold_correct': d['hold_ok'], 'hold_wrong': d['hold_bad'],
                    'recall': r, 'issues': n_iss,
                    'issues_caught_early': ie, 'issues_caught_alarm': ia,
                    'issues_missed': im,
                    'early_warning_missed': fn,
                    'raw_warnings_true': tp, 'raw_false_alarms': fp,
                    'raw_precision': ratio(tp, fp),
                    'reroutes_fault': cnt['fault'],
                    'reroutes_degraded': cnt['degraded'],
                    'reroutes_reactive': cnt['reactive'],
                    'reroutes_proactive': cnt['proactive'],
                    'reroutes_justified': r_ok, 'reroutes_judged': r_n,
                    'median_lead_s': (sorted(leads)[len(leads) // 2]
                                      if leads else float('nan'))})

    if only or len(details) <= 6:     # few runs: list every warning
        for run, events in details:
            _print_events(run, events)
    if all_leads:
        srt = sorted(all_leads)
        print(f"\n  warning lead time (correct warnings): median "
              f"{srt[len(srt) // 2]:.1f}s before reaching {TARGET}")
    if tot[0] + tot[1] + tot[2] < 10:
        print("\n  ⚠️  fewer than 10 events — run more traffic before "
              "drawing conclusions.")
    os.makedirs(RESULTS, exist_ok=True)
    with open(f"{RESULTS}precision.csv", 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print(f"\n  saved {RESULTS}precision.csv")


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if mode in ('log', 'all'):
        analyse_gap()
        analyse_health()
    if mode in ('replay', 'all'):
        replay()
    if mode in ('precision', 'all'):
        precision(sys.argv[2:] if mode == 'precision' else None)
