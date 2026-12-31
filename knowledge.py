# knowledge.py
import os
import json
import torch


class KnowledgeBase:
    def __init__(self, path='./knowledge/'):
        self.path            = path
        self.episode_log     = []
        self.best_reward     = float('-inf')
        self.best_paths      = []   # all paths in best episode
        self.congestion_freq = {}
        # RELIABILITY MEMORY: (u,v) -> score in [0,1].
        # 1.0 = perfectly reliable; lower = chronically unstable.
        # A link congested this episode loses reliability; a calm link
        # slowly recovers. Feeds a STANDING cost penalty in safe_learning
        # so repeatedly-bad links are avoided preemptively (but only a
        # real is_down fault is fully avoided — unreliable stays usable).
        self.reliability     = {}
        os.makedirs(path, exist_ok=True)

    def update(self, episode, reward, path,
               total_cost, edge_attr_raw,
               congested, edge_index,
               src=None, dst=None):
        """
        path — list of paths e.g.
               [[0,2,5,13], [1,2,5,12], [5,13]]
               or single path [0,2,5,13] for
               backward compatibility
        """
        # normalise to list of paths
        if path and not isinstance(path[0], list):
            paths = [path]
        else:
            paths = path

        avg_util      = edge_attr_raw[:, 2].mean().item()
        avg_loss      = edge_attr_raw[:, 1].mean().item()
        avg_tp        = edge_attr_raw[:, 0].mean().item()
        num_congested = congested.sum().item()

        congested_links = []
        for i in range(len(congested)):
            if congested[i].item():
                u = edge_index[0][i].item()
                v = edge_index[1][i].item()
                congested_links.append((u, v))
                key = (u, v)
                self.congestion_freq[key] = \
                    self.congestion_freq.get(
                        key, 0) + 1

        entry = {
            'episode'       : episode,
            'src'           : src,
            'dst'           : dst,
            'reward'        : round(reward, 4),
            'paths'         : paths,   # all paths
            'total_cost'    : round(total_cost, 2),
            'avg_util'      : round(avg_util, 4),
            'avg_loss'      : round(avg_loss, 4),
            'avg_tp'        : round(avg_tp, 4),
            'num_congested' : int(num_congested),
            'congested_links': congested_links,
        }
        self.episode_log.append(entry)

        if reward > self.best_reward:
            self.best_reward = reward
            self.best_paths  = paths
            paths_str = " | ".join(
                str(p) for p in paths)
            print(f"[Knowledge] New best: "
                  f"{reward:.4f} "
                  f"paths: {paths_str} ✅")

    # ------------------------------------------------------------------
    # RELIABILITY MEMORY
    # ------------------------------------------------------------------

    def update_reliability(self, congested_edges, edge_index,
                           decay=0.85, recover=0.02):
        """
        Update per-link reliability from THIS episode's congestion.

        A link in `congested_edges` (any congestion type — uniform, all
        treated as 'unstable') is multiplied by `decay`. A calm link
        recovers by `recover` toward 1.0.

        congested_edges : set of (u,v) node-index tuples flagged this
                          episode (from safe_layer.get_congested_edges)
        edge_index      : (2, N) tensor

        Tuning note: with decay=0.85, recover=0.02, one demerit (×0.85)
        takes ~8 calm episodes to undo. So a SINGLE burst barely dents a
        link (still handled reactively), but REPEATED bursts drive its
        reliability down until the planner routes around it preemptively.
        - decay too low / recover too slow -> a link with one bad day is
          abandoned forever (wasted capacity).
        - decay too high -> the memory does nothing.
        Watch the [Reliability] log and adjust if needed.
        """
        for i in range(edge_index.shape[1]):
            u = edge_index[0][i].item()
            v = edge_index[1][i].item()
            key = (u, v)
            r = self.reliability.get(key, 1.0)
            if key in congested_edges:
                r = r * decay
            else:
                r = min(1.0, r + recover)
            self.reliability[key] = r

    def get_reliability_penalty(self, edge_index, weight=0.6):
        """
        Per-link standing penalty in [0, weight] for safe_learning's
        cost. penalty = (1 - reliability) * weight. A chronically
        unstable link gets a high penalty; a healthy link ~0. `weight`
        caps how expensive memory alone can make a link (0.6 -> at most
        60% of the cost range added on top of the normal cost).
        """
        n = edge_index.shape[1]
        pen = torch.zeros(n)
        for i in range(n):
            u = edge_index[0][i].item()
            v = edge_index[1][i].item()
            r = self.reliability.get((u, v), 1.0)
            pen[i] = (1.0 - r) * weight
        return pen

    # ------------------------------------------------------------------

    def get_congestion_bias(self, num_edges,
                            last_n=20):
        if len(self.episode_log) < 2:
            return None

        recent = self.episode_log[-last_n:]
        counts = {}
        for entry in recent:
            for link in entry.get(
                    'congested_links', []):
                key = tuple(link)
                counts[key] = \
                    counts.get(key, 0) + 1

        if not counts:
            return None

        max_count = max(counts.values())
        return {
            k: v / max_count
            for k, v in counts.items()
        }

    def get_shaped_reward(self, base_reward, path):
        """
        Shapes reward using history of this path.
        path — single path list for lookup.
        """
        path_history = [
            e['reward'] for e in self.episode_log
            if path in e.get('paths', [])
        ]
        if not path_history:
            return base_reward
        avg_past = sum(path_history) / \
                   len(path_history)
        return base_reward + 0.1 * avg_past

    def get_avg_reward(self, last_n=50):
        if not self.episode_log:
            return 0.0
        recent = self.episode_log[-last_n:]
        return sum(
            e['reward'] for e in recent
        ) / len(recent)

    def get_avg_loss(self, last_n=50):
        if not self.episode_log:
            return 0.0
        recent = self.episode_log[-last_n:]
        return sum(
            e['avg_loss'] for e in recent
        ) / len(recent)

    def is_converged(self, last_n=50,
                     threshold=0.10,
                     min_episodes=200):
        """
        Convergence check — MOVING-AVERAGE PLATEAU (not raw variance).

        In this environment episode-to-episode reward variance stays high
        BY DESIGN: scenarios are randomised, so a fault episode, a calm
        episode and a congestion episode legitimately score very
        differently. A raw variance<0.02 test can therefore NEVER pass,
        even when the agent has genuinely learned and stabilised — it
        would report 'not converged' forever.

        Instead we test whether the SMOOTHED reward has stopped rising:
        compare the mean reward of the most recent `last_n` episodes
        against the mean of the `last_n` episodes BEFORE that. If the two
        windows are within `threshold` of each other, the learning curve
        has plateaued — the policy has stopped improving, i.e. converged
        in the meaningful sense for a noisy stochastic environment.

        Conditions:
          - at least min_episodes episodes seen
          - enough live-traffic episodes recently (not idling on fallback)
          - recent mean is meaningful (> 0.15)
          - |recent_mean - previous_mean| < threshold  (the plateau)
        """
        # need two full windows to compare
        if len(self.episode_log) < max(min_episodes, 2 * last_n):
            return False

        rewards   = [e['reward'] for e in self.episode_log]
        recent    = rewards[-last_n:]
        previous  = rewards[-2 * last_n:-last_n]
        recent_avg   = sum(recent)   / len(recent)
        previous_avg = sum(previous) / len(previous)

        # reward must be meaningful
        if recent_avg < 0.15:
            return False

        # must have seen live traffic in at least 50% of recent episodes
        recent_entries = self.episode_log[-last_n:]
        live_eps = sum(
            1 for e in recent_entries
            if len(e.get('paths', [])) > 1
        )
        if live_eps < last_n * 0.5:
            if len(self.episode_log) % 25 == 0:
                print(
                    f"[Knowledge] Only "
                    f"{live_eps}/{last_n} live "
                    f"episodes recently — still training "
                    f"(traffic may have ended)"
                )
            return False

        # PLATEAU: smoothed reward stopped rising between the two windows
        drift = abs(recent_avg - previous_avg)
        if drift < threshold:
            print(
                f"[Knowledge] Converged (plateau)! "
                f"recent_avg={recent_avg:.3f} "
                f"prev_avg={previous_avg:.3f} "
                f"drift={drift:.3f} < {threshold} ✅"
            )
            return True

        # still climbing — report occasionally so you can watch progress
        if len(self.episode_log) % 25 == 0:
            print(
                f"[Knowledge] Learning: recent_avg={recent_avg:.3f} "
                f"prev_avg={previous_avg:.3f} drift={drift:.3f} "
                f"(plateau when drift < {threshold})"
            )
        return False

    def save(self):
        filepath = f"{self.path}knowledge.json"
        with open(filepath, 'w') as f:
            json.dump({
                'best_reward' : self.best_reward,
                'best_paths'  : self.best_paths,
                'congestion_freq': {
                    str(k): v for k, v in
                    self.congestion_freq.items()
                },
                'reliability': {
                    str(k): v for k, v in
                    self.reliability.items()
                },
                'episodes': self.episode_log
            }, f, indent=2)
        print(f"[Knowledge] Saved "
              f"{len(self.episode_log)} "
              f"episodes ✅")

    def load(self):
        filepath = f"{self.path}knowledge.json"
        try:
            with open(filepath) as f:
                data = json.load(f)
                self.episode_log  = \
                    data.get('episodes', [])
                self.best_reward  = \
                    data.get('best_reward',
                             float('-inf'))
                self.best_paths   = \
                    data.get('best_paths', [])
                self.congestion_freq = {
                    tuple(eval(k)): v
                    for k, v in data.get(
                        'congestion_freq',
                        {}).items()
                }
                self.reliability = {
                    tuple(eval(k)): v
                    for k, v in data.get(
                        'reliability', {}).items()
                }
            print(f"[Knowledge] Loaded "
                  f"{len(self.episode_log)} "
                  f"episodes ✅")
        except FileNotFoundError:
            print("[Knowledge] Starting fresh")

    def summary(self):
        if not self.episode_log:
            print("[Knowledge] No episodes")
            return
        rewards = [
            e['reward'] for e in self.episode_log]
        losses  = [
            e['avg_loss'] for e in self.episode_log]
        paths_str = " | ".join(
            str(p) for p in self.best_paths)

        print("\n===== KNOWLEDGE SUMMARY =====")
        print(f"Total episodes : "
              f"{len(self.episode_log)}")
        print(f"Best reward    : "
              f"{self.best_reward:.4f}")
        print(f"Best paths     : {paths_str}")
        print(f"Avg reward     : "
              f"{sum(rewards)/len(rewards):.4f}")
        print(f"Avg pkt loss   : "
              f"{sum(losses)/len(losses):.4f}")
        # show least-reliable links if any memory exists
        if self.reliability:
            worst = sorted(
                self.reliability.items(),
                key=lambda kv: kv[1])[:5]
            wstr = ", ".join(
                f"s{u+1}→s{v+1}:{r:.2f}"
                for (u, v), r in worst)
            print(f"Least reliable : {wstr}")
        print(f"Converged      : "
              f"{self.is_converged()}")
        print("==============================\n")


# ======================================================================
# DECISION LOG — raw material for PRECISION / RECALL in evaluate.py
#
# deploy.py writes two CSV files (appending; each controller start gets
# its own `run` id so runs never mix):
#   links.csv    one row per (poll, link) with the link's utilisation,
#                capacity and congestion reason (or 'none')
#   reroutes.csv one row per reroute: trigger, old/new path, the flagged
#                links on the old path, and the moved flow's rate
# evaluate.py then judges every proactive warning/reroute AFTERWARDS by
# what that link did next. Logging only — no effect on decisions.
# ======================================================================

import csv as _csv
import time as _time


class DecisionLogger:
    def __init__(self, path='./knowledge/decision_log/',
                 min_util=0.02):
        os.makedirs(path, exist_ok=True)
        self.links_path    = f"{path}links.csv"
        self.reroutes_path = f"{path}reroutes.csv"
        self.holds_path    = f"{path}holds.csv"
        # extra detail per logged link row: the loss / instability /
        # congestion score behind its label (evidence only — evaluate.py
        # does not read it, so older runs without it are unaffected)
        self.health_path   = f"{path}link_health.csv"
        self.min_util = min_util          # skip idle links (keeps it small)
        # run id = one deploy.py session. RUN_LABEL=demo1 python3 deploy.py
        # names it "demo1-HHMMSS" so evaluate.py's table shows which demo
        # each row is (the time keeps repeated runs separate).
        label = os.environ.get('RUN_LABEL', '').strip()
        self.run = (f"{label}-{_time.strftime('%H%M%S')}" if label
                    else _time.strftime('%Y%m%d-%H%M%S'))

    @staticmethod
    def _append(path, fields, rows):
        new = not os.path.exists(path)
        with open(path, 'a', newline='') as f:
            w = _csv.DictWriter(f, fieldnames=fields)
            if new:
                w.writeheader()
            w.writerows(rows)

    def log_links(self, step, raw_edge, edge_index, reasons, capacity):
        """reasons: {edge_idx: 'proactive'|'reactive'|'degraded'|'fault'};
        capacity: per-edge Mbps tensor (FlowCoordinator.capacity)."""
        now = round(_time.time(), 2)
        rows, health = [], []
        for i in range(edge_index.shape[1]):
            util = float(raw_edge[i, 2])
            reason = reasons.get(i, 'none')
            if util < self.min_util and reason == 'none':
                continue
            u, v = int(edge_index[0][i]), int(edge_index[1][i])
            rows.append({
                'run': self.run, 'step': step, 't': now,
                'u': u, 'v': v,
                'util': round(util, 4),
                'cap': round(float(capacity[i]), 2),
                'reason': reason,
            })
            # raw_edge columns: 1 = loss, 3 = instability, 4 = score
            health.append({
                'run': self.run, 'step': step, 'u': u, 'v': v,
                'loss': round(float(raw_edge[i, 1]), 4),
                'instability': round(float(raw_edge[i, 3]), 4),
                'score': round(float(raw_edge[i, 4]), 4),
            })
        if rows:
            self._append(self.links_path,
                         ['run', 'step', 't', 'u', 'v', 'util', 'cap',
                          'reason'], rows)
            try:
                self._append(self.health_path,
                             ['run', 'step', 'u', 'v', 'loss',
                              'instability', 'score'], health)
            except Exception:
                pass

    def log_reroute(self, step, flow_label, trigger, old_path, new_path,
                    trigger_edges, moved_mbps):
        """trigger_edges: list of (u, v, reason) flagged on the old path;
        moved_mbps: the moved flow's measured rate, or None if unknown."""
        self._append(self.reroutes_path,
                     ['run', 'step', 't', 'flow', 'trigger', 'old_path',
                      'new_path', 'trigger_edges', 'moved_mbps'], [{
                         'run': self.run, 'step': step,
                         't': round(_time.time(), 2),
                         'flow': flow_label, 'trigger': trigger,
                         'old_path': '-'.join(map(str, old_path)),
                         'new_path': '-'.join(map(str, new_path)),
                         'trigger_edges': ';'.join(
                             f"{u}>{v}:{r}" for u, v, r in trigger_edges),
                         'moved_mbps': ('' if moved_mbps is None
                                        else round(moved_mbps, 3)),
                     }])

    def log_hold(self, step, flow_label, path, edges):
        """A proactive reroute HELD by the service table / behaviour
        (deploy.py [Hold ⏸]). edges: the flagged (u, v) links on the
        flow's path the warning was about. evaluate.py judges each hold:
        correct if the link did NOT reach the target (burst ended)."""
        self._append(self.holds_path,
                     ['run', 'step', 't', 'flow', 'path', 'edges'], [{
                         'run': self.run, 'step': step,
                         't': round(_time.time(), 2),
                         'flow': flow_label,
                         'path': '-'.join(map(str, path)),
                         'edges': ';'.join(f"{u}>{v}" for u, v in edges),
                     }])
