# safe_learning.py
import torch
import torch.nn as nn

class SafeLearning(nn.Module):
    def __init__(
        self,
        min_cost             = 1.0,
        max_cost             = 100.0,
        util_threshold       = 0.7,
        proactive_ceiling    = 0.85,
        loss_threshold       = 0.01,
        stab_threshold       = 0.05,
        congestion_threshold = 0.40,
        congestion_surcharge = 0.8,
        history_weight       = 0.3,
        down_cost            = 1e6,   # effectively-infinite cost for a DOWN
                                      # link. max_cost (100) is NOT enough:
                                      # a 2-hop path over a down link
                                      # (~65 + 100 = 165) can still beat a
                                      # 3-hop healthy detour (~65*3 = 195),
                                      # so Dijkstra would keep the dead link.
                                      # A huge sentinel guarantees ANY
                                      # alternative path, however long, is
                                      # cheaper — so a down link is never used.
    ):
        super().__init__()
        self.min_cost             = min_cost
        self.max_cost             = max_cost
        self.down_cost            = down_cost
        self.util_threshold       = util_threshold
        self.proactive_ceiling    = proactive_ceiling
        self.loss_threshold       = loss_threshold
        self.stab_threshold       = stab_threshold
        self.congestion_threshold = congestion_threshold
        self.congestion_surcharge = congestion_surcharge
        self.history_weight       = history_weight

    def forward(self, action, edge_attr_raw,
                edge_index, congestion_bias=None,
                reliability_penalty=None):
        """
        edge_attr_raw : (N, 6)
            [tp, loss, util, stab,
             congestion_score, is_down]

        Returns: (cost, congested, reasons)
        - cost: per-edge cost tensor
        - congested: boolean tensor
        - reasons: dict {edge_idx: 'fault'|'degraded'|'proactive'|'reactive'}

        REASON DEFINITIONS (priority high -> low):
          fault     — the link is physically DOWN (is_down=1). A real
                      topology failure; the edge cannot carry traffic.
          degraded  — the link is UP but dropping packets while unstable
                      (loss high AND stab high). Not down, but unhealthy.
                      Previously this was lumped into 'fault', which was
                      misleading because no topology change occurred.
          proactive — early warning: 4-factor congestion_score is high
                      but utilisation is still BELOW threshold. Caught
                      before the link saturates.
          reactive  — utilisation is already ABOVE threshold right now.
                      The link is already busy; we react after the fact.
        """
        loss             = edge_attr_raw[:, 1]
        util             = edge_attr_raw[:, 2]
        stab             = edge_attr_raw[:, 3]
        congestion_score = edge_attr_raw[:, 4]
        is_down          = edge_attr_raw[:, 5]

        # reactive — util at/above the near-saturation CEILING (genuinely
        # too late to be 'proactive' — almost no headroom left)
        high_util = util > self.util_threshold
        near_saturation = util >= self.proactive_ceiling

        # PROACTIVE — 4-factor score detects rising util early. This is
        # DETECTION ONLY (the 🔮 flag): a low bar (0.40) so the system
        # NOTICES a link trending toward congestion. Detection does NOT
        # itself force a reroute — while util is still below the reactive
        # line the link is busy-but-coping, so we only flag it.
        high_congestion = \
            congestion_score > self.congestion_threshold

        # DEGRADED — up but lossy + unstable (NOT a topology failure)
        degraded_link = (
            (loss > self.loss_threshold) &
            (stab > self.stab_threshold)
        )

        # FAULT — physically down link ONLY
        down_link = is_down > 0.5

        congested = (
            high_util | high_congestion |
            degraded_link | down_link
        )

        # tag each congested edge with ONE reason, by priority:
        # fault > degraded > proactive > reactive
        reasons = {}
        for i in range(len(congested)):
            if not congested[i]:
                continue
            if down_link[i]:
                reasons[i] = 'fault'
            elif degraded_link[i]:
                reasons[i] = 'degraded'
            elif high_congestion[i] and not near_saturation[i]:
                # PROACTIVE: a high congestion score (rising trend) while
                # utilisation is still BELOW the near-saturation ceiling
                # (default 0.85). A link with a rising congestion trend and
                # remaining headroom is a proactive catch — rerouting it
                # (softly, via cost) PREVENTS impending saturation. The
                # score requirement keeps this honest: a link merely busy
                # with a LOW score is NOT proactive (it falls to reactive).
                # NOTE: there is no separate "overload" tier — it was
                # removed as redundant. It used to force a reroute, but
                # since only faults force now, overload behaved identically
                # to proactive (soft cost reroute); a rising link at any
                # utilisation below the ceiling is simply proactive.
                reasons[i] = 'proactive'
            else:
                # reactive — either near-saturation (util >= ceiling, too
                # late for proactive) or high util without a rising trend
                # (just busy, no congestion signature).
                reasons[i] = 'reactive'

        # ---- HYBRID OVERRIDE ----
        # HARD override ONLY for physically-down links (is_down=1): a dead
        # link can never carry traffic, so it is always forced to max cost
        # and thus always avoided — immediately, every episode, regardless
        # of what the agent learned. This guarantees fault recovery and
        # does NOT depend on training succeeding.
        #
        # For congestion / degraded / proactive risk we DO NOT override.
        # The agent's own cost stands, so it has room to LEARN to avoid
        # these itself (taught via the reward's per-edge credit and
        # safe-policy imitation terms). Early in training it will make
        # mistakes here (route into a busy link); over time the reward
        # teaches it to raise cost on risky links on its own. This is the
        # part with a real learning curve — unlike down links, a busy link
        # is usable, so WHEN to avoid it is a genuine learned tradeoff.
        safe_action = action.clone()
        safe_action[down_link] = 1.0      # faults only — hard guarantee

        # ---- OPTION B: the agent LEARNS congestion pricing ----
        # We deliberately do NOT add an engineered congestion surcharge
        # here. For congestion/proactive risk, the agent's OWN action
        # stands — so the per-edge cost on a congested link is whatever the
        # RL has learned to assign. The reward (reward.py) teaches it to
        # raise that cost on congested links (via the imitate + credit +
        # overload_avoid terms). If, after training, the agent reroutes
        # off a congested link, that is because IT learned to price the
        # link high — not because a formula forced it. The only hard rule
        # remains the down-link guarantee above. This is the honest
        # "the RL learned it" setup: success is attributable to learning,
        # and is measurable via the agent's raw action on congested links
        # (logged in train.py).

        # apply historical bias
        if congestion_bias is not None:
            for i in range(edge_index.shape[1]):
                u = edge_index[0][i].item()
                v = edge_index[1][i].item()
                freq = congestion_bias.get((u, v), 0.0)
                if freq > 0:
                    safe_action[i] = min(
                        1.0,
                        safe_action[i] +
                        self.history_weight * freq
                    )

        cost = self.min_cost + safe_action * \
               (self.max_cost - self.min_cost)

        # ---- RELIABILITY MEMORY ----
        # A link that has been congested/unstable repeatedly over many
        # episodes carries a STANDING extra cost, even when it currently
        # looks fine. This makes the planner route around chronically
        # unreliable links proactively — before the next burst — without
        # fully removing them (only a real is_down fault does that, via
        # the safe_action override above). So: down = avoided,
        # chronically-unstable = expensive-but-usable.
        if reliability_penalty is not None:
            # reliability_penalty[i] in [0, 1]; 0 = perfectly reliable,
            # 1 = maximally unreliable. Scale into the cost range so a
            # fully-unreliable healthy link costs roughly mid-range extra.
            cost = cost + reliability_penalty * \
                   (self.max_cost - self.min_cost)
            cost = torch.clamp(cost, self.min_cost, self.max_cost)

        # ---- HARD DOWN OVERRIDE (applied LAST, bypasses the clamp) ----
        # A down link is UNUSABLE, not merely expensive. Setting its action
        # to 1.0 above only gave it max_cost (100), which a longer healthy
        # detour can still beat (so Dijkstra kept routing over the dead
        # link). Here we force the down link to a huge sentinel cost so no
        # alternative path, however long, ever loses to it — guaranteeing
        # the flow reroutes off a faulted link. Done AFTER the clamp so the
        # sentinel is not capped back down to max_cost.
        cost = cost.clone()
        cost[down_link] = self.down_cost

        return cost, congested, reasons

    def get_congested_edges(self, congested, edge_index):
        """
        Converts the congested boolean tensor into a set
        of (u, v) node pairs for easy lookup.

        congested   : (N,) bool tensor from forward()
        edge_index  : (2, N) long tensor from parser

        Returns set of (u, v) int tuples
        """
        affected = set()
        for i in range(len(congested)):
            if congested[i].item():
                u = edge_index[0][i].item()
                v = edge_index[1][i].item()
                affected.add((u, v))
        return affected
