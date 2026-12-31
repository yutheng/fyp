# reward.py
import torch


class CausalRewardCalculator:
    """
    Baseline-relative, per-edge reward for proactive self-healing.

    SIMPLIFIED VERSION — 3 parts, each something the agent's prices
    directly affect:

      health  — price each link by its HEALTH COST (main pricing lesson)
      credit  — paths over healthy links score better
      balance — penalty if the RL itself overloads a link

    WHY THIS CHANGED (from 8 parts):
      The old pricing parts (imitate / pricing / congprice / false_alarm)
      used a YES/NO risk: a link was "risky" only above 0.30, otherwise its
      target price was ~0. In real training traffic ~94% of episodes had no
      congested link at all, so the lesson was almost always "price
      everything ~0" — and the actor did exactly that. low_loss was always
      1.0 (taught nothing). The old `improve` compared only the single
      busiest link, so it was 0 in ~79% of episodes.

    1. HEALTH COST (continuous, every link, every episode)
         health = 0.4 * utilisation
                + 0.3 * congestion score
                + 0.1 * packet loss   (x10: 10% loss already counts as max)
                + 0.1 * instability
                + 0.1 * reliability history (flapping memory)
       All five are measured even on a quiet network, so a link at 40%
       load already has a higher target price than one at 5% — the agent
       gets a varied lesson in EVERY episode, and pricing busier links
       higher is proactive by nature (new flows avoid them early).
       Weights are a design choice (load matters most).

       TARGET PRICE = base_price + (1 - base_price) * health
       (base 0.5): a calm link should cost ~0.5, a busy one more. Without
       the base, the learned prices were tiny (~0.05) so an extra hop cost
       almost nothing and Dijkstra took long detours, which made the load
       spread WORSE than shortest path and than the flat-price (0.5)
       pipeline. With the base, paths stay as short as the flat-price
       pipeline and the RL only adds a SURCHARGE on busier links. It also
       keeps prices mid-sigmoid, where the actor learns fastest.

    2. BALANCE PENALTY
         balance = (how far the busiest link is over capacity)
                 + (share of links over capacity)
       0 unless the RL's routing pushes a link past 100%.

    REMOVED: `improve` (load spread vs shortest path). On this network
    shortest path is already near-optimal almost all the time (congestion
    in only ~2% of training episodes), so its best value was ~0 and any
    deviation — from the non-RL route rules (reliability / congestion
    history) or from training exploration noise — made it negative. The
    agent was penalised for things it does not control. Routing quality
    is judged in evaluation instead (evaluate.py Part 2: vs shortest path
    and vs the same pipeline without RL, on the clean trained policy).

    The reward is a scalar TARGET for the critic; `action` is detached so
    it never backprops into the actor.
    """

    def __init__(
        self,
        w_health   = 1.0,
        w_credit   = 1.0,
        w_balance  = 0.5,
        # health-cost weights: utilisation, congestion, loss, instability,
        # reliability history
        health_weights = (0.4, 0.3, 0.1, 0.1, 0.1),
        loss_scale = 10.0,
        base_price = 0.5,      # target price of a perfectly healthy link
    ):
        self.w_health       = w_health
        self.w_credit       = w_credit
        self.w_balance      = w_balance
        self.health_weights = health_weights
        self.loss_scale     = loss_scale
        self.base_price     = base_price
        self.last_breakdown = {}
        self.last_health    = None

    # ------------------------------------------------------------------

    @staticmethod
    def _edge_lookup(edge_index):
        lut = {}
        for i in range(edge_index.shape[1]):
            u = edge_index[0][i].item()
            v = edge_index[1][i].item()
            lut[(u, v)] = i
        return lut

    @staticmethod
    def _normalise_paths(paths):
        if not paths:
            return []
        if isinstance(paths[0], int):
            return [paths]
        return paths

    def _used_edge_indices(self, paths_list, lut):
        idxs = []
        for p in paths_list:
            for h in range(len(p) - 1):
                i = lut.get((p[h], p[h + 1]))
                if i is not None:
                    idxs.append(i)
        return idxs

    def health_cost(self, edge_attr_raw, reliability_penalty=None):
        """
        Per-link health cost in [0, 1] (0 = perfect, 1 = very bad).
        edge_attr_raw: (N, 6) [tp, loss, util, stab, congestion, is_down]
        reliability_penalty: (N,) in [0, 1] from the knowledge base, or None
        """
        loss = edge_attr_raw[:, 1]
        util = edge_attr_raw[:, 2]
        stab = edge_attr_raw[:, 3]
        cong = edge_attr_raw[:, 4]
        if torch.is_tensor(reliability_penalty):
            rel = reliability_penalty.float()
        else:
            rel = torch.zeros_like(util)
        w_u, w_c, w_l, w_s, w_r = self.health_weights
        h = (w_u * util.clamp(0, 1)
             + w_c * cong.clamp(0, 1)
             + w_l * (loss * self.loss_scale).clamp(0, 1)
             + w_s * stab.clamp(0, 1)
             + w_r * rel.clamp(0, 1))
        return h.clamp(0.0, 1.0)

    def target_price(self, health):
        """Price the actor should learn: base + surcharge for bad health."""
        return self.base_price + (1.0 - self.base_price) * health

    # ------------------------------------------------------------------

    def compute(self, edge_attr_raw, action, paths,
                edge_index, pressure=None,
                reliability_penalty=None):
        action = action.detach()
        down   = edge_attr_raw[:, 5]
        up     = down < 0.5          # down links: cost hard-overridden by
                                     # the safe layer, nothing to learn

        health = self.health_cost(edge_attr_raw, reliability_penalty)
        self.last_health = health.detach()

        paths_list = self._normalise_paths(paths)
        lut        = self._edge_lookup(edge_index)
        used       = self._used_edge_indices(paths_list, lut)
        n_edges    = max(action.shape[0], 1)

        # ---- 1. HEALTH PRICING: price should match the target price ----
        target = self.target_price(health)
        match = 1.0 - (action.clamp(0, 1) - target).abs()     # [0, 1]
        r_health = float(match[up].mean()) if up.any() else 0.0

        # ---- 2. PATH CREDIT: chosen paths over healthy links ----
        if used:
            used_t = torch.tensor(sorted(set(used)), dtype=torch.long)
            # health cost 0 -> +1, health cost 1 -> -1
            r_credit = float((1.0 - 2.0 * health[used_t]).mean())
        else:
            r_credit = 0.0

        # ---- 3. BALANCE: RL itself drives a link over capacity ----
        if pressure is not None:
            rl_max      = pressure.get('max_pressure', 0.0)
            overc       = pressure.get('over_capacity', 0)
            balance_pen = max(rl_max - 1.0, 0.0) + (overc / n_edges)
        else:
            balance_pen = 0.0

        reward = (self.w_health  * r_health
                  + self.w_credit  * r_credit
                  - self.w_balance * balance_pen)

        # ---- PER-EDGE REWARD VECTOR (credit assignment) ----
        # each edge: the global outcome + how well ITS price matched ITS
        # health cost (mapped to [-1, +1]); down edges get the global only
        per_edge_term = (2.0 * match - 1.0) * up.float()
        self.last_per_edge_reward = (
            float(reward) + self.w_credit * per_edge_term).detach()

        self.last_breakdown = {
            'balance_pen': round(float(balance_pen), 4),
            'health'     : round(r_health, 4),
            'credit'     : round(r_credit, 4),
            'total'      : round(float(reward), 4),
        }
        return float(reward)
