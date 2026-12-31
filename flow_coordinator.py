# flow_coordinator.py
import torch


class FlowCoordinator:
    """
    Tracks residual bandwidth across multiple flows
    planned in the same decision round.
    """

    def __init__(
        self,
        edge_index,
        raw_edge_attr,
        capacity_map,
        id_map_reverse,
        overflow_penalty:  float = 50.0,
        min_residual_mbps: float = 0.5,
        verbose:           bool  = False,
    ):
        self.edge_index        = edge_index
        self.id_map_reverse    = id_map_reverse
        self.overflow_penalty  = overflow_penalty
        self.min_residual_mbps = min_residual_mbps
        self.verbose           = verbose   # ← controls all prints

        num_edges = edge_index.shape[1]

        self.capacity   = torch.zeros(num_edges)
        self.current_tp = raw_edge_attr[:, 0].clone()
        self.is_down    = raw_edge_attr[:, 5].clone()

        for i in range(num_edges):
            u_idx = edge_index[0][i].item()
            v_idx = edge_index[1][i].item()
            u_str = id_map_reverse.get(u_idx, "")
            v_str = id_map_reverse.get(v_idx, "")
            cap   = capacity_map.get(
                (u_str, v_str), 10.0)
            self.capacity[i] = float(cap)

        self.residual = (
            self.capacity - self.current_tp
        ).clamp(min=self.min_residual_mbps)

        self.committed = torch.zeros(num_edges)
        self._edge_lookup = self._build_edge_lookup()
        self.flow_log = []

    def _build_edge_lookup(self):
        lookup = {}
        for i in range(self.edge_index.shape[1]):
            u = self.edge_index[0][i].item()
            v = self.edge_index[1][i].item()
            lookup[(u, v)] = i
        return lookup

    def _path_to_edge_indices(self, path):
        indices = []
        for hop in range(len(path) - 1):
            u, v = path[hop], path[hop + 1]
            idx  = self._edge_lookup.get((u, v))
            if idx is not None:
                indices.append(idx)
        return indices

    def adjust_costs(self, base_cost,
                     estimated_bw_mbps=1.0):
        adjusted  = base_cost.clone()
        available = self.residual - self.committed
        deficit   = (
            estimated_bw_mbps - available
        ).clamp(min=0.0)
        ratio    = deficit / (estimated_bw_mbps + 1e-6)
        extra    = self.overflow_penalty * ratio
        mask     = self.is_down < 0.5
        adjusted[mask] = adjusted[mask] + extra[mask]
        return adjusted

    def commit_path(self, path,
                    actual_bw_mbps=1.0):
        if len(path) < 2:
            return

        edge_indices = self._path_to_edge_indices(path)
        for i in edge_indices:
            self.committed[i] += actual_bw_mbps

        self.flow_log.append({
            'path': path,
            'bw':   actual_bw_mbps,
            'hops': len(path) - 1,
        })

        # only print if verbose=True
        if self.verbose:
            pressures = []
            for i in edge_indices:
                used = self.current_tp[i] + \
                       self.committed[i]
                cap  = self.capacity[i]
                pressures.append(
                    round(
                        (used / (cap + 1e-6)).item(),
                        3)
                )
            path_str  = "→".join(
                f"s{n+1}" for n in path)
            max_press = max(pressures) \
                        if pressures else 0.0
            print(
                f"[FlowCoord] committed "
                f"bw={actual_bw_mbps:.2f}Mbps "
                f"path={path_str} | "
                f"pressures={pressures} | "
                f"max={max_press:.3f}"
            )

    def release_path(self, path,
                     actual_bw_mbps=1.0):
        """
        Inverse of commit_path — REMOVES a flow's bandwidth from each edge
        on `path`. Used when a flow REROUTES: release its OLD path so that
        link's committed load (and therefore its cost) drops, reflecting
        that the flow has left it. Pairing release_path(old) +
        commit_path(new) keeps the committed tally accurate within a
        decision round, so the NEXT flow's reroute sees the vacated link as
        cheaper and the newly-loaded link as more expensive — preventing
        flows from swapping onto each other's just-changed paths.

        committed is clamped at 0 so a release can never drive it negative
        (e.g. if the same flow is released twice, or a path was never
        committed in the first place).
        """
        if len(path) < 2:
            return

        edge_indices = self._path_to_edge_indices(path)
        for i in edge_indices:
            self.committed[i] = max(
                0.0,
                float(self.committed[i]) - actual_bw_mbps,
            )

        # record the release so flow_log stays consistent (negative bw
        # entry marks the un-commit, keeping the net tally interpretable)
        self.flow_log.append({
            'path': path,
            'bw':   -actual_bw_mbps,
            'hops': len(path) - 1,
            'released': True,
        })

        if self.verbose:
            path_str = "→".join(f"s{n+1}" for n in path)
            print(
                f"[FlowCoord] released "
                f"bw={actual_bw_mbps:.2f}Mbps path={path_str}"
            )

    def refresh(self, raw_edge_attr):
        self.current_tp = raw_edge_attr[:, 0].clone()
        self.is_down    = raw_edge_attr[:, 5].clone()
        self.residual   = (
            self.capacity - self.current_tp
        ).clamp(min=self.min_residual_mbps)

    def pressure_summary(self):
        used     = self.current_tp + self.committed
        pressure = (
            used / (self.capacity + 1e-6)
        ).clamp(0.0, 2.0)
        return {
            'max_pressure' : pressure.max().item(),
            'avg_pressure' : pressure.mean().item(),
            'over_capacity': (pressure > 1.0).sum().item(),
            # load SPREAD: sum of squared link pressures. Lower = load is
            # spread more evenly (one heavily loaded link counts much more
            # than two half-loaded ones). Used by the reward's `improve`.
            'spread'       : (pressure ** 2).sum().item(),
            'flows'        : len(self.flow_log),
        }
