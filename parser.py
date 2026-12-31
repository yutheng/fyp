# parser.py
import requests
import torch
from torch_geometric.data import Data
from nsfnet import LINK_CAPACITY_MAP
from onos_config import get_onos_config


class NSFNETProcessor:
    def __init__(self, onos_ip=None):
        self.base_url, self.auth = get_onos_config(onos_ip)
        self.prev_edge_attr     = None
        self.history            = []
        self.link_usage_history = {}
        self.last_raw_edge_attr = None
        self.port_map           = {}
        self.id_map             = {}
        self.id_map_reverse     = {}

        # ---- Capacity ----
        self.LINK_CAPACITY   = 10
        self.link_capacities = LINK_CAPACITY_MAP.copy()
        self.observed_max_tp = {}
        self.stable_max_tp   = {}

        # ---- Link state ----
        self.prev_edge_set = set()
        self.down_links    = set()

        # ---- Fixed topology ----
        # Built once on first call and never changes.
        # Ensures edge_index always has the same size
        # regardless of link up/down events.
        # Down links are signalled via is_down=1.0
        # feature, not by removing edges.
        self.fixed_edge_index = None   # (2, E) fixed
        self.fixed_edge_list  = []     # [(u_str, v_str)]
        self.fixed_port_map   = {}     # (src_dev, dst_dev) -> port

        # ---- 4 Factor tracking ----
        self.util_duration    = {}
        self.util_history_all = {}
        self.change_history   = {}
        self.util_ewma        = {}   # EWMA-smoothed util per link
        self.raw_usage_history = {}  # RAW util history (for stability)

    def _get_capacity(self, u_str, v_str):
        MIN_CAPACITY = 1.0
        if (u_str, v_str) in self.link_capacities:
            cap = self.link_capacities[(u_str, v_str)]
        elif self.stable_max_tp.get(
                (u_str, v_str), 0) > 0:
            cap = self.stable_max_tp[
                (u_str, v_str)] * 1.1
        elif self.observed_max_tp.get(
                (u_str, v_str), 0) > 0:
            cap = self.observed_max_tp[
                (u_str, v_str)] * 1.2
        else:
            cap = self.LINK_CAPACITY
        return max(cap, MIN_CAPACITY)

    def _build_fixed_topology(self, links,
                               switches):
        """
        Builds the fixed edge list from
        LINK_CAPACITY_MAP (nsfnet.py ground truth)
        not from live ONOS links.

        This ensures the graph is always complete
        regardless of which links are up or down
        at startup time.

        Port map is still built from live ONOS
        links since port numbers are dynamic.
        Down links get is_down=1.0 feature.
        """
        # ---- build port map from live links ----
        for link in links:
            src_dev  = link.get(
                'src', {}).get('device')
            src_port = link.get(
                'src', {}).get('port')
            dst_dev  = link.get(
                'dst', {}).get('device')
            if src_dev and dst_dev and src_port:
                port = str(src_port)
                if port != 'LOCAL':
                    self.fixed_port_map[
                        (src_dev, dst_dev)
                    ] = port

        # ---- build edge list from capacity map ----
        # LINK_CAPACITY_MAP has every directed edge
        # defined in nsfnet.py — complete topology
        sources   = []
        targets   = []
        edge_list = []

        for (u_str, v_str) in \
                self.link_capacities.keys():
            if u_str not in self.id_map or \
               v_str not in self.id_map:
                continue
            sources.append(self.id_map[u_str])
            targets.append(self.id_map[v_str])
            edge_list.append((u_str, v_str))

        self.fixed_edge_index = torch.tensor(
            [sources, targets],
            dtype=torch.long
        )
        self.fixed_edge_list = edge_list

        print(
            f"[Parser] Fixed topology built "
            f"from nsfnet definition: "
            f"{len(edge_list)} edges ✅"
        )

    def get_gnn_state(self):
        devs  = requests.get(
            f"{self.base_url}/devices",
            auth=self.auth
        ).json().get('devices', [])

        links = requests.get(
            f"{self.base_url}/links",
            auth=self.auth
        ).json().get('links', [])

        # delta endpoint
        ports = requests.get(
            f"{self.base_url}/statistics/delta/ports",
            auth=self.auth
        ).json().get('statistics', [])

        # ---- Switches sorted by ID ----
        switches = sorted(
            [d for d in devs
             if d.get('type') == 'SWITCH'],
            key=lambda d: d['id']
        )

        # ---- Port map ----
        port_map = {}
        for device_stat in ports:
            device = device_stat.get('device')
            for p in device_stat.get('ports', []):
                port  = p.get('port')
                speed = p.get('portSpeed', None)
                if device and port and \
                   port != "LOCAL":
                    port_map[(device, str(port))] = p
                    if speed and speed > 0:
                        self.link_capacities[
                            (device, str(port))
                        ] = float(speed)

        # ---- Node mapping ----
        self.id_map = {}
        for i, d in enumerate(switches):
            self.id_map[d['id']] = i
        self.id_map_reverse = {
            v: k for k, v in self.id_map.items()
        }

        num_nodes = len(self.id_map)
        x = torch.zeros((num_nodes, 2))

        # ---- Node features ----
        degree = torch.zeros(num_nodes)
        for link in links:
            u_str = link.get('src', {}).get('device')
            v_str = link.get('dst', {}).get('device')
            if u_str in self.id_map:
                degree[self.id_map[u_str]] += 1
            if v_str in self.id_map:
                degree[self.id_map[v_str]] += 1
        degree = degree / (degree.max() + 1e-6)

        for d in switches:
            idx = self.id_map[d['id']]
            x[idx] = torch.tensor([
                1.0 if d.get('available',
                              True) else 0.0,
                degree[idx].item()
            ])

        # ---- Port map for execute.py ----
        self.port_map = {}
        for link in links:
            src_dev  = link.get(
                'src', {}).get('device')
            src_port = link.get(
                'src', {}).get('port')
            dst_dev  = link.get(
                'dst', {}).get('device')
            if src_dev and dst_dev and src_port:
                self.port_map[
                    (src_dev, dst_dev)
                ] = src_port

        # ---- Build fixed topology ONCE ----
        # Built from LINK_CAPACITY_MAP which is
        # the ground truth of all links defined
        # in nsfnet.py — not from ONOS live links.
        # This means the graph is always complete
        # regardless of which links are up or down
        # at startup. Down links are signalled via
        # is_down=1.0 feature, not missing edges.
        if self.fixed_edge_index is None:
            self._build_fixed_topology(
                links, switches)

        # ---- Topology change detection ----
        # still detect for logging and down_links
        # but edge_index stays fixed
        curr_edge_set = set()
        for link in links:
            u_str = link.get('src', {}).get('device')
            v_str = link.get('dst', {}).get('device')
            if u_str in self.id_map and \
               v_str in self.id_map:
                curr_edge_set.add((u_str, v_str))

        if self.prev_edge_set:
            newly_down = \
                self.prev_edge_set - curr_edge_set
            newly_up   = \
                curr_edge_set - self.prev_edge_set

            for link in newly_down:
                self.down_links.add(link)
                u_idx = self.id_map.get(link[0], 0)
                v_idx = self.id_map.get(link[1], 0)
                print(f"[Parser] ⚠️  Link DOWN: "
                      f"s{u_idx+1}→s{v_idx+1}")

            for link in newly_up:
                self.down_links.discard(link)
                u_idx = self.id_map.get(link[0], 0)
                v_idx = self.id_map.get(link[1], 0)
                print(f"[Parser] ✅ Link UP: "
                      f"s{u_idx+1}→s{v_idx+1}")

        self.prev_edge_set = curr_edge_set

        # ---- Edge features using FIXED topology ----
        # iterate over fixed_edge_list so every edge
        # always exists — down links get penalty features
        edge_features_base = []
        edge_is_down       = []

        for (u_str, v_str) in self.fixed_edge_list:
            port = self.fixed_port_map.get(
                (u_str, v_str))

            # check if this link is currently down
            is_down_flag = 1.0 \
                if (u_str, v_str) in self.down_links \
                else 0.0

            if is_down_flag > 0.5:
                # link is down — set penalty features
                # RL and safe_layer will avoid it
                edge_features_base.append(
                    [0.0, 1.0, 1.0, 1.0, 1.0])
                edge_is_down.append([1.0])
                continue

            # link is up — compute normal features
            if port is None:
                edge_features_base.append(
                    [0.0, 0.0, 0.0, 0.0, 0.0])
                edge_is_down.append([0.0])
                continue

            stats    = port_map.get(
                (u_str, str(port)), {})
            duration = max(
                stats.get('durationSec', 1), 1)
            link_key = (u_str, v_str)
            capacity = self._get_capacity(
                u_str, v_str)

            raw_tp = (stats.get('bytesSent', 0)
                      * 8) / 1e6 / duration

            if raw_tp > capacity:
                loss = min(
                    (raw_tp - capacity) / capacity,
                    1.0)
            else:
                pkts = stats.get('packetsSent', 0) \
                     + stats.get(
                         'packetsReceived', 0)
                loss = stats.get(
                    'packetsRxDropped', 0) / \
                    (pkts + 1)

            tp   = min(raw_tp, capacity)

            if tp > self.observed_max_tp.get(
                    link_key, 0):
                self.observed_max_tp[link_key] = \
                    tp * 1.1

            # raw instantaneous utilisation
            util_raw = min(tp / capacity, 1.0)

            # ---- EWMA smoothing (noise reduction) ----
            # Real congestion detectors smooth their inputs so a single
            # noisy sample (ACK bursts, brief measurement wobble, the
            # 9-vs-12 Mbps bidirectional effect) does not jerk the score.
            # Exponentially-weighted moving average:
            #     util = alpha*current + (1-alpha)*previous
            # alpha = 0.5 -> moderate smoothing. The SMOOTHED util feeds
            # the 4-factor congestion score and the link_usage_history
            # below; the raw tp/util are still reported in the edge
            # features. Lower alpha = smoother but laggier; raise toward
            # 0.7 if detection feels too slow, lower toward 0.3 if too
            # jumpy.
            alpha = 0.6
            prev_ewma = self.util_ewma.get(link_key, util_raw)
            util = alpha * util_raw + (1.0 - alpha) * prev_ewma
            self.util_ewma[link_key] = util

            self.link_usage_history.setdefault(
                link_key, []).append(util)
            if len(self.link_usage_history[
                    link_key]) > 5:
                self.link_usage_history[
                    link_key].pop(0)
            history = self.link_usage_history[
                link_key]

            # ---- Stability from RAW util (burst detection) ----
            # IMPORTANT: stability MUST be measured on the RAW util, not
            # the EWMA-smoothed value. Smoothing deliberately removes
            # variance, so if stab were computed from the smoothed history
            # a bursty link would look falsely STABLE and would not get the
            # instability penalty that raises its cost. We therefore keep a
            # separate RAW history just for stab, so the
            # burst -> high stab -> higher cost chain still works. The
            # SMOOTHED `history` above is used only by the score factors
            # (duration / acceleration / deviation / rate-anomaly), which
            # benefit from noise reduction.
            self.raw_usage_history.setdefault(
                link_key, []).append(util_raw)
            if len(self.raw_usage_history[
                    link_key]) > 5:
                self.raw_usage_history[
                    link_key].pop(0)
            raw_history = self.raw_usage_history[link_key]
            stab = torch.tensor(
                raw_history).std().item() \
                if len(raw_history) > 1 else 0.0

            if stab < 0.1 and tp > 0:
                self.stable_max_tp[link_key] = max(
                    self.stable_max_tp.get(
                        link_key, 0), tp)

            # ---- 4 Factor Congestion Score ----

            # Factor 1 — Sustained utilization (TWO-TIER)
            # PROACTIVE early warning. The duration counter accumulates
            # when EITHER:
            #   (a) the link is RISING while in the band (util > 0.55) —
            #       congestion is actively developing, so we want to catch
            #       it BEFORE it saturates (proactive on growth); OR
            #   (b) the link is sitting PERSISTENTLY HIGH (util > 0.80) —
            #       even if no longer rising, a link parked near saturation
            #       is a genuine danger and should remain flagged.
            # A link that rose and then PLATEAUED at a MODERATE level
            # (~0.60, not rising, not above 0.80) is treated as a stable,
            # normal operating point and does NOT keep accumulating — this
            # matches real traffic-engineering practice (you do not reroute
            # a link that is steadily coping). This is the two-tier rule:
            # rising-in-band OR persistently-high, but not a calm plateau.
            hist_len = len(history)
            rising = (
                hist_len >= 2
                and history[-1] > history[-2]
            )
            if (util > 0.55 and rising) or (util > 0.80):
                self.util_duration[link_key] = \
                    self.util_duration.get(
                        link_key, 0) + 1
            elif util < 0.45:
                # clearly idle — reset
                self.util_duration[link_key] = 0
            # else: moderate plateau (rose then flattened below 0.80) —
            # hold the counter (a brief dip should not erase the warning)
            # but do not keep growing it; the link is considered stable.

            duration_score = min(
                self.util_duration.get(
                    link_key, 0) / 3.0, 1.0)

            # Factor 2 — Acceleration
            if len(history) >= 3:
                change1 = history[-2] - history[-3]
                change2 = history[-1] - history[-2]
                acceleration = max(
                    change2 - change1, 0.0)
            else:
                acceleration = 0.0

            # Factor 3 — Deviation
            self.util_history_all.setdefault(
                link_key, []).append(util)
            if len(self.util_history_all[
                    link_key]) > 50:
                self.util_history_all[
                    link_key].pop(0)

            long_hist = self.util_history_all[
                link_key]
            long_avg  = sum(long_hist) / \
                        len(long_hist)
            deviation = max(util - long_avg, 0.0)

            # Factor 4 — Rate Anomaly
            if len(history) >= 2:
                current_change = abs(
                    history[-1] - history[-2])
            else:
                current_change = 0.0

            self.change_history.setdefault(
                link_key, []).append(current_change)
            if len(self.change_history[
                    link_key]) > 20:
                self.change_history[
                    link_key].pop(0)

            change_hist = self.change_history[
                link_key]
            avg_change  = sum(change_hist) / \
                          len(change_hist)

            if avg_change > 0:
                rate_ratio   = current_change / \
                               avg_change
                rate_anomaly = max(
                    rate_ratio - 1.0, 0.0) / 9.0
                rate_anomaly = min(
                    rate_anomaly, 1.0)
            else:
                rate_anomaly = 1.0 \
                    if current_change > 0.05 \
                    else 0.0

            congestion_score = min(
                0.30 * duration_score  +
                0.25 * acceleration    +
                0.25 * deviation       +
                0.20 * rate_anomaly,
                1.0
            )

            # Report RAW util in the edge features (not the smoothed one).
            # The reactive safety net in safe_learning checks util > 0.70
            # and must stay FAST — it should fire the moment utilisation is
            # genuinely high, not wait for an EWMA to catch up. The
            # congestion_score above already used the SMOOTHED util
            # internally (where noise-stability matters for proactive
            # detection), so reporting raw util here does not change the
            # score — it only keeps the reactive check responsive. stab is
            # likewise raw (burst detection). Net effect: proactive score
            # is smoothed/stable; reactive + stability are raw/fast.
            edge_features_base.append(
                [tp, loss, util_raw, stab,
                 congestion_score])
            edge_is_down.append([0.0])

        # use fixed edge_index — never changes
        edge_index     = self.fixed_edge_index
        edge_attr      = torch.tensor(
            edge_features_base, dtype=torch.float)
        edge_attr_down = torch.tensor(
            edge_is_down, dtype=torch.float)

        # raw = 6 features
        self.last_raw_edge_attr = torch.cat(
            [edge_attr, edge_attr_down], dim=-1)

        # ---- Temporal features ----
        if self.prev_edge_attr is not None and \
           self.prev_edge_attr.shape == \
           edge_attr.shape:
            delta = edge_attr - self.prev_edge_attr
        else:
            delta = torch.zeros_like(edge_attr)
        self.prev_edge_attr = edge_attr

        self.history.append(edge_attr)
        if len(self.history) > 3:
            self.history.pop(0)

        if len(self.history) > 1 and all(
            h.shape == edge_attr.shape
            for h in self.history
        ):
            trend = self.history[-1] - \
                    self.history[0]
        else:
            self.history = [edge_attr]
            trend = torch.zeros_like(edge_attr)

        combined   = torch.cat(
            [edge_attr, delta, trend], dim=-1)
        normalized = (combined - combined.mean(0)) \
                     / (combined.std(0) + 1e-6)

        normalized = torch.cat(
            [normalized, edge_attr_down], dim=-1)

        return Data(
            x=x,
            edge_index=edge_index,
            edge_attr=normalized  # (N, 16)
        )
