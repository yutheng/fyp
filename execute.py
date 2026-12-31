# execute.py
import requests

from flow_monitor import (FlowKey, pair_key, parse_criteria, make_key,
                     PROTO_TCP, PROTO_UDP)
from onos_config import get_onos_config


class FlowExecutor:
    def __init__(self, onos_ip=None):
        self.base_url, self.auth = get_onos_config(onos_ip)
        self.active_flows = {}  # FlowKey -> path  (see flow_monitor.py)
        self.app_id       = "org.onosproject.rest"

    def clear_all_flows(self):
        """
        Clears RL-installed flow rules from ONOS by deleting each
        high-priority rule (priority>=50000, appId org.onosproject.rest)
        individually via DELETE /flows/{deviceId}/{flowId}.
        """
        try:
            flows = requests.get(
                f"{self.base_url}/flows",
                auth=self.auth,
                timeout=5
            ).json().get('flows', [])
        except Exception as e:
            print(f"[FlowExecutor] List error: {e}")
            return

        deleted = 0
        for flow in flows:
            if flow.get('priority', 0) < 50000:
                continue
            device_id = flow.get('deviceId')
            flow_id   = flow.get('id')
            if not device_id or not flow_id:
                continue
            try:
                resp = requests.delete(
                    f"{self.base_url}/flows/"
                    f"{device_id}/{flow_id}",
                    auth=self.auth,
                    timeout=3
                )
                if resp.status_code in (200, 204):
                    deleted += 1
            except Exception:
                pass
        return deleted

    def _node_to_ip(self, node_idx):
        """Node index → 192.168.1.{node+1}"""
        return f"192.168.1.{node_idx + 1}"

    def _path_cost(self, path, cost, edge_index):
        """
        Sum the cost of every hop along a path under the given cost
        vector. Returns 1e9 if any hop no longer exists (broken path).
        """
        edge_cost = {}
        for i in range(edge_index.shape[1]):
            u = edge_index[0][i].item()
            v = edge_index[1][i].item()
            edge_cost[(u, v)] = cost[i].item()

        total = 0.0
        for hop in range(len(path) - 1):
            u, v = path[hop], path[hop + 1]
            c = edge_cost.get((u, v))
            if c is None:
                return 1e9
            total += c
        return total

    def _install_flow(self, device_id, out_port,
                      src_ip, dst_ip,
                      proto=None, sport=None, dport=None,
                      priority=50000,
                      idle_timeout=10):
        """
        Pushes ONE flow rule to ONE switch.

        priority=50000 beats org.onosproject.fwd so RL rules win for the
        specific flow. Matches ETH_TYPE + IPV4_SRC + IPV4_DST, and — when
        proto/sport/dport are given (port-aware mode) — also IP_PROTO and
        the TCP/UDP ports, so the rule covers ONE connection instead of
        every connection between the two hosts. idle_timeout=10 lets the
        switch auto-remove the rule when its traffic stops.
        """
        criteria = [
            {"type": "ETH_TYPE", "ethType": "0x0800"},
            {"type": "IPV4_SRC", "ip": f"{src_ip}/32"},
            {"type": "IPV4_DST", "ip": f"{dst_ip}/32"},
        ]
        if (proto in (PROTO_TCP, PROTO_UDP)
                and sport is not None and dport is not None):
            criteria.append({"type": "IP_PROTO", "protocol": proto})
            if proto == PROTO_TCP:
                criteria.append({"type": "TCP_SRC", "tcpPort": sport})
                criteria.append({"type": "TCP_DST", "tcpPort": dport})
            else:
                criteria.append({"type": "UDP_SRC", "udpPort": sport})
                criteria.append({"type": "UDP_DST", "udpPort": dport})
        flow = {
            "priority":    priority,
            "timeout":     idle_timeout,
            "isPermanent": False,
            "deviceId":    device_id,
            "appId":       self.app_id,
            "treatment": {
                "instructions": [{
                    "type": "OUTPUT",
                    "port": str(out_port)
                }]
            },
            "selector": {"criteria": criteria}
        }
        try:
            resp = requests.post(
                f"{self.base_url}/flows/{device_id}",
                json=flow,
                auth=self.auth,
                timeout=3
            )
            if resp.status_code != 201:
                print(
                    f"[FlowExecutor] ❌ "
                    f"{device_id}: {resp.status_code}")
        except Exception as e:
            print(f"[FlowExecutor] Error {device_id}: {e}")

    def push_path(self, path, id_map_reverse,
                  port_map, verbose=False,
                  force=False,
                  cost=None, edge_index=None,
                  hysteresis=0.85,
                  allow_fault_override=False,
                  flow=None):
        """
        Installs per-flow rules for one path, SYMMETRICALLY: the forward
        direction (src_ip -> dst_ip) AND the reverse direction
        (dst_ip -> src_ip) are installed along the SAME chain of
        switches. So reply/ACK traffic follows the identical route back,
        giving one coherent symmetric flow instead of two
        independently-routed directions.

        `flow` is the FlowKey identifying the flow (see flow_monitor.py). If
        omitted, the host pair (path[0], path[-1]) is used — the original
        behaviour. If the key carries ports, the rules match proto +
        ports too (forward: sport->dport, reverse: dport->sport).

        REINSTALL SUPPRESSION: if the same path is already active for
        this flow, skip reinstalling so ONOS byte counters keep
        accumulating.

        HYSTERESIS: if a DIFFERENT path is active and cost+edge_index are
        given, only switch when the new path is at least (1-hysteresis)
        cheaper. allow_fault_override=True forces the switch (down link).

        Returns True if rules were installed/changed, False if skipped.
        """
        if len(path) < 2:
            return False

        src_node  = path[0]
        dst_node  = path[-1]
        key       = flow if flow is not None \
                    else pair_key(src_node, dst_node)
        old_path  = self.active_flows.get(key)

        # 1. SUPPRESS identical reinstall
        if not force and old_path == path:
            return False

        # 2. HYSTERESIS
        if (
            not force
            and old_path is not None
            and old_path != path
            and cost is not None
            and edge_index is not None
            and not allow_fault_override
        ):
            old_cost = self._path_cost(old_path, cost, edge_index)
            new_cost = self._path_cost(path, cost, edge_index)
            if new_cost >= old_cost * hysteresis:
                return False

        src_ip    = self._node_to_ip(src_node)
        dst_ip    = self._node_to_ip(dst_node)
        onos_path = [id_map_reverse[node] for node in path]

        # if path CHANGED, remove old rules (both directions) first
        if old_path is not None and old_path != path:
            self._remove_path_rules(
                old_path, id_map_reverse, key)

        # ---- FORWARD direction: src_ip -> dst_ip ----
        for i in range(len(onos_path) - 1):
            src_dev  = onos_path[i]
            dst_dev  = onos_path[i + 1]
            out_port = port_map.get((src_dev, dst_dev))
            if out_port is None:
                if verbose:
                    print(f"[FlowExecutor] ❌ No port: "
                          f"{src_dev}→{dst_dev}")
                continue
            self._install_flow(src_dev, out_port, src_ip, dst_ip,
                               key.proto, key.sport, key.dport)

        # ---- REVERSE direction: dst_ip -> src_ip, SAME switches ----
        # reply/ACK traffic follows the identical route back (symmetric)
        rev = list(reversed(onos_path))
        for i in range(len(rev) - 1):
            src_dev  = rev[i]
            dst_dev  = rev[i + 1]
            out_port = port_map.get((src_dev, dst_dev))
            if out_port is None:
                if verbose:
                    print(f"[FlowExecutor] ❌ No port (rev): "
                          f"{src_dev}→{dst_dev}")
                continue
            # swapped IPs (and ports): matches the return traffic
            self._install_flow(src_dev, out_port, dst_ip, src_ip,
                               key.proto, key.dport, key.sport)

        self.active_flows[key] = path

        if verbose:
            path_str = "→".join(f"s{n+1}" for n in path)
            print(
                f"[FlowExecutor] s{src_node+1}→s{dst_node+1} "
                f"({src_ip}↔{dst_ip}) {path_str} ✅")
        return True

    def _remove_path_rules(self, path,
                           id_map_reverse,
                           key):
        """
        Removes the rules for one flow along each switch on `path`, for
        BOTH directions, so symmetric rules are cleaned up together when
        a path changes.

        Pair mode (key has no ports): remove every priority>=50000 rule
        whose IPs are this src/dst pair (either direction) — original
        behaviour.
        Port mode (key has ports): remove ONLY this connection's forward
        rule (src->dst, sport->dport) and reverse rule (dst->src,
        dport->sport), leaving the host pair's OTHER connections alone.
        """
        src_ip = self._node_to_ip(key.src)
        dst_ip = self._node_to_ip(key.dst)
        onos_path = [id_map_reverse[node] for node in path]
        for dev in onos_path:
            try:
                flows = requests.get(
                    f"{self.base_url}/flows/{dev}",
                    auth=self.auth,
                    timeout=3
                ).json().get('flows', [])
                for f in flows:
                    if f.get('priority', 0) < 50000:
                        continue
                    info = parse_criteria(
                        f.get('selector', {}).get('criteria', []))
                    if key.port_aware:
                        fwd = (info['src_ip'] == src_ip
                               and info['dst_ip'] == dst_ip
                               and info['proto'] == key.proto
                               and info['sport'] == key.sport
                               and info['dport'] == key.dport)
                        rev = (info['src_ip'] == dst_ip
                               and info['dst_ip'] == src_ip
                               and info['proto'] == key.proto
                               and info['sport'] == key.dport
                               and info['dport'] == key.sport)
                        match = fwd or rev
                    else:
                        ips = {info['src_ip'], info['dst_ip']}
                        match = src_ip in ips and dst_ip in ips
                    if match:
                        fid = f.get('id')
                        requests.delete(
                            f"{self.base_url}/flows/{dev}/{fid}",
                            auth=self.auth,
                            timeout=3
                        )
            except Exception:
                pass

    def remove_flow(self, key, dst_node=None):
        """Forget a flow. Accepts a FlowKey, or (src_node, dst_node)."""
        if dst_node is not None:
            key = pair_key(key, dst_node)
        if key in self.active_flows:
            del self.active_flows[key]

    def sync_active_flows(self):
        """
        Prune active_flows entries whose ONOS rules have expired via
        idle_timeout, so reinstall-suppression compares against the true
        current state. Returns the number of expired flows pruned.
        """
        try:
            flows = requests.get(
                f"{self.base_url}/flows",
                auth=self.auth,
                timeout=5
            ).json().get('flows', [])
        except Exception:
            return 0

        live_keys = set()
        for f in flows:
            if f.get('state') != 'ADDED':
                continue
            if f.get('priority', 0) < 50000:
                continue
            info = parse_criteria(
                f.get('selector', {}).get('criteria', []))
            if info['src_ip'] and info['dst_ip']:
                try:
                    s_node = int(info['src_ip'].split('.')[-1]) - 1
                    d_node = int(info['dst_ip'].split('.')[-1]) - 1
                    k = make_key(s_node, d_node, info)
                    live_keys.add(k)
                    # a symmetric flow also leaves reverse rules; count
                    # the flow as live if EITHER direction exists
                    live_keys.add(k.reverse())
                except Exception:
                    pass

        pruned = 0
        for key in list(self.active_flows.keys()):
            if key not in live_keys:
                del self.active_flows[key]
                pruned += 1
        return pruned
