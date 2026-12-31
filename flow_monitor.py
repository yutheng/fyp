# flow_monitor.py
import time
import requests
from collections import namedtuple
from onos_config import get_onos_config


# ======================================================================
# FLOW IDENTITY — what counts as "one flow". Shared by execute.py,
# deploy.py and train.py (they import FlowKey / pair_key / PORT_AWARE
# from here), so every part of the controller agrees.
#
#   PORT_AWARE = False  (original behaviour)
#       A flow is a HOST PAIR: (src, dst). Two iperf connections between
#       the same two hosts are ONE flow and always share one path.
#
#   PORT_AWARE = True
#       A flow is a TCP/UDP CONNECTION: (src, dst, proto, sport, dport).
#       Two connections between the same hosts are TWO flows, each routed
#       and rerouted on its own. RL rules also match proto + ports.
#
# PORT_AWARE=True needs ONOS's reactive-forwarding app to match ports
# (matchIpv4Address=true, matchTcpUdpPorts=true), otherwise discovery
# never sees any ports.
# ======================================================================

PORT_AWARE = True         # <-- MASTER SWITCH (see header)

PROTO_TCP  = 6
PROTO_UDP  = 17
PROTO_NAME = {PROTO_TCP: 'tcp', PROTO_UDP: 'udp'}


class FlowKey(namedtuple('FlowKey', 'src dst proto sport dport')):
    """Identity of one flow. src/dst are node indices (0-based)."""
    __slots__ = ()

    @property
    def port_aware(self):
        """True if this key carries ports (a real 5-tuple)."""
        return self.sport is not None and self.dport is not None

    def reverse(self):
        """The same connection seen from the other side (ACK direction)."""
        return FlowKey(self.dst, self.src, self.proto,
                       self.dport, self.sport)

    def label(self, node_prefix='h'):
        """Short readable name, e.g. 'h4→h13' or 'h4→h13 [tcp 50412→5001]'."""
        base = f"{node_prefix}{self.src + 1}→{node_prefix}{self.dst + 1}"
        if not self.port_aware:
            return base
        pname = PROTO_NAME.get(self.proto, str(self.proto))
        return f"{base} [{pname} {self.sport}→{self.dport}]"


def pair_key(src, dst):
    """Key for a plain host pair (no ports)."""
    return FlowKey(src, dst, None, None, None)


def _to_int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def parse_criteria(criteria):
    """
    Pull the fields we care about out of an ONOS selector's criteria list.

    Returns a dict with: eth_type, src_mac, dst_mac, src_ip, dst_ip,
    proto, sport, dport (anything absent is None). Port criteria are read
    from TCP_SRC/TCP_DST (field 'tcpPort') or UDP_SRC/UDP_DST (field
    'udpPort'); proto comes from IP_PROTO (field 'protocol') and is
    inferred from the port criterion type if IP_PROTO is missing.
    """
    info = dict(eth_type=None, src_mac=None, dst_mac=None,
                src_ip=None, dst_ip=None,
                proto=None, sport=None, dport=None)
    for c in criteria:
        t = c.get('type')
        if t == 'ETH_TYPE':
            info['eth_type'] = c.get('ethType')
        elif t == 'ETH_SRC':
            info['src_mac'] = c.get('mac')
        elif t == 'ETH_DST':
            info['dst_mac'] = c.get('mac')
        elif t == 'IPV4_SRC':
            info['src_ip'] = c.get('ip', '').split('/')[0]
        elif t == 'IPV4_DST':
            info['dst_ip'] = c.get('ip', '').split('/')[0]
        elif t == 'IP_PROTO':
            info['proto'] = _to_int(c.get('protocol'))
        elif t in ('TCP_SRC', 'UDP_SRC'):
            info['sport'] = _to_int(c.get('tcpPort', c.get('udpPort')))
            if info['proto'] is None:
                info['proto'] = PROTO_TCP if t == 'TCP_SRC' else PROTO_UDP
        elif t in ('TCP_DST', 'UDP_DST'):
            info['dport'] = _to_int(c.get('tcpPort', c.get('udpPort')))
            if info['proto'] is None:
                info['proto'] = PROTO_TCP if t == 'TCP_DST' else PROTO_UDP
    return info


def make_key(src, dst, info):
    """
    Build the FlowKey for a rule whose selector was parsed into `info`.
    A full 5-tuple key only when PORT_AWARE is on AND the rule really has
    proto + both ports; otherwise a plain host-pair key.
    """
    if (PORT_AWARE and info['proto'] is not None
            and info['sport'] is not None and info['dport'] is not None):
        return FlowKey(src, dst, info['proto'],
                       info['sport'], info['dport'])
    return pair_key(src, dst)


# ======================================================================
# SERVICE TABLE — "what kind of traffic is this?" from SERVER ADDRESS +
# SERVER PORT. The knowledge-based first layer: instant, but only for
# servers we know (dedicated servers / announced ranges, e.g. Netflix
# Open Connect). Shared cloud/CDN IPs + port 443 can't be told apart
# this way — unknown traffic falls through as 'unknown' and is judged
# by its BEHAVIOUR instead (BehaviourTracker, below).
#
# Each row: (server address or subnet, proto, server port or None, class)
#   port None = any port on that server.
# A connection matches if EITHER end is the server (requests go TO the
# server, replies come FROM it).
# ======================================================================

SERVICE_TABLE = [
    ("192.168.1.8/32",  "tcp", 5002, "video"),   # burst demo: h2->h8
    ("192.168.1.13/32", "tcp", 5002, "video"),   # demo "video" service
    ("192.168.1.13/32", "tcp", 5001, "bulk"),    # demo steady download
    # more examples of the format (add your own):
    # ("192.168.1.9/32",  "tcp", None, "bulk"),  # any port on h9
    # ("192.168.1.0/24",  "udp", 5004, "voice"), # whole subnet, one port
]

# DECISION ORDER for a PROACTIVE warning (see BehaviourTracker.verdict):
#   1. Connection MATCHES the table -> follow its class rule below.
#      The table is trusted; behaviour is not asked.
#   2. NOT in the table ('unknown') -> BEHAVIOUR decides (rhythm +
#      forecast).
#
# Class rule = how many polls a proactive reroute may be HELD:
#     video : bursty by nature -> wait up to 2 polls for the burst to end
#     bulk  : 0 -> reroute immediately (normal behaviour)
#   A class missing here counts as 0.
# Patience must cover a chunk PLUS the delay of ONOS link statistics
# (refreshed every ~5 s by default): a warning stays on until the next
# statistics update shows the burst has ended, i.e. ~3-5 polls.
CLASS_PATIENCE = {
    'video': 5,
    'bulk':  0,
}

# Safety cap: no flow is ever held longer than this many consecutive polls,
# whatever the table or the forecast says — a wrong guess can't make the
# controller wait forever. Fault/degraded/reactive are never held at all.
MAX_HOLD = 6

# A burst's hold is considered OVER only after this many consecutive polls
# WITHOUT a warning. ONOS refreshes link statistics every ~5 s while the
# controller polls every 2 s, so a warning can flicker on/off/on within ONE
# burst; a 1-poll gap must not restart the count (it showed every hold as
# "1/N" and could let a long burst be held past the cap).
HOLD_RESET_GAP = 3

# Logging. False (default) = print only what can change a decision:
#   [Class]  only for services found in the SERVICE_TABLE (not "unknown")
#   [Rhythm] only when an unknown service BECOMES periodic, or stops being
#            periodic (steady / irregular never cause a hold, so they are
#            not printed)
# True = print every class and every rhythm status change (debugging).
BEHAVIOUR_LOG_ALL = True


class ServiceKey(namedtuple('ServiceKey', 'client server proto port')):
    """
    One SERVICE as seen by one client: (client node, server node, proto,
    server port). The client's random source port is dropped on purpose:
    a video player may open a NEW connection for each burst, but it is
    still the same service, so behaviour history is kept per service,
    not per short-lived connection.
    """
    __slots__ = ()

    def label(self, node_prefix='h'):
        base = (f"{node_prefix}{self.client + 1}→"
                f"{node_prefix}{self.server + 1}")
        if self.port is None:
            return base
        pname = PROTO_NAME.get(self.proto, str(self.proto))
        return f"{base} [{pname} :{self.port}]"


def _build_service_rules(table):
    import ipaddress
    rules = []
    for addr, proto, port, cls in table:
        pnum = {'tcp': PROTO_TCP, 'udp': PROTO_UDP}.get(proto)
        rules.append((ipaddress.ip_network(addr, strict=False),
                      pnum, port, cls))
    return rules


_SERVICE_RULES = _build_service_rules(SERVICE_TABLE)


def _table_lookup(node, proto, port):
    """Class for (server node, proto, port) from SERVICE_TABLE, or None."""
    import ipaddress
    ip = ipaddress.ip_address(f"192.168.1.{node + 1}")
    for net, pnum, tport, cls in _SERVICE_RULES:
        if ip not in net:
            continue
        if pnum is not None and proto is not None and pnum != proto:
            continue
        if tport is not None and tport != port:
            continue
        return cls
    return None


def describe_service_table():
    """Readable lines for the startup log."""
    lines = []
    for addr, proto, port, cls in SERVICE_TABLE:
        p = 'any' if port is None else port
        pat = CLASS_PATIENCE.get(cls, 0)
        lines.append(f"  {addr:18s} {proto}:{p:<5} → {cls:8s} "
                     f"(patience {pat})")
    return lines


def classify(key):
    """
    FlowKey -> (ServiceKey, class).

    1. Try the table with the DESTINATION as server (dst, dport), then
       with the SOURCE as server (src, sport) — covers both directions.
    2. No match -> class 'unknown'. We still need to know which end is
       the server so the ServiceKey is stable: servers listen on fixed,
       usually small ports; clients use random high ports (32768+), so
       the end with the SMALLER port is taken as the server.
    """
    cls = _table_lookup(key.dst, key.proto, key.dport)
    if cls is not None:
        return ServiceKey(key.src, key.dst, key.proto, key.dport), cls
    cls = _table_lookup(key.src, key.proto, key.sport)
    if cls is not None:
        return ServiceKey(key.dst, key.src, key.proto, key.sport), cls

    if not key.port_aware:
        return ServiceKey(key.src, key.dst, None, None), 'unknown'
    if key.sport < key.dport:          # source end looks like the server
        return ServiceKey(key.dst, key.src, key.proto, key.sport), 'unknown'
    return ServiceKey(key.src, key.dst, key.proto, key.dport), 'unknown'


class FlowMonitor:
    def __init__(
        self,
        onos_ip       = None,
        poll_interval = 0.5,
        rl_priority   = 50000,
    ):
        self.base_url, self.auth = get_onos_config(onos_ip)
        self.poll_interval = poll_interval
        self.rl_priority   = rl_priority
        self.id_map        = {}

        # delta-based tp baseline (ONOS byte counters)
        self.prev_flow_bytes = {}

        # cache of the last computed tp dict (FlowKey -> Mbps)
        self._last_flow_tp = {}

        # FlowKey -> cumulative bytes seen at the last discovery pass.
        # Lets callers plan the heaviest (data-direction) flow first.
        self.last_discovery_bytes = {}

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def update_id_map(self, id_map):
        self.id_map = id_map

    # NOTE: An event-driven interceptor thread was prototyped here during
    # development but was never used — it caused threading corruption when
    # run alongside the main loop, so both training and deployment use the
    # proven SINGLE-THREADED polling loop (see train.py / deploy.py) that
    # discovers active pairs via get_fwd_pairs() each cycle. The interceptor
    # code has been removed to keep this class to what is actually used.
    # (Event-driven interception remains possible future work.)

    def get_fwd_pairs(self):
        """
        Public wrapper around _get_fwd_pairs so the TRAINING loop can
        discover active flows itself — no interceptor thread needed.
        Returns a set of FlowKey (host pairs, or 5-tuples when
        PORT_AWARE is on).
        """
        return self._get_fwd_pairs()

    def _get_fwd_pairs(self, min_bytes=100000, min_rate_mbps=1.0):
        """
        (src_node, dst_node) pairs from fwd MAC rules that are ACTUALLY
        carrying traffic.

        Why the byte filter: start.py's discover_all_hosts() pings every
        host to every host, so ONOS's fwd app installs a MAC rule for
        ~all 182 pairs. Those discovery rules moved a few hundred bytes
        once and then went idle. Without filtering, get_fwd_pairs would
        report ~120 dead pairs, the planner would route all of them, and
        the coordinator would commit fake load on every link — poisoning
        the reward (episode 0 showed balance_pen maxed, reward -0.7).

        A real iperf flow moves megabytes (hundreds of thousands+ of
        bytes); a one-shot ping moves ~hundreds. So we only count a pair
        whose fwd rule has forwarded more than `min_bytes`.

        Why the ADDITIONAL rate filter: the byte filter uses CUMULATIVE
        bytes, so the TCP ACK return path of a long flow (e.g. h14→h1
        carrying acks for h1→h14) eventually crosses min_bytes too, even
        though its RATE is tiny (~0.2 Mbps). Managing those negligible
        return flows just clutters planning. So we also drop any pair
        whose MEASURED rate last episode (_last_flow_tp, from
        measure_pair_tp) was below min_rate_mbps. A pair with no
        measurement yet is kept (benefit of the doubt — it may be a new
        heavy flow that hasn't been measured). This removes low-rate ACK
        paths while never dropping a genuinely heavy flow.
        """
        try:
            flows = requests.get(
                f"{self.base_url}/flows",
                auth=self.auth,
                timeout=2
            ).json().get('flows', [])
        except Exception:
            return set()

        # accumulate bytes per flow key; a flow may have rules on
        # several switches, take the MAX (true forwarded count)
        pair_bytes = {}
        for flow in flows:
            if flow.get('state') != 'ADDED':
                continue
            if flow.get('priority', 0) >= self.rl_priority:
                continue

            info = parse_criteria(
                flow.get('selector', {}).get('criteria', []))
            if not info['src_mac'] or not info['dst_mac']:
                continue
            src_node = self.mac_to_node(info['src_mac'])
            dst_node = self.mac_to_node(info['dst_mac'])
            if src_node is None or dst_node is None:
                continue

            key = make_key(src_node, dst_node, info)
            # Port-aware mode manages TCP/UDP connections only. ARP/ICMP
            # and other port-less rules have no 5-tuple, so skip them.
            if PORT_AWARE and not key.port_aware:
                continue
            b = flow.get('bytes', 0)
            if b > pair_bytes.get(key, 0):
                pair_bytes[key] = b

        self.last_discovery_bytes = pair_bytes

        # byte filter — real traffic, not ping leftovers
        candidates = {key for key, b in pair_bytes.items()
                      if b >= min_bytes}

        # rate filter — drop pairs whose MEASURED rate last episode was
        # negligible (TCP ACK return paths). Keep pairs with no
        # measurement yet (could be a new heavy flow).
        last_tp = getattr(self, '_last_flow_tp', {}) or {}
        kept = set()
        for key in candidates:
            rate = last_tp.get(key, None)
            if rate is None or rate >= min_rate_mbps:
                kept.add(key)
        return kept

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def mac_to_node(self, mac):
        """00:00:00:00:00:0X → node X-1"""
        try:
            last = int(mac.split(':')[-1], 16)
            if last < 1 or last > 14:
                return None
            return last - 1
        except Exception:
            return None

    def ip_to_node(self, ip):
        """192.168.1.X → node X-1"""
        try:
            return int(ip.split('.')[-1]) - 1
        except Exception:
            return None

    def node_to_ip(self, node):
        return f"192.168.1.{node + 1}"

    # ------------------------------------------------------------------
    # Active pair detection
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # MEASUREMENT
    # ------------------------------------------------------------------

    def measure_pair_tp(self, processor, window_s=2.0):
        """
        ARCHITECTURE-CORRECT per-pair throughput, measured from ONOS only
        (no host iperf logs). For REPORTING/summaries — the control loop
        and the reward get their load signal from per-LINK utilisation in
        parser.py (current_tp), which ONOS measures directly.

        How it works: a flow's (src,dst) RL rule lives on the switches
        along its path. We read each RL rule's `bytes` counter from ONOS
        twice, window_s apart, and take the delta -> rate. We take the
        MAX delta across the switches on the path (every switch on the
        path forwards the same packets, so the max is the flow's true
        rate; a switch whose rule was just installed has a smaller delta).

        Caveat: ONOS updates flow byte-counters roughly every 5s, so a 2s
        window can under/over-shoot a little. This is fine for a SUMMARY
        readout. It is deliberately NOT used to drive routing or reward —
        those use the parser's per-link current_tp, which is the proper
        ONOS-sourced load signal.

        Returns (src_node, dst_node) -> tp_mbps.
        """
        s1 = self._sample_flow_bytes()
        time.sleep(window_s)
        s2 = self._sample_flow_bytes()

        result = {}
        for key, b2 in s2.items():
            b1 = s1.get(key)
            if b1 is None:
                continue                      # appeared mid-window
            delta = b2 - b1
            if delta < 0:
                continue                      # counter reset on reroute
            result[key] = (delta * 8) / 1e6 / window_s
        self._last_flow_tp = result
        return result

        """
        ONOS byte-counter throughput (kept as a fallback). Prefer
        measure_pair_tp() and parser current_tp are the live signals; this
        over a 2s window. Returns (src_node, dst_node) -> tp_mbps.
        """
        sample1 = self._sample_flow_bytes()
        time.sleep(window_s)
        sample2 = self._sample_flow_bytes()

        result = {}
        for key, b2 in sample2.items():
            b1 = sample1.get(key)
            if b1 is None:
                result[key] = 1.0
                continue
            delta = b2 - b1
            if delta < 0:
                result[key] = 1.0
                continue
            result[key] = (delta * 8) / 1e6 / window_s

        self._last_flow_tp = result
        return result

    def _sample_flow_bytes(self):
        """FlowKey -> cumulative bytes, read from the RL rules in ONOS."""
        try:
            flows = requests.get(
                f"{self.base_url}/flows",
                auth=self.auth,
                timeout=3
            ).json().get('flows', [])
        except Exception:
            return {}

        pair_bytes = {}
        for flow in flows:
            if flow.get('state') != 'ADDED':
                continue
            if flow.get('priority', 0) < self.rl_priority:
                continue
            info = parse_criteria(
                flow.get('selector', {}).get('criteria', []))
            is_ipv4 = info['eth_type'] in ('0x0800', '0x800', '2048')
            if not is_ipv4 or not info['src_ip'] or not info['dst_ip']:
                continue
            s = self.ip_to_node(info['src_ip'])
            d = self.ip_to_node(info['dst_ip'])
            if s is None or d is None:
                continue
            key = make_key(s, d, info)
            b   = flow.get('bytes', 0)
            if b > pair_bytes.get(key, 0):
                pair_bytes[key] = b
        return pair_bytes

    def get_flow_tp(self):
        """ONOS delta-based tp (legacy helper; prefer parser current_tp)."""
        pair_bytes = self._sample_flow_bytes()

        now    = time.time() * 1000
        result = {}
        for key, curr_bytes in pair_bytes.items():
            prev = self.prev_flow_bytes.get(key)
            self.prev_flow_bytes[key] = (curr_bytes, now)
            if prev is None:
                result[key] = 1.0
                continue
            prev_bytes, prev_t = prev
            dt_s = (now - prev_t) / 1000.0
            if dt_s < 0.5:
                result[key] = 1.0
                self.prev_flow_bytes[key] = prev
                continue
            delta = curr_bytes - prev_bytes
            if delta < 0:
                result[key] = 1.0
                continue
            result[key] = (delta * 8) / 1e6 / dt_s

        gone = set(self.prev_flow_bytes.keys()) - set(pair_bytes.keys())
        for key in gone:
            del self.prev_flow_bytes[key]

        self._last_flow_tp = result
        return result

    def record_episode_tp(self):
        return self.get_flow_tp()

    def reset_tp_tracking(self):
        pass

    def get_path_tp(self, path, flow_tp):
        """Legacy: tp of the host pair at the ends of `path`."""
        return flow_tp.get(pair_key(path[0], path[-1]), 1.0)

    def get_avg_tp(self, flow_tp, min_mbps=0.05):
        """
        Average throughput over flows ACTUALLY moving data. Excludes
        near-idle rules (tp <= min_mbps) and the 1.0 'pending' sentinel
        so the figure isn't dragged toward zero by reverse/idle rules.
        """
        vals = [
            v for v in flow_tp.values()
            if v > min_mbps and abs(v - 1.0) > 1e-9
        ]
        if not vals:
            return 0.0
        return sum(vals) / len(vals)

    # ------------------------------------------------------------------
    # REROUTING
    # ------------------------------------------------------------------

    def get_affected_flows(self, congested_edges,
                           executor_active_flows):
        affected = []
        for key, path in executor_active_flows.items():
            for hop in range(len(path) - 1):
                if (path[hop], path[hop + 1]) in congested_edges:
                    affected.append({
                        'key' : key,
                        'src' : key.src,
                        'dst' : key.dst,
                        'path': path,
                    })
                    break
        return affected

    # ------------------------------------------------------------------
    # LOGGING
    # ------------------------------------------------------------------

    def summary(self, executor_active_flows, flow_tp=None):
        if flow_tp is None:
            flow_tp = self._last_flow_tp
        fwd_pairs = self._get_fwd_pairs()

        print("\n──── Flow Monitor Summary ────")
        if not executor_active_flows:
            print("  No active flows tracked")
        for key, path in executor_active_flows.items():
            tp_est = flow_tp.get(key, 1.0)
            print(
                f"  {key.label('s')} | "
                f"path={path} | "
                f"tp≈{tp_est:.2f}Mbps | 📋 planned"
            )

        print(
            f"  Planned : {len(executor_active_flows)} pairs | "
            f"fwd active: {len(fwd_pairs)} | "
            f"Avg tp: {self.get_avg_tp(flow_tp):.2f} Mbps"
        )
        print("──────────────────────────────\n")


# ======================================================================
# BEHAVIOUR TRACKER — "will this busy moment last, or is it the usual
# burst?"
#
# Proactive detection looks only at the LINK's last few polls, so the
# start of a harmless video burst and the start of real congestion look
# the same (both rising fast). This tracker adds MEMORY OF THE TRAFFIC:
#
#   1. per-service throughput history (one sample per ONOS stats update)
#   2. RHYTHM detection by autocorrelation: shift the history by k samples
#      and measure how well it lines up with itself. A strong match at
#      some k means the traffic repeats every k samples (ON/OFF bursts).
#      The period is MEASURED from the data, not set by hand.
#   3. FORECAST (seasonal naive): "the next value will look like the value
#      one period ago". If the service is ON now and the forecast says it
#      drops back within `horizon` samples, the congestion is TRANSIENT.
#
# Status per service:
#   learning  — not enough history yet (< min_samples)
#   steady    — throughput roughly flat (low variation)
#   periodic  — repeating pattern found (period + strength reported)
#   irregular — varies a lot but with no repeating pattern
#
# Sampling: ONOS refreshes flow byte counters every flowPollFrequency
# seconds (default 5). Each rule's `lastSeen` stamp tells us when its
# counter was last refreshed, so we only take a sample when the stamp
# moves — otherwise polling every 2s would see "0, 0, big jump" stair
# steps and invent a fake rhythm. Lower flowPollFrequency (e.g. 2) for
# finer samples.
# ======================================================================

from collections import deque


class BehaviourTracker:
    def __init__(self, onos_ip=None, rl_priority=50000,
                 history=40, min_samples=8,
                 acf_min=0.5, cv_min=0.3, horizon=2,
                 idle_gap_s=6.0, forget_s=120.0, verbose=True):
        self.base_url, self.auth = get_onos_config(onos_ip)
        self.rl_priority = rl_priority
        self.history     = history       # samples kept per service
        self.min_samples = min_samples   # needed before judging rhythm
        self.acf_min     = acf_min       # min autocorrelation = "periodic"
        self.cv_min      = cv_min        # min variation = "not steady"
        self.horizon     = horizon       # samples ahead the forecast looks
        self.idle_gap_s  = idle_gap_s    # no rules this long -> record 0
        self.forget_s    = forget_s      # idle this long -> forget service
        self.verbose     = verbose

        self._prev      = {}   # (FlowKey, device) -> (bytes, stamp_ms)
        self._conn_rate = {}   # FlowKey -> latest Mbps
        self._seen      = set()          # FlowKeys already [Class]-logged
        self.series     = {}   # ServiceKey -> deque of Mbps samples
        self.times      = {}   # ServiceKey -> deque of sample wall times
        self.cls        = {}   # ServiceKey -> class
        self._last_seen = {}   # ServiceKey -> wall time traffic last seen
        self._status    = {}   # ServiceKey -> last logged status
        self._pending   = {}   # ServiceKey -> (new status, polls seen)
        self._tick      = 0    # update() calls so far (= control polls)
        self._held      = {}   # FlowKey -> (consecutive holds, last tick)
        self.last_changed = False  # see verdict()

    # ------------------------------------------------------------------
    # sampling
    # ------------------------------------------------------------------

    @staticmethod
    def _stamp(flow, now_ms):
        """When ONOS last refreshed this rule's counters (ms)."""
        ls = flow.get('lastSeen')
        if ls:
            return float(ls)
        life = flow.get('life')
        if life is not None:
            return float(life) * 1000.0
        return now_ms                    # no stamp available: wall clock

    def update(self):
        """Read RL-rule counters once; add a sample to each service whose
        counters ONOS refreshed. Call once per control-loop poll."""
        now = time.time()
        self._tick += 1
        try:
            flows = requests.get(f"{self.base_url}/flows",
                                 auth=self.auth,
                                 timeout=3).json().get('flows', [])
        except Exception:
            return

        fresh, present, seen_pk = {}, set(), set()
        for flow in flows:
            if flow.get('state') != 'ADDED':
                continue
            if flow.get('priority', 0) < self.rl_priority:
                continue
            info = parse_criteria(
                flow.get('selector', {}).get('criteria', []))
            if not info['src_ip'] or not info['dst_ip']:
                continue
            try:
                s = int(info['src_ip'].split('.')[-1]) - 1
                d = int(info['dst_ip'].split('.')[-1]) - 1
            except ValueError:
                continue
            key = make_key(s, d, info)
            present.add(key)

            pk = (key, flow.get('deviceId'))
            seen_pk.add(pk)
            b  = flow.get('bytes', 0)
            st = self._stamp(flow, now * 1000.0)
            prev = self._prev.get(pk)
            if prev is not None and st <= prev[1]:
                continue                 # counter not refreshed yet
            self._prev[pk] = (b, st)
            if prev is None or b < prev[0]:
                continue                 # first sight / rule reinstalled
            rate = (b - prev[0]) * 8 / 1e6 / ((st - prev[1]) / 1000.0)
            # every switch on the path forwards the same packets; the max
            # is the truest rate (a just-installed rule reads lower)
            fresh[key] = max(fresh.get(key, 0.0), rate)

        for pk in list(self._prev):
            if pk not in seen_pk:
                del self._prev[pk]
        for key in list(self._conn_rate):
            if key not in present:
                del self._conn_rate[key]
        self._conn_rate.update(fresh)

        # ---- classify new connections ----
        for key in present:
            if key in self._seen:
                continue
            svc, cls = classify(key)
            self._seen.add(key)
            self._seen.add(key.reverse())
            if svc not in self.cls and self.verbose and \
               (cls != 'unknown' or BEHAVIOUR_LOG_ALL):
                shown = key if key.dst == svc.server else key.reverse()
                print(f"[Class] {shown.label()} → service "
                      f"{svc.label()} = {cls}")
            self.cls[svc] = cls
        self._seen &= present | {k.reverse() for k in present}

        # ---- per-service samples ----
        by_svc = {}
        for key in present:
            by_svc.setdefault(classify(key)[0], []).append(key)

        for svc, keys in by_svc.items():
            self._last_seen[svc] = now
            if not any(k in fresh for k in keys):
                continue                 # nothing refreshed this poll
            total = sum(self._conn_rate.get(k, 0.0) for k in keys)
            self._add(svc, total, now)

        # services whose rules are gone: traffic stopped -> record 0,
        # and forget them after a long silence
        for svc in list(self.series):
            if svc in by_svc:
                continue
            idle = now - self._last_seen.get(svc, now)
            if idle > self.forget_s:
                for d in (self.series, self.times, self.cls,
                          self._last_seen, self._status, self._pending):
                    d.pop(svc, None)
            elif now - self.times[svc][-1] > self.idle_gap_s:
                self._add(svc, 0.0, now)

        if self.verbose:
            self._log_changes()

    def _add(self, svc, mbps, now):
        if svc not in self.series:
            self.series[svc] = deque(maxlen=self.history)
            self.times[svc]  = deque(maxlen=self.history)
        self.series[svc].append(mbps)
        self.times[svc].append(now)

    # ------------------------------------------------------------------
    # rhythm + forecast
    # ------------------------------------------------------------------

    def rhythm(self, svc):
        """
        Analyse one service's history. Returns a dict with:
          status, n, mean, cv, and — when periodic — period (samples),
          period_s (seconds), acf (match strength 0..1), on (bursting
          now?), forecast (next `horizon` predicted Mbps values).
        """
        s = list(self.series.get(svc, ()))
        n = len(s)
        out = {'status': 'learning', 'n': n}
        if n < self.min_samples:
            return out
        mean = sum(s) / n
        var  = sum((x - mean) ** 2 for x in s) / n
        cv   = (var ** 0.5) / mean if mean > 0.05 else 0.0
        out.update(mean=mean, cv=cv)
        if cv < self.cv_min:
            out['status'] = 'steady'
            return out

        # autocorrelation: how well does the history match itself
        # shifted by `lag` samples? (1.0 = perfect repeat, -1 = opposite)
        acf = {}
        for lag in range(1, n // 2 + 1):     # need >= 2 full cycles
            num = sum((s[t] - mean) * (s[t + lag] - mean)
                      for t in range(n - lag))
            acf[lag] = (num / (n - lag)) / var if var > 0 else 0.0

        # A real rhythm goes up AND down: shifted by half a period it
        # lines up with its opposite, so the match first drops BELOW 0.
        # A one-off step (flow started/stopped, 3,3,3,0,0,0) matches
        # itself at every small shift and never dips — not a rhythm.
        # So only look for the peak AFTER the first dip below zero, and
        # take the SMALLEST lag near the best match (lag 12 also matches
        # a 6-sample rhythm, but 6 is the real period).
        dip = next((lag for lag in sorted(acf) if acf[lag] < 0), None)
        best_lag, best_r = None, -1.0
        if dip is not None:
            cands = {lag: r for lag, r in acf.items() if lag > dip}
            if cands:
                top = max(cands.values())
                best_lag = min(lag for lag, r in cands.items()
                               if r >= top - 0.05)
                best_r = cands[best_lag]

        if best_lag is None or best_r < self.acf_min:
            out['status'] = 'irregular'
            out['acf'] = max(best_r, 0.0)
            return out

        t = list(self.times[svc])
        gaps = sorted(t[i + 1] - t[i] for i in range(len(t) - 1))
        dt = gaps[len(gaps) // 2] if gaps else 0.0     # median spacing

        # seasonal-naive forecast: value at (now + i) ≈ value one period
        # earlier, i.e. s[n-1+i-lag]
        forecast = [s[n - 1 + i - best_lag]
                    for i in range(1, self.horizon + 1)]
        out.update(status='periodic', period=best_lag,
                   period_s=best_lag * dt, acf=best_r,
                   on=s[-1] > mean, forecast=forecast)
        return out

    def conn_rate(self, key):
        """Latest measured Mbps of one connection, or None."""
        return self._conn_rate.get(key)

    def verdict(self, key):
        """
        For a flow on a link that just raised a PROACTIVE warning, decide
        'HOLD' (wait — congestion expected to clear by itself) or
        'REROUTE'. Returns (verdict, ServiceKey, class, reason).

        1. In SERVICE_TABLE -> its class rule (CLASS_PATIENCE).
        2. Unknown          -> behaviour: HOLD only if the service is
           periodic, bursting now, and forecast to drop back within
           `horizon` samples.
        Either way, never more than MAX_HOLD consecutive holds.
        """
        svc, cls = classify(key)
        r = self.rhythm(svc)

        # hold counter for the CURRENT burst: resets only once the warning
        # has been gone for HOLD_RESET_GAP polls (short flickers keep it)
        count, last = self._held.get(key, (0, -10))
        if last < self._tick - HOLD_RESET_GAP:
            count = 0

        # Reasons are written as plain sentences for the deploy log:
        #   HOLD    -> "<what it is> — <why wait> (n of max N polls)"
        #   REROUTE -> "<what it is> — <why move>"
        # last_changed: did behaviour CHANGE the outcome this time? True
        # for a hold, or for a reroute that ends a hold. False when the
        # answer is simply the controller's normal "reroute" (deploy then
        # prints nothing extra — the [Reroute] line says it all).
        def hold(reason, limit):
            limit = min(limit, MAX_HOLD)
            self.last_changed = True
            if count >= limit:         # waited long enough -> act
                self._held[key] = (count, self._tick)
                return ('REROUTE', svc, cls,
                        f"waited {count} polls and the link is still busy "
                        f"— not a short burst, rerouting")
            self._held[key] = (count + 1, self._tick)
            return ('HOLD', svc, cls,
                    f"{reason} ({count + 1} of max {limit} polls)")

        def go(reason):
            # keep the count: while this warning continues, a used-up
            # grace period stays used up (it only resets once the warning
            # has been gone for HOLD_RESET_GAP polls — see above)
            self._held[key] = (count, self._tick)
            self.last_changed = count > 0      # ends an earlier hold?
            return 'REROUTE', svc, cls, reason

        # 1. IN THE TABLE -> follow the class rule (behaviour not asked)
        if cls != 'unknown':
            patience = CLASS_PATIENCE.get(cls, 0)
            if patience > 0:
                return hold(f"{cls} service (service table) — warning is "
                            f"likely a burst, waiting instead of rerouting",
                            patience)
            return go(f"{cls} service (service table) — reroute "
                      f"immediately")

        # 2. NOT IN THE TABLE -> behaviour decides
        if r['status'] == 'periodic':
            if r['on'] and min(r['forecast']) < r['mean']:
                return hold(f"unknown traffic that repeats every "
                            f"~{r['period_s']:.0f}s — this burst should "
                            f"end soon, waiting instead of rerouting",
                            MAX_HOLD)
            return go("unknown traffic that repeats, but this burst is not "
                      "about to end — rerouting")
        if r['status'] == 'learning':
            return go(f"unknown traffic, pattern not learned yet "
                      f"({r['n']}/{self.min_samples} samples) — rerouting")
        if r['status'] == 'steady':
            return go("unknown traffic with steady load — real "
                      "congestion, rerouting")
        return go("unknown traffic with no repeating pattern — "
                  "rerouting")

    # ------------------------------------------------------------------
    # logging
    # ------------------------------------------------------------------

    def _log_changes(self, confirm=3):
        """
        Print a [Rhythm] line only when a service's STATUS changes
        (periodic / steady / irregular) — not when the estimated period
        shifts (with ONOS statistics every ~5 s there are only a few
        samples per cycle, so the estimate jumps between the period and
        its multiples). A new status must also be seen on `confirm`
        consecutive polls before it is printed, so a status that briefly
        flickers is not reported.
        """
        for svc in self.series:
            r = self.rhythm(svc)
            status = r['status']
            if status == 'learning':
                continue
            if self._status.get(svc) == status:
                self._pending.pop(svc, None)        # back to the shown one
                continue
            seen, n = self._pending.get(svc, (None, 0))
            n = n + 1 if seen == status else 1
            self._pending[svc] = (status, n)
            if n < confirm:
                continue
            self._pending.pop(svc, None)
            was = self._status.get(svc)
            self._status[svc] = status
            cls = self.cls.get(svc, 'unknown')
            if not BEHAVIOUR_LOG_ALL:
                # table services follow the table; only periodic matters
                if cls != 'unknown':
                    continue
                if status != 'periodic':
                    if was == 'periodic':
                        print(f"[Rhythm] {svc.label()} ({cls}): no longer "
                              f"periodic — will be rerouted normally")
                    continue
            if status == 'periodic':
                print(f"[Rhythm 🎵] {svc.label()} ({cls}): PERIODIC — "
                      f"repeats every ~{r['period_s']:.0f}s, "
                      f"match {r['acf']:.2f}, mean {r['mean']:.1f}Mbps")
            else:
                print(f"[Rhythm] {svc.label()} ({cls}): {status} "
                      f"(mean {r['mean']:.1f}Mbps, "
                      f"variation {r['cv']:.2f})")
