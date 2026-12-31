# dijkstra.py
import heapq
import torch
from nsfnet import LINK_CAPACITY_MAP

# ----------------------------------------------------------------------
# Adjacency-structure cache  (topology is fixed; only costs change)
# ----------------------------------------------------------------------
# parser.py builds a fixed 42-edge graph that never changes shape; only
# the per-edge COSTS change between calls. So we build the node->neighbour
# structure ONCE and reuse it, reading costs fresh each call.
#
# Alongside the adjacency we also cache each edge's CAPACITY (a fixed
# physical constant from nsfnet's LINK_CAPACITY_MAP). Capacity is used ONLY
# as a TIE-BREAKER (see below) - it never changes routing when path costs
# differ. This keeps the capacity preference cleanly separated from the
# learned cost (RL pricing) and from reliability (failure history): three
# distinct signals, each with its own meaning.

_adj_cache = {}          # key -> {u: [(v, edge_idx), ...]}
_cap_cache = {}          # key -> {edge_idx: capacity}

# How close two path costs must be to count as a "tie" for the capacity
# tie-breaker. 0.02 = within 2%. Small on purpose: this only resolves
# essentially-equal-cost choices (e.g. two near-identical routes on an
# idle network) toward the higher-capacity path. It does NOT steer traffic
# toward big links when costs genuinely differ - that would be load
# balancing, which is out of scope.
_TIE_TOL = 0.02


def _edge_index_signature(edge_index):
    """Cheap, stable signature of the topology tensor."""
    E = edge_index.shape[1]
    if E == 0:
        return (0,)
    return (
        E,
        int(edge_index[0][0].item()),
        int(edge_index[1][0].item()),
        int(edge_index[0][E - 1].item()),
        int(edge_index[1][E - 1].item()),
    )


def _build_caches(num_nodes, edge_index, id_map_reverse):
    """
    Build (once) the topology adjacency AND the per-edge capacity map.

    id_map_reverse maps node-index -> ONOS device-id string, needed to look
    capacity up in LINK_CAPACITY_MAP (keyed by device-id strings). If None,
    capacities default to 1.0 for every edge, making the tie-breaker a
    no-op (all equal) - Dijkstra then behaves as the plain version.
    """
    adj = {i: [] for i in range(num_nodes)}
    cap = {}
    E = edge_index.shape[1]
    for i in range(E):
        u = edge_index[0][i].item()
        v = edge_index[1][i].item()
        adj[u].append((v, i))
        c = 1.0
        if id_map_reverse is not None:
            u_dev = id_map_reverse.get(u)
            v_dev = id_map_reverse.get(v)
            if u_dev is not None and v_dev is not None:
                c = float(LINK_CAPACITY_MAP.get((u_dev, v_dev), 1.0))
        cap[i] = c
    return adj, cap


def _get_caches(num_nodes, edge_index, id_map_reverse):
    key = (num_nodes, _edge_index_signature(edge_index))
    adj = _adj_cache.get(key)
    if adj is None:
        adj, cap = _build_caches(num_nodes, edge_index, id_map_reverse)
        _adj_cache[key] = adj
        _cap_cache[key] = cap
    else:
        cap = _cap_cache[key]
    return adj, cap


def dijkstra(num_nodes, edge_index, costs, src, dst,
             id_map_reverse=None):
    """
    num_nodes      - total number of switches
    edge_index     - (2, E) tensor of edges from parser.py
    costs          - (E,)   tensor of edge costs from safe_learning.py
    src, dst       - source / destination node indices
    id_map_reverse - optional {node_idx: device_id_str} so capacity can be
                     resolved from LINK_CAPACITY_MAP for the tie-breaker.
                     If omitted, the tie-breaker is inert and this behaves
                     as a plain shortest-path search.

    returns: (path, total_cost)

    TIE-BREAKER: among paths whose cost is within _TIE_TOL (2%) of the best
    known cost to a node, the one with the higher BOTTLENECK capacity (the
    minimum link capacity along the path - its narrowest link) is
    preferred. This favours more-headroom paths only when costs are
    essentially equal; it never overrides a genuinely cheaper path.
    """
    adj, cap = _get_caches(num_nodes, edge_index, id_map_reverse)
    cost_list = costs.tolist()

    INF = float('inf')
    dist = {i: INF for i in range(num_nodes)}
    prev = {i: None for i in range(num_nodes)}
    bottleneck = {i: 0.0 for i in range(num_nodes)}
    dist[src] = 0.0
    bottleneck[src] = INF
    heap = [(0.0, -INF, src)]

    while heap:
        d, neg_bn, u = heapq.heappop(heap)
        if d > dist[u] + _TIE_TOL:
            continue
        if u == dst:
            break
        for v, edge_idx in adj[u]:
            nd = d + cost_list[edge_idx]
            nb = min(bottleneck[u], cap[edge_idx])

            improved = False
            if nd < dist[v] - _TIE_TOL:
                improved = True
            elif nd <= dist[v] + _TIE_TOL:
                if nb > bottleneck[v]:
                    improved = True

            if improved:
                dist[v] = min(dist[v], nd)
                bottleneck[v] = nb
                prev[v] = u
                heapq.heappush(heap, (nd, -nb, v))

    path = []
    node = dst
    while node is not None:
        path.append(node)
        node = prev[node]
    path.reverse()

    if not path or path[0] != src:
        print(f"[Dijkstra] No path found {src} -> {dst}")
        return [], INF
    return path, dist[dst]
