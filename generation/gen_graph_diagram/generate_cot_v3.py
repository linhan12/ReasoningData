"""
generate_cot_v3.py
------------------
Generate visually-grounded CoT with THREE description modes:

  Mode A (Global):  Full graph description — for questions requiring whole-graph info
  Mode B (Local):   Only describe the relevant node(s) — for simple local queries  
  Mode C (Explore): Step-by-step traversal — for path/connectivity questions

Usage:
    python generate_cot_v3.py \
        --graph_map graph_map_plus_diff.jsonl \
        --dataset   train_graph_0422.json \
        --output    train_graph_sft.json \
        [--verify]
"""

import json
import re
import argparse
from collections import defaultdict

import networkx as nx

def pick_variant(image_path: str, n: int = 3) -> int:
    """Deterministically pick a variant index from image path."""
    return hash(image_path) % n

# ============================================================================
# 1. GRAPH LOADING
# ============================================================================

def load_graph_map(path: str) -> dict:
    gmap = {}
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            suffix = int(d["graph_id"].split("_")[1])
            gmap[suffix] = d
    return gmap


def build_nx_graph(graph_info: dict) -> tuple:
    nodes = list(graph_info["nodes"].keys())
    edges = graph_info.get("edges", [])
    if edges:
        is_directed = edges[0]["relation"] == "directly connect"
    else:
        is_directed = False
    G = nx.DiGraph() if is_directed else nx.Graph()
    G.add_nodes_from(nodes)
    for e in edges:
        G.add_edge(e["source"], e["target"])
    return G, is_directed


def image_to_graph_num(image_path: str) -> int:
    fn = image_path.split("/")[-1]
    m = re.match(r"(\d+)_\d+_overlap\d+", fn)
    if not m:
        raise ValueError(f"Cannot parse: {fn}")
    return int(m.group(1))


# ============================================================================
# 2. DESCRIPTION HELPERS
# ============================================================================

def describe_global(G, is_directed, image_path="", no_edge=False):
    nodes = sorted(G.nodes())
    edges = list(G.edges())
    node_str = ", ".join(nodes)
    var = pick_variant(image_path)

    if is_directed:
        edge_strs = [f"{u}→{v}" for u, v in edges]
    else:
        edge_strs = [f"{u}-{v}" for u, v in edges]

    if not edges:
        templates = [
            f"In the graph, I can see {len(nodes)} nodes: {node_str}, and there are no edges.",
            f"The graph contains {len(nodes)} nodes: {node_str}, with no edges connecting them.",
            f"I observe {len(nodes)} nodes in the graph: {node_str}. There are no edges.",
        ]
        if no_edge:
            templates = [
            f"In the graph, I can see nodes: {node_str}.",
            f"The graph contains nodes: {node_str}.",
            f"I observe nodes in the graph: {node_str}.",
        ]
        return templates[var]

    if len(edges) <= 12:
        edge_str = ", ".join(edge_strs)
        templates = [
            f"In the graph, I can see {len(nodes)} nodes: {node_str}, and the edges are: {edge_str}.",
            f"The graph contains {len(nodes)} nodes: {node_str}. The edges are: {edge_str}.",
            f"I observe {len(nodes)} nodes: {node_str}, connected by the following edges: {edge_str}.",
        ]

    else:
        shown = ", ".join(edge_strs[:10])
        templates = [
            f"In the graph, I can see {len(nodes)} nodes: {node_str}, with {len(edges)} edges including: {shown}, and others.",
            f"The graph contains {len(nodes)} nodes: {node_str}, connected by {len(edges)} edges such as: {shown}, among others.",
            f"I observe {len(nodes)} nodes: {node_str}. There are {len(edges)} edges, including: {shown}, and more.",
        ]
    if no_edge:
        templates = [
        f"In the graph, I can see nodes: {node_str}.",
        f"The graph contains nodes: {node_str}.",
        f"I observe nodes: {node_str}.",
    ]
    return templates[var]


def describe_node_local(G, node: str, is_directed: bool) -> str:
    """Mode B: Only describe one node's connections."""
    if is_directed:
        preds = sorted(G.predecessors(node))
        succs = sorted(G.successors(node))
        parts = []
        if succs:
            parts.append(f"it has outgoing edges to {', '.join(succs)}")
        if preds:
            parts.append(f"incoming edges from {', '.join(preds)}")
        if not parts:
            return f"Looking at node {node} in the graph, I can see it has no connections."
        return f"Looking at node {node} in the graph, I can see " + ", and ".join(parts) + "."
    else:
        nbrs = sorted(G.neighbors(node))
        if not nbrs:
            return f"Looking at node {node} in the graph, I can see it has no connections."
        return f"Looking at node {node} in the graph, I can see it connects to {', '.join(nbrs)}."


def describe_pair_local(G, u: str, v: str, is_directed: bool) -> str:
    """Mode B: Describe the relationship between two specific nodes."""
    if is_directed:
        u_to_v = G.has_edge(u, v)
        v_to_u = G.has_edge(v, u)
        parts = []
        if u_to_v:
            parts.append(f"an arrow from {u} to {v}")
        if v_to_u:
            parts.append(f"an arrow from {v} to {u}")
        if parts:
            return f"Looking at nodes {u} and {v} in the graph, I can see " + " and ".join(parts) + "."
        return f"Looking at nodes {u} and {v} in the graph, I cannot see any direct connection between them."
    else:
        if G.has_edge(u, v):
            return f"Looking at nodes {u} and {v} in the graph, I can see an edge connecting them."
        return f"Looking at nodes {u} and {v} in the graph, I cannot see any edge between them."


def visible_neighbors(G, node, is_directed):
    if is_directed:
        return sorted(set(list(G.predecessors(node)) + list(G.successors(node))))
    else:
        return sorted(list(G.neighbors(node)))


# ============================================================================
# 3. NODE EXTRACTORS
# ============================================================================

def extract_two_nodes(question: str):
    m = re.search(r"from\s+([A-Z])\s+to\s+([A-Z])\b", question)
    if m:
        return m.group(1), m.group(2)
    raise ValueError(f"Cannot extract src/dst from: {question}")


def extract_edge_nodes(question: str):
    m = re.search(r"between\s+([A-Z])\s+and\s+([A-Z])\b", question)
    if m:
        return m.group(1), m.group(2)
    raise ValueError(f"Cannot extract edge nodes from: {question}")


def extract_single_node(question: str, patterns=None) -> str:
    if patterns is None:
        patterns = [
            r"degree of node\s+([A-Z])\b",
            r"connected to node\s+([A-Z])\b",
            r"neighbors of node\s+([A-Z])\b",
            r"include node\s+([A-Z])\b",
            r"If node\s+([A-Z])\b",
            r"node\s+([A-Z])\s+point",
            r"Does node\s+([A-Z])\b",
            r"to node\s+([A-Z])\b",
            r"from node\s+([A-Z])\b",
        ]
    for pat in patterns:
        m = re.search(pat, question)
        if m:
            return m.group(1)
    raise ValueError(f"Cannot extract node from: {question}")


# ============================================================================
# 4. COT TEMPLATES — MODE A (Global)
# ============================================================================

def cot_num_nodes(G, is_dir, q, a, image_path=""):
    desc = describe_global(G, is_dir, image_path, no_edge=True)
    nodes = sorted(G.nodes())
    n = len(nodes)
    var = pick_variant(image_path)
    templates = [
        f"{desc}\nCounting the nodes I can see: {n}.\nThe answer is {n}.",
        f"{desc}\nI count a total of {n} nodes in the graph.\nThe answer is {n}.",
        f"{desc}\nThere are {n} nodes visible in the graph.\nThe answer is {n}.",
    ]
    return templates[var]


def cot_num_edges(G, is_dir, q, a, image_path=""):
    desc = describe_global(G, is_dir, image_path)
    n = G.number_of_edges()
    var = pick_variant(image_path)
    templates = [
        f"{desc}\nCounting all the edges I can see in the graph: {n}.\nThe answer is {n}.",
        f"{desc}\nI count a total of {n} edges in the graph.\nThe answer is {n}.",
        f"{desc}\nThere are {n} edges visible in the graph.\nThe answer is {n}.",
    ]
    return templates[var]


def cot_total_degree(G, is_dir, q, a, image_path=""):
    desc = describe_global(G, is_dir, image_path)
    nodes = sorted(G.nodes())
    parts = [f"{nd}({G.degree(nd)})" for nd in nodes]
    total = sum(G.degree(nd) for nd in nodes)
    parts_str = ", ".join(parts)
    var = pick_variant(image_path)
    templates = [
        (
            f"{desc}\n"
            f"Looking at each node, their degrees are: {parts_str}. "
            f"Summing all degrees gives {total}.\n"
            f"The answer is {total}."
        ),
        (
            f"{desc}\n"
            f"The degree of each node is: {parts_str}. "
            f"Adding them up: {total}.\n"
            f"The answer is {total}."
        ),
        (
            f"{desc}\n"
            f"Examining each node: {parts_str}. "
            f"The total degree across all nodes is {total}.\n"
            f"The answer is {total}."
        ),
    ]
    return templates[var]


def cot_highest_degree(G, is_dir, q, a, image_path=""):
    desc = describe_global(G, is_dir, image_path)
    degrees = {nd: G.degree(nd) for nd in G.nodes()}
    max_d = max(degrees.values())
    parts = [f"{nd}({d})" for nd, d in sorted(degrees.items())]
    parts_str = ", ".join(parts)
    var = pick_variant(image_path)
    templates = [
        f"{desc}\nLooking at each node, their degrees are: {parts_str}. The highest degree I can see is {max_d}.\nThe answer is {max_d}.",
        f"{desc}\nThe degree of each node is: {parts_str}. The maximum among these is {max_d}.\nThe answer is {max_d}.",
        f"{desc}\nExamining each node: {parts_str}. The largest degree is {max_d}.\nThe answer is {max_d}.",
    ]
    return templates[var]



def cot_highest_degree_nodes(G, is_dir, q, a, image_path=""):
    desc = describe_global(G, is_dir, image_path)
    degrees = {nd: G.degree(nd) for nd in G.nodes()}
    max_d = max(degrees.values())
    winners = sorted([nd for nd, d in degrees.items() if d == max_d])
    parts = [f"{nd}({d})" for nd, d in sorted(degrees.items())]
    parts_str = ", ".join(parts)
    ans = ", ".join(winners)
    var = pick_variant(image_path)
    templates = [
        (
            f"{desc}\n"
            f"Looking at each node, their degrees are: {parts_str}. "
            f"The highest degree is {max_d}, achieved by: {ans}.\n"
            f"The answer is {ans}."
        ),
        (
            f"{desc}\n"
            f"The degree of each node is: {parts_str}. "
            f"The maximum degree is {max_d}, belonging to: {ans}.\n"
            f"The answer is {ans}."
        ),
        (
            f"{desc}\n"
            f"Examining each node: {parts_str}. "
            f"Node(s) with the highest degree ({max_d}): {ans}.\n"
            f"The answer is {ans}."
        ),
    ]
    return templates[var]


def cot_is_cycle(G, is_dir, q, a, image_path=""):
    import networkx as nx
    desc = describe_global(G, is_dir, image_path)
    var = pick_variant(image_path)
    try:
        cycle_edges = nx.find_cycle(G)
        cycle_nodes = [e[0] for e in cycle_edges] + [cycle_edges[-1][1]]
        if is_dir:
            cycle_str = " -> ".join(cycle_nodes)
        else:
            cycle_str = " - ".join(cycle_nodes)
        templates = [
            f"{desc}\nTracing the edges, I find a cycle: {cycle_str}. This is a closed path where no vertices repeat, so a cycle exists.\nThe answer is Yes.",
            f"{desc}\nFollowing the edges, I discover a cycle: {cycle_str}. Since it returns to its starting node without repeating any vertex, a cycle exists.\nThe answer is Yes.",
            f"{desc}\nI can trace a cycle in the graph: {cycle_str}. This confirms the graph contains a cycle.\nThe answer is Yes.",
        ]
    except nx.NetworkXNoCycle:
        templates = [
            f"{desc}\nTracing every possible path in the graph, I cannot find any path that leads back to its starting node. There is no cycle.\nThe answer is No.",
            f"{desc}\nFollowing all possible routes, none of them return to a previously visited node. The graph has no cycle.\nThe answer is No.",
            f"{desc}\nAfter exploring all paths, no closed loop is found. There is no cycle.\nThe answer is No.",
        ]
    return templates[var]


def cot_smallest_cycle(G, is_dir, q, a, image_path=""):
    import networkx as nx
    desc = describe_global(G, is_dir, image_path)
    min_len = float("inf")
    min_cycle = None
 
    for node in G.nodes():
        for nbr in G.neighbors(node):
            H = G.copy()
            H.remove_edge(node, nbr)
            try:
                if nx.has_path(H, nbr, node):
                    path = nx.shortest_path(H, nbr, node)
                    cycle_len = len(path)
                    if cycle_len < min_len:
                        min_len = cycle_len
                        min_cycle = [node] + path
            except Exception:
                pass
 
    var = pick_variant(image_path)
 
    if min_len == float("inf"):
        templates = [
            f"{desc}\nTracing all possible paths, I cannot find any cycle.\nThe answer is 0.",
            f"{desc}\nAfter exploring all routes, no cycle is found in the graph.\nThe answer is 0.",
            f"{desc}\nExamining every possible loop, none exist in this graph.\nThe answer is 0.",
        ]
        return templates[var]
    if is_dir:
        cycle_str = " -> ".join(min_cycle)
    else:
        cycle_str = " - ".join(min_cycle)
    templates = [
        f"{desc}\nExamining all possible cycles, the smallest cycle I can find is: {cycle_str}, which has length {min_len}.\nThe answer is {min_len}.",
        f"{desc}\nSearching for the shortest cycle, I find: {cycle_str}. Its length is {min_len}.\nThe answer is {min_len}.",
        f"{desc}\nThe smallest cycle in the graph is: {cycle_str}, with a length of {min_len}.\nThe answer is {min_len}.",
    ]
    return templates[var]


def cot_cycles_include_node(G, is_dir, q, a, image_path=""):
    import re, networkx as nx
    desc = describe_global(G, is_dir, image_path)
    nd = re.search(r"include node\s+([A-Z])\b", q).group(1)
    count = int(a)
    var = pick_variant(image_path)
 
    if count == 0:
        templates = [
            f"{desc}\nTracing all possible paths through node {nd}, none of them form a cycle back to {nd}.\nThe answer is 0.",
            f"{desc}\nAfter exploring all routes through node {nd}, no cycle is found.\nThe answer is 0.",
            f"{desc}\nNode {nd} does not participate in any cycle in this graph.\nThe answer is 0.",
        ]
        return templates[var]
 
    # Find example cycles
    if is_dir:
        found = [c for c in nx.simple_cycles(G) if nd in c]
    else:
        found = [c for c in nx.cycle_basis(G) if nd in c]
 
    if found:
        if is_dir:
            examples = [" -> ".join(c + [c[0]]) for c in found[:3]]
        else:
            examples = [" - ".join(c + [c[0]]) for c in found[:3]]
        example_str = "; ".join(examples)
 
        if count <= 3 and len(found) >= count:
            templates = [
                f"{desc}\nTracing all possible cycles through node {nd}, I find: {example_str}. There are {count} unique cycle(s) in total.\nThe answer is {count}.",
                f"{desc}\nExploring cycles that include node {nd}: {example_str}. In total, {count} unique cycle(s) exist.\nThe answer is {count}.",
                f"{desc}\nThe cycles passing through node {nd} are: {example_str}. That makes {count} unique cycle(s).\nThe answer is {count}.",
            ]
        else:
            templates = [
                f"{desc}\nTracing cycles through node {nd}, I find examples such as: {example_str}. Counting all unique cycles, there are {count} in total.\nThe answer is {count}.",
                f"{desc}\nSome cycles including node {nd}: {example_str}. The total number of unique cycles is {count}.\nThe answer is {count}.",
                f"{desc}\nExploring cycles through node {nd}, examples include: {example_str}. In total there are {count} unique cycle(s).\nThe answer is {count}.",
            ]
    else:
        templates = [
            f"{desc}\nTracing all possible cycles that pass through node {nd}, I can find {count} unique cycle(s).\nThe answer is {count}.",
            f"{desc}\nCounting all unique cycles through node {nd}, there are {count} in total.\nThe answer is {count}.",
            f"{desc}\nNode {nd} participates in {count} unique cycle(s) in this graph.\nThe answer is {count}.",
        ]
    return templates[var]

def cot_remove_node_cc(G, is_dir, q, a, image_path=""):
    import re, networkx as nx
    desc = describe_global(G, is_dir, image_path)  # caller must provide this
    nd = re.search(r"If node\s+([A-Z])\b", q).group(1)
    m = re.search(
        r"how many\s+(connected|weakly connected|strongly connected)\s+components", q
    )
    comp_type = m.group(1)
 
    H = G.copy()
    H.remove_node(nd)
    remaining = sorted(H.nodes())
 
    if comp_type == "connected":
        UH = H.to_undirected() if is_dir else H
        n_comp = nx.number_connected_components(UH)
    elif comp_type == "weakly connected":
        n_comp = nx.number_weakly_connected_components(H)
    else:
        n_comp = nx.number_strongly_connected_components(H)
 
    rem_str = ", ".join(remaining)
    var = pick_variant(image_path)
    templates = [
        (
            f"{desc}\n"
            f"If I remove node {nd} and all its edges, the remaining nodes are: {rem_str}. "
            f"Looking at how they connect, I can identify {n_comp} {comp_type} component(s).\n"
            f"The answer is {n_comp}."
        ),
        (
            f"{desc}\n"
            f"After removing node {nd}, the graph has these remaining nodes: {rem_str}. "
            f"Examining the remaining connections, there are {n_comp} {comp_type} component(s).\n"
            f"The answer is {n_comp}."
        ),
        (
            f"{desc}\n"
            f"Without node {nd}, the remaining nodes are: {rem_str}. "
            f"Tracing the edges among them, I find {n_comp} {comp_type} component(s).\n"
            f"The answer is {n_comp}."
        ),
    ]
    return templates[var]


# ============================================================================
# 5. COT TEMPLATES — MODE B (Local)
# ============================================================================

def cot_node_degree(G, is_dir, q, a, image_path=""):
    import re
    nd = re.search(r"degree of node\s+([A-Z])\b", q).group(1)
    if is_dir:
        nbrs = sorted(set(list(G.predecessors(nd)) + list(G.successors(nd))))
    else:
        nbrs = sorted(list(G.neighbors(nd)))
    d = G.degree(nd)
    var = pick_variant(image_path)
 
    if not nbrs:
        return (
            f"Looking at node {nd} in the graph, I can see it has no connections.\n"
            f"So the degree of node {nd} is 0.\n"
            f"The answer is 0."
        )
 
    nbr_str = ", ".join(nbrs)
    templates = [
        (
            f"Looking at node {nd} in the graph, I can see it connects to: {nbr_str}.\n"
            f"So the degree of node {nd} is {d}.\n"
            f"The answer is {d}."
        ),
        (
            f"Examining node {nd}, I find edges linking it to: {nbr_str}.\n"
            f"That gives node {nd} a degree of {d}.\n"
            f"The answer is {d}."
        ),
        (
            f"Focusing on node {nd}, I can count {d} connection(s) to other nodes: {nbr_str}.\n"
            f"Therefore, the degree of node {nd} is {d}.\n"
            f"The answer is {d}."
        ),
    ]
    return templates[var]


def cot_edges_connected(G, is_dir, q, a, image_path=""):
    import re
    nd = re.search(r"connected to node\s+([A-Z])\b", q).group(1)
    d = G.degree(nd)
    if is_dir:
        nbrs = sorted(set(list(G.predecessors(nd)) + list(G.successors(nd))))
    else:
        nbrs = sorted(list(G.neighbors(nd)))
    var = pick_variant(image_path)
 
    if d == 0:
        return (
            f"Looking at node {nd} in the graph, I can see it has no connections.\n"
            f"The answer is 0."
        )
 
    nbr_str = ", ".join(nbrs)
    templates = [
        (
            f"Looking at node {nd} in the graph, I can see edges connecting it to: {nbr_str}.\n"
            f"Counting them, there are {d} edge(s).\n"
            f"The answer is {d}."
        ),
        (
            f"Examining node {nd}, I find {d} edge(s) linked to it, connecting to: {nbr_str}.\n"
            f"The answer is {d}."
        ),
        (
            f"Focusing on node {nd}, I can see it touches {d} edge(s), reaching: {nbr_str}.\n"
            f"The answer is {d}."
        ),
    ]
    return templates[var]


def cot_in_degree(G, is_dir, q, a, image_path=""):
    import re
    nd = re.search(r"in-degree of node\s+([A-Z])\b", q).group(1)
    preds = sorted(list(G.predecessors(nd)))
    indeg = G.in_degree(nd)
    var = pick_variant(image_path)
 
    if not preds:
        templates = [
            f"Looking at node {nd} in the graph, I can see no arrows pointing into it.\nSo the in-degree of node {nd} is 0.\nThe answer is 0.",
            f"Examining node {nd}, there are no incoming edges.\nThe in-degree is 0.\nThe answer is 0.",
            f"Focusing on node {nd}, I cannot find any arrow directed toward it.\nThe answer is 0.",
        ]
        return templates[var]
 
    pred_str = ", ".join(preds)
    templates = [
        f"Looking at node {nd} in the graph, I can see arrows pointing into it from: {pred_str}.\nSo the in-degree of node {nd} is {indeg}.\nThe answer is {indeg}.",
        f"Examining node {nd}, I find incoming edges from: {pred_str}.\nThat gives an in-degree of {indeg}.\nThe answer is {indeg}.",
        f"Focusing on node {nd}, I can count {indeg} incoming arrow(s), from: {pred_str}.\nThe answer is {indeg}.",
    ]
    return templates[var]


def cot_out_degree(G, is_dir, q, a, image_path=""):
    import re
    nd = re.search(r"out-degree of node\s+([A-Z])\b", q).group(1)
    succs = sorted(list(G.successors(nd)))
    outdeg = G.out_degree(nd)
    var = pick_variant(image_path)
 
    if not succs:
        templates = [
            f"Looking at node {nd} in the graph, I can see no arrows going out from it.\nSo the out-degree of node {nd} is 0.\nThe answer is 0.",
            f"Examining node {nd}, there are no outgoing edges.\nThe out-degree is 0.\nThe answer is 0.",
            f"Focusing on node {nd}, I cannot find any arrow leaving it.\nThe answer is 0.",
        ]
        return templates[var]
 
    succ_str = ", ".join(succs)
    templates = [
        f"Looking at node {nd} in the graph, I can see arrows going out to: {succ_str}.\nSo the out-degree of node {nd} is {outdeg}.\nThe answer is {outdeg}.",
        f"Examining node {nd}, I find outgoing edges to: {succ_str}.\nThat gives an out-degree of {outdeg}.\nThe answer is {outdeg}.",
        f"Focusing on node {nd}, I can count {outdeg} outgoing arrow(s), pointing to: {succ_str}.\nThe answer is {outdeg}.",
    ]
    return templates[var]


def cot_is_edge(G, is_dir, q, a, image_path=""):
    import re
    m = re.search(r"edge between node\s+([A-Z])\s+and\s+node\s+([A-Z])", q)
    u, v = m.group(1), m.group(2)
    exists = G.has_edge(u, v) or G.has_edge(v, u)
    yn = "Yes" if exists else "No"
    var = pick_variant(image_path)
 
    if exists:
        templates = [
            f"Looking at nodes {u} and {v} in the graph, I can see an edge connecting them.\nThe answer is {yn}.",
            f"Checking the graph, I find that node {u} and node {v} are directly linked by an edge.\nThe answer is {yn}.",
            f"Scanning the edges around node {u}, I can see one of them connects to {v}.\nThe answer is {yn}.",
        ]
    else:
        templates = [
            f"Looking at nodes {u} and {v} in the graph, I cannot see any edge between them.\nThe answer is {yn}.",
            f"Checking the graph, I find no direct connection between node {u} and node {v}.\nThe answer is {yn}.",
            f"Scanning the edges around node {u}, none of them connect to {v}.\nThe answer is {yn}.",
        ]
    return templates[var]


# --- cot_directed_edge (49 samples, Mode B) ---
def cot_directed_edge(G, is_dir, q, a, image_path=""):
    import re
    m = re.search(r"directed edge from node\s+([A-Z])\s+to node\s+([A-Z])", q)
    u, v = m.group(1), m.group(2)
    exists = G.has_edge(u, v)
    yn = "Yes" if exists else "No"
    var = pick_variant(image_path)
 
    if exists:
        templates = [
            f"Looking at node {u} in the graph, I can see an arrow pointing to {v}.\nThe answer is {yn}.",
            f"Checking node {u}, I find a directed edge going to {v}.\nThe answer is {yn}.",
            f"Scanning the outgoing edges of node {u}, I can see one directed to {v}.\nThe answer is {yn}.",
        ]
    else:
        templates = [
            f"Looking at node {u} in the graph, I cannot see any arrow pointing to {v}.\nThe answer is {yn}.",
            f"Checking node {u}, I find no directed edge going to {v}.\nThe answer is {yn}.",
            f"Scanning the outgoing edges of node {u}, none of them point to {v}.\nThe answer is {yn}.",
        ]
    return templates[var]


def cot_incoming_edge(G, is_dir, q, a, image_path=""):
    import re
    m = re.search(r"incoming edge to node\s+([A-Z])\s+from node\s+([A-Z])", q)
    target, source = m.group(1), m.group(2)
    exists = G.has_edge(source, target)
    yn = "Yes" if exists else "No"
    var = pick_variant(image_path)
 
    if exists:
        templates = [
            f"Looking at node {target} in the graph, I can see an incoming arrow from {source}.\nThe answer is {yn}.",
            f"Checking node {target}, I find an edge arriving from {source}.\nThe answer is {yn}.",
            f"Scanning the incoming edges of node {target}, I can see one from {source}.\nThe answer is {yn}.",
        ]
    else:
        templates = [
            f"Looking at node {target} in the graph, I cannot see any incoming arrow from {source}.\nThe answer is {yn}.",
            f"Checking node {target}, I find no edge arriving from {source}.\nThe answer is {yn}.",
            f"Scanning the incoming edges of node {target}, none of them come from {source}.\nThe answer is {yn}.",
        ]
    return templates[var]


def cot_points_to(G, is_dir, q, a, image_path=""):
    import re
    m = re.search(r"Does node\s+([A-Z])\s+point to node\s+([A-Z])", q)
    u, v = m.group(1), m.group(2)
    exists = G.has_edge(u, v)
    yn = "Yes" if exists else "No"
    var = pick_variant(image_path)
 
    if exists:
        templates = [
            f"Looking at node {u} in the graph, I can see it has an arrow pointing to {v}.\nThe answer is {yn}.",
            f"Checking node {u}, I find it directly points to {v}.\nThe answer is {yn}.",
            f"Examining the outgoing connections of node {u}, {v} is among its targets.\nThe answer is {yn}.",
        ]
    else:
        templates = [
            f"Looking at node {u} in the graph, I cannot see any arrow from {u} to {v}.\nThe answer is {yn}.",
            f"Checking node {u}, it does not point to {v}.\nThe answer is {yn}.",
            f"Examining the outgoing connections of node {u}, {v} is not among its targets.\nThe answer is {yn}.",
        ]
    return templates[var]


def cot_are_neighbors(G, is_dir, q, a, image_path=""):
    import re
    m = re.search(r"Are node\s+([A-Z])\s+and\s+node\s*([A-Z])\s+neighbors", q)
    u, v = m.group(1), m.group(2)
    if is_dir:
        is_nbr = G.has_edge(u, v) or G.has_edge(v, u)
    else:
        is_nbr = G.has_edge(u, v)
    yn = "Yes" if is_nbr else "No"
    var = pick_variant(image_path)
 
    if is_nbr:
        templates = [
            f"Looking at nodes {u} and {v} in the graph, I can see they are directly connected.\nSo they are neighbors.\nThe answer is {yn}.",
            f"Checking the graph, I find a direct edge between {u} and {v}, so they are neighbors.\nThe answer is {yn}.",
            f"Scanning the connections of node {u}, I can see {v} among its neighbors.\nThe answer is {yn}.",
        ]
    else:
        templates = [
            f"Looking at nodes {u} and {v} in the graph, I cannot see a direct connection between them.\nSo they are not neighbors.\nThe answer is {yn}.",
            f"Checking the graph, I find no direct edge between {u} and {v}, so they are not neighbors.\nThe answer is {yn}.",
            f"Scanning the connections of node {u}, {v} is not among its neighbors.\nThe answer is {yn}.",
        ]
    return templates[var]


def cot_list_neighbors(G, is_dir, q, a, image_path=""):
    import re
    nd = re.search(r"neighbors of node\s+([A-Z])\b", q).group(1)
    if is_dir:
        nbrs = sorted(set(list(G.predecessors(nd)) + list(G.successors(nd))))
    else:
        nbrs = sorted(list(G.neighbors(nd)))
    var = pick_variant(image_path)
 
    if not nbrs:
        templates = [
            f"Looking at node {nd} in the graph, I cannot see any edges connecting it to other nodes.\nIt has no neighbors.\nThe answer is None.",
            f"Examining node {nd}, I find no connections to any other node.\nThe answer is None.",
            f"Focusing on node {nd}, there are no edges linked to it.\nThe answer is None.",
        ]
        return templates[var]
 
    ans = ", ".join(nbrs)
    templates = [
        (
            f"Looking at node {nd} in the graph, I can see it connects to: {ans}.\n"
            f"So the neighbors of node {nd} are: {ans}.\n"
            f"The answer is {ans}."
        ),
        (
            f"Examining the edges around node {nd}, I find connections to: {ans}.\n"
            f"These are all the neighbors of node {nd}.\n"
            f"The answer is {ans}."
        ),
        (
            f"Focusing on node {nd}, I can see edges linking it to: {ans}.\n"
            f"The answer is {ans}."
        ),
    ]
    return templates[var]


# ============================================================================
# 6. COT TEMPLATES — MODE C (Explore)
# ============================================================================

# --- Is there a path from X to Y (131 samples) ---
def cot_is_path(G, is_dir, q, a, image_path=""):
    import re, networkx as nx
    src, dst = re.search(r"from\s+([A-Z])\s+to\s+([A-Z])\b", q).groups()
    has = nx.has_path(G, src, dst)
    yn = "Yes" if has else "No"
    var = pick_variant(image_path)
 
    if has:
        path = nx.shortest_path(G, src, dst)
        steps = []
        for j in range(len(path) - 1):
            nbrs = sorted(G.neighbors(path[j]))
            steps.append(f"From {path[j]}, I can see edges to {', '.join(nbrs)}. I follow the edge to {path[j+1]}.")
        step_str = " ".join(steps)
        templates = [
            f"Starting from node {src}, I trace the edges to find a path to {dst}.\n{step_str}\nI reached node {dst}, so a path exists.\nThe answer is {yn}.",
            f"Beginning at node {src}, I follow the edges toward {dst}.\n{step_str}\nNode {dst} is reached, confirming a path exists.\nThe answer is {yn}.",
            f"From node {src}, I explore the graph looking for {dst}.\n{step_str}\nI successfully arrive at {dst}.\nThe answer is {yn}.",
        ]
    else:
        templates = [
            f"Starting from node {src}, I trace all reachable edges but cannot find a way to reach node {dst}.\nThe answer is {yn}.",
            f"Beginning at {src}, I explore every reachable node but {dst} is never reached.\nThe answer is {yn}.",
            f"From node {src}, I follow all possible edges. Node {dst} is unreachable.\nThe answer is {yn}.",
        ]
    return templates[var]


def cot_shortest_path(G, is_dir, q, a, image_path=""):
    src, dst = extract_two_nodes(q)
    path = nx.shortest_path(G, src, dst)
    ans = ", ".join(path)
    var = pick_variant(image_path)

    if is_dir:
        route = " -> ".join(path)
    else:
        route = " - ".join(path)

    if len(path) == 2:
        templates = [
            (
                f"Starting from node {src}, I can see a direct edge to {dst}, which is the shortest path.\n"
                f"The answer is {ans}."
            ),
            (
                f"Node {src} has a direct connection to {dst}, so the shortest path is just one edge.\n"
                f"The answer is {ans}."
            ),
            (
                f"Looking at node {src}, I can see it directly connects to {dst}. No shorter path exists.\n"
                f"The answer is {ans}."
            ),
        ]
        return templates[var]

    # BFS exploration steps
    steps = []
    for i in range(len(path) - 1):
        cur = path[i]
        nbrs = sorted(G.neighbors(cur))
        nbr_str = ", ".join(nbrs)
        if i == 0:
            steps.append(f"Starting from node {cur}, I can see it connects to: {nbr_str}.")
        else:
            steps.append(f"From {cur}, I can see it connects to: {nbr_str}.")
    step_str = " ".join(steps)

    templates = [
        (
            f"{step_str}\n"
            f"Following this route: {route}, I reach {dst} in {len(path)-1} steps. "
            f"This is the shortest path.\n"
            f"The answer is {ans}."
        ),
        (
            f"{step_str}\n"
            f"The shortest route is: {route}, covering {len(path)-1} edge(s) to reach {dst}.\n"
            f"The answer is {ans}."
        ),
        (
            f"{step_str}\n"
            f"Tracing the path {route}, I arrive at {dst} after {len(path)-1} step(s). "
            f"No shorter path exists.\n"
            f"The answer is {ans}."
        ),
    ]
    return templates[var]
    # return (
    #     f"Starting from node {src}, I look for the shortest route to {dst}.\n"
    #     f"Tracing the edges: {route}.\n"
    #     f"The answer is {ans}."
    # )


def cot_shortest_path_length(G, is_dir, q, a, image_path=""):
    src, dst = extract_two_nodes(q)
    path = nx.shortest_path(G, src, dst)
    length = len(path) - 1
    var = pick_variant(image_path)

    if is_dir:
        route = " -> ".join(path)
    else:
        route = " - ".join(path)

    if len(path) == 2:
        templates = [
            (
                f"Starting from node {src}, I can see a direct edge to {dst} which is the shortest path.\n"
                f"The answer is {length}."
            ),
            (
                f"Node {src} directly connects to {dst}, so the shortest path length is just 1.\n"
                f"The answer is {length}."
            ),
            (
                f"Looking at node {src}, I can see it has a direct edge to {dst}. The path length is 1.\n"
                f"The answer is {length}."
            ),
        ]
        return templates[var]

    # BFS exploration steps
    steps = []
    for i in range(len(path) - 1):
        cur = path[i]
        nbrs = sorted(G.neighbors(cur))
        nbr_str = ", ".join(nbrs)
        if i == 0:
            steps.append(f"Starting from node {cur}, I can see it connects to: {nbr_str}.")
        else:
            steps.append(f"From {cur}, I can see it connects to: {nbr_str}.")
    step_str = " ".join(steps)

    templates = [
        (
            f"{step_str}\n"
            f"Following this route: {route}, I reach {dst} in {length} steps. "
            f"This is the shortest path.\n"
            f"The answer is {length}."
        ),
        (
            f"{step_str}\n"
            f"The shortest route is: {route}, covering {length} edge(s) to reach {dst}.\n"
            f"The answer is {length}."
        ),
        (
            f"{step_str}\n"
            f"Tracing the path {route}, I arrive at {dst} after {length} step(s). "
            f"No shorter path exists.\n"
            f"The answer is {length}."
        ),
    ]
    return templates[var]
 


def cot_same_component(G, is_dir, q, a, image_path=""):
    import re, networkx as nx
    m = re.search(
        r"Are node\s+([A-Z])\s+and node\s+([A-Z])\s+in the same\s+"
        r"(connected|weakly connected|strongly connected)\s+component", q
    )
    u, v, comp_type = m.group(1), m.group(2), m.group(3)
 
    if comp_type == "connected":
        UG = G.to_undirected() if is_dir else G
        same = nx.has_path(UG, u, v)
    elif comp_type == "weakly connected":
        UG = G.to_undirected()
        same = nx.has_path(UG, u, v)
    else:
        same = nx.has_path(G, u, v) and nx.has_path(G, v, u)
 
    yn = "Yes" if same else "No"
    var = pick_variant(image_path)
 
    if same:
        if comp_type == "strongly connected":
            templates = [
                f"Starting from node {u}, I trace the edges and can reach {v}. Starting from {v}, I can also reach {u}. So they are in the same strongly connected component.\nThe answer is {yn}.",
                f"I verify both directions: {u} can reach {v}, and {v} can reach {u}. They share a strongly connected component.\nThe answer is {yn}.",
                f"Tracing edges from {u}, I reach {v}. Reversing direction from {v}, I reach {u}. They are in the same strongly connected component.\nThe answer is {yn}.",
            ]
        else:
            UG = G.to_undirected() if is_dir else G
            path = nx.shortest_path(UG, u, v)
            if is_dir:
                route = " -> ".join(path)
            else:
                route = " - ".join(path)
            templates = [
                f"Starting from node {u}, I trace the edges: {route}. I can reach {v}, so they are in the same {comp_type} component.\nThe answer is {yn}.",
                f"Following the edges from {u}: {route}. Since I reach {v}, they belong to the same {comp_type} component.\nThe answer is {yn}.",
                f"Tracing a path from {u} to {v}: {route}. This confirms they are in the same {comp_type} component.\nThe answer is {yn}.",
            ]
    else:
        templates = [
            f"Starting from node {u}, I trace all reachable edges but cannot find a way to reach {v}{' in both directions' if comp_type == 'strongly connected' else ''}. They are not in the same {comp_type} component.\nThe answer is {yn}.",
            f"Exploring from {u}, I cannot reach {v}{' (or vice versa)' if comp_type == 'strongly connected' else ''}. They are in different {comp_type} components.\nThe answer is {yn}.",
            f"After tracing all edges from {u}, node {v} remains unreachable{' in both directions' if comp_type == 'strongly connected' else ''}. Not in the same {comp_type} component.\nThe answer is {yn}.",
        ]
    return templates[var]


def cot_remove_edge_reach(G, is_dir, q, a, image_path=""):
    import re, networkx as nx
 
    u, v = re.search(r"between\s+([A-Z])\s+and\s+([A-Z])\b", q).groups()
    src, dst = re.search(r"can\s+([A-Z])\s+still\s+reach\s+([A-Z])", q).groups()
 
    H = G.copy()
    if H.has_edge(u, v): H.remove_edge(u, v)
    if not is_dir and H.has_edge(v, u): H.remove_edge(v, u)
 
    reachable = nx.has_path(H, src, dst) if H.has_node(src) and H.has_node(dst) else False
    yn = "Yes" if reachable else "No"
    var = pick_variant(image_path)
 
    if reachable:
        alt = nx.shortest_path(H, src, dst)
        if is_dir:
            route = " -> ".join(alt)
        else:
            route = " - ".join(alt)
        templates = [
            f"After removing the edge between {u} and {v}, I look for another route from {src} to {dst}.\nTracing the remaining edges: {route}. {src} can still reach {dst}.\nThe answer is {yn}.",
            f"Without the edge {u}-{v}, I search for an alternative path from {src} to {dst}.\nI find: {route}. So {src} can still reach {dst}.\nThe answer is {yn}.",
            f"If the edge between {u} and {v} is removed, I check whether {src} can reach {dst} via other edges.\nFollowing {route}, {src} still reaches {dst}.\nThe answer is {yn}.",
        ]
    else:
        templates = [
            f"After removing the edge between {u} and {v}, I look for another route from {src} to {dst}.\nTracing all remaining edges, I cannot find a path. {src} cannot reach {dst}.\nThe answer is {yn}.",
            f"Without the edge {u}-{v}, I search for an alternative path from {src} to {dst}.\nNo such path exists. {src} cannot reach {dst}.\nThe answer is {yn}.",
            f"If the edge between {u} and {v} is removed, I check whether {src} can reach {dst} via other edges.\nNo alternative route exists.\nThe answer is {yn}.",
        ]
    return templates[var]


# ============================================================================
# 7. ROUTER
# ============================================================================

ROUTES = [
    # Mode A — Global
    (r"^How many nodes are in the graph\?$", cot_num_nodes),
    (r"^How many edges are in the graph\?$", cot_num_edges),
    (r"^What is the total degree in the graph\?$", cot_total_degree),
    (r"^What is the highest degree in the graph\?$", cot_highest_degree),
    (r"^Which node has the highest degree in the graph", cot_highest_degree_nodes),
    (r"Is there a cycle in the graph\?$", cot_is_cycle),
    (r"What is the length of the smallest cycle\?$", cot_smallest_cycle),
    (r"How many unique cycles include node", cot_cycles_include_node),
    (r"If node .+ is removed, how many .+ components remain\?$", cot_remove_node_cc),

    # Mode B — Local
    (r"What is the degree of node\s+[A-Z]\?$", cot_node_degree),
    (r"How many edges are connected to node\s+[A-Z]\?$", cot_edges_connected),
    (r"What is the in-degree of node\s+[A-Z]\?$", cot_in_degree),
    (r"What is the out-degree of node\s+[A-Z]\?$", cot_out_degree),
    (r"Is there an edge between node", cot_is_edge),
    (r"Is there a directed edge from node", cot_directed_edge),
    (r"Is there a incoming edge to node", cot_incoming_edge),
    (r"Does node\s+[A-Z]\s+point to node", cot_points_to),
    (r"Are node\s+[A-Z]\s+and\s+node\s*[A-Z]\s+neighbors", cot_are_neighbors),
    (r"neighbors of node\s+[A-Z]", cot_list_neighbors),

    # Mode C — Explore
    (r"^Is there a path from", cot_is_path),
    (r"What is the shortest path from .+ to .+\?", cot_shortest_path),
    (r"What is the length of the shortest path from", cot_shortest_path_length),
    (r"Are node .+ in the same .+ component", cot_same_component),
    (r"If the edge between .+ is removed, can .+ still reach", cot_remove_edge_reach),
]


def route_question(question: str):
    for pat, fn in ROUTES:
        if re.search(pat, question):
            return fn
    return None


# ============================================================================
# 8. MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph_map", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", default="train_graph_sft.json")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    print("Loading graph map...")
    gmap = load_graph_map(args.graph_map)
    print(f"  {len(gmap)} graphs loaded")

    print("Loading dataset...")
    with open(args.dataset) as f:
        dataset = json.load(f)
    print(f"  {len(dataset)} samples loaded")

    stats = defaultdict(lambda: {"ok": 0, "mismatch": 0, "error": 0})
    verify_counts = defaultdict(int)
    output = []

    for i, sample in enumerate(dataset):
        image_path = sample[2]["content"][0]["image"]
        question = sample[2]["content"][1]["text"]
        # concise_answer might be at index 4 or elsewhere
        gt_answer = None
        for part in sample:
            if isinstance(part, dict) and "concise_answer" in part:
                gt_answer = part["concise_answer"]
                break
        if gt_answer is None:
            # fallback: use assistant text
            gt_answer = sample[3]["content"][0]["text"]

        try:
            gnum = image_to_graph_num(image_path)
            graph_data = gmap[gnum]
            G, is_dir = build_nx_graph(graph_data["graph_info"])
        except Exception as e:
            print(f"  [ERROR] idx={i}: cannot build graph: {e}")
            stats["_graph_error"]["error"] += 1
            output.append(sample)
            continue

        fn = route_question(question)
        if fn is None:
            print(f"  [WARN] idx={i}: no template for: {question[:80]}")
            stats["_no_template"]["error"] += 1
            output.append(sample)
            continue

        fn_name = fn.__name__

        try:
            cot = fn(G, is_dir, question, gt_answer, image_path = image_path)
        except Exception as e:
            print(f"  [ERROR] idx={i} ({fn_name}): {e}")
            stats[fn_name]["error"] += 1
            output.append(sample)
            continue

        # Verify
        m_ans = re.search(r"The answer is (.+)\.$", cot)
        if m_ans:
            cot_ans = m_ans.group(1).strip()
            if cot_ans.lower() == gt_answer.lower():
                stats[fn_name]["ok"] += 1
            else:
                stats[fn_name]["mismatch"] += 1
                if stats[fn_name]["mismatch"] <= 2:
                    print(f"  [MISMATCH] idx={i} ({fn_name}): cot={cot_ans!r}, gt={gt_answer!r}")

        # Build output: preserve original structure, replace assistant text
        new_sample = [
            sample[0],
            sample[1],
            sample[2],
            {"role": "assistant", "content": [{"type": "text", "text": cot}]},
            {"concise_answer": gt_answer},
            sample[4],
        ]
        output.append(new_sample)

        if args.verify:
            verify_counts[fn_name] += 1
            if verify_counts[fn_name] <= 2:
                print(f"\n--- idx={i} [{fn_name}] ---")
                print(f"  Q: {question}")
                print(f"  GT: {gt_answer}")
                print(f"  CoT:\n    {cot}")

    # Report
    print("\n" + "=" * 60)
    print("STATISTICS")
    print("=" * 60)
    total_ok = total_mis = total_err = 0
    for fn_name in sorted(stats):
        s = stats[fn_name]
        total_ok += s["ok"]
        total_mis += s["mismatch"]
        total_err += s["error"]
        mark = "✓" if s["mismatch"] == 0 and s["error"] == 0 else "⚠"
        print(
            f"  {mark} {fn_name:35s}  ok={s['ok']:4d}  "
            f"mismatch={s['mismatch']:3d}  error={s['error']:3d}"
        )
    print(f"\n  TOTAL: ok={total_ok}, mismatch={total_mis}, error={total_err}")

    if not args.verify:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
        print(f"\nWritten: {args.output}")
    else:
        print("\n[VERIFY MODE] No output written.")


if __name__ == "__main__":
    main()