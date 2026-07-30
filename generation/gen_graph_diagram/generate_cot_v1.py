"""
generate_cot_v2.py
------------------
Generate visually-grounded Chain-of-Thought (CoT) for graph QA dataset.

Each CoT begins with a visual observation of the graph structure, followed
by step-by-step reasoning using visual language ("I can see", "Looking at",
"Tracing the edges", etc.) to bridge the gap between image perception and
graph-theoretic reasoning.

Usage:
    python generate_cot_v2.py \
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
# 2. VISUAL DESCRIPTION HELPERS
# ============================================================================

def describe_graph(G, is_directed: bool) -> str:
    """Generate a visual description prefix for the graph."""
    nodes = sorted(G.nodes())
    edges = list(G.edges())
    node_str = ", ".join(nodes)

    if is_directed:
        edge_strs = [f"{u}→{v}" for u, v in edges]
    else:
        edge_strs = [f"{u}-{v}" for u, v in edges]

    if not edges:
        return (
            f"In the graph, I can see {len(nodes)} nodes: {node_str}, "
            f"and there are no edges."
        )

    edge_str = ", ".join(edge_strs)

    
    if len(edges) <= 15:
        return (
            f"In the graph, I can see {len(nodes)} nodes: {node_str}, "
            f"and the edges are: {edge_str}."
        )
    else:
        # For large graphs, summarize
        shown = ", ".join(edge_strs[:12])
        return (
            f"In the graph, I can see {len(nodes)} nodes: {node_str}, "
            f"with {len(edges)} edges including: {shown}, and others."
        )


def visible_neighbors(G, node, is_directed):
    """Get neighbors as they'd be 'visible' in the image."""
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
# 4. COT TEMPLATE FUNCTIONS (with visual grounding)
# ============================================================================

# --- L1: Basic graph properties ---

def cot_num_nodes(G, is_dir, q, a):
    desc = describe_graph(G, is_dir)
    nodes = sorted(G.nodes())
    # return (
    #     f"{desc}\n"
    #     f"Counting the nodes I can see: {len(nodes)}.\n"
    #     f"The answer is {len(nodes)}."
    # )
    return (
        "I observe several labeled nodes in the graph.\n"
        f"By counting the visible node markers one by one, I can obtain a total of {len(nodes)} nodes.\n"
        f"The answer is {len(nodes)}."
    )

import random
def cot_num_edges(G, is_dir, q, a):
    desc = describe_graph(G, is_dir)
    n = G.number_of_edges()
    edges = list(G.edges())
    first_sents = [
        "I scan the graph and identify all edges between nodes",
        "The graph shows multiple node connections",
        "I observe several connections between nodes"
        "I scan the graph and identify all visible arrows between nodes",
        "The graph contains several arrows connecting pairs of nodes",
        "I observe several directed connections between nodes"
    ]
    
    if is_dir:
        edge_strs = [f"{u}→{v}" for u, v in edges]
        first_sent = random.choice(first_sents[3:])
    else:
        edge_strs = [f"{u}-{v}" for u, v in edges]
        first_sent = random.choice(first_sents[:3])
    
    edge_str = ", ".join(edge_strs)
    
    if len(edges) < 6:
        return (
            f"I can identify the edges {edge_str}.\n"
            f"Counting these connections gives {n} edges in total.\n"
            f"The answer is {n}."
        )
    elif len(edges) < 11:
        shown = ", ".join(edge_strs[:4])
        
        return(
            f"{first_sent}, including {shown}.\n"
            f"After counting all visible connections carefully, the graph contains {n} edges.\n"
            f"The answer is {n}."
        )
    else:
        return (
            f"{first_sent}.\n"
            f"By examining each edge carefully, I identify {n} distinct edges in the graph.\n"
            f"The answer is {n}."
        )
    # return (
    #     f"{desc}\n"
    #     f"Counting all the edges I can see in the graph: {n}.\n"
    #     f"The answer is {n}."
    # )


def cot_total_degree(G, is_dir, q, a):
    desc = describe_graph(G, is_dir)
    nodes = sorted(G.nodes())
    parts = [f"{nd}({G.degree(nd)})" for nd in nodes]
    total = sum(G.degree(nd) for nd in nodes)
    return (
        f"{desc}\n"
        f"Looking at each node, their degrees are: {', '.join(parts)}. "
        f"Summing all degrees gives {total}.\n"
        f"The answer is {total}."
    )


def cot_highest_degree(G, is_dir, q, a):
    desc = describe_graph(G, is_dir)
    degrees = {nd: G.degree(nd) for nd in G.nodes()}
    max_d = max(degrees.values())
    parts = [f"{nd}({d})" for nd, d in sorted(degrees.items())]
    return (
        f"{desc}\n"
        f"Looking at each node, their degrees are: {', '.join(parts)}. "
        f"The highest degree I can see is {max_d}.\n"
        f"The answer is {max_d}."
    )


def cot_highest_degree_nodes(G, is_dir, q, a):
    desc = describe_graph(G, is_dir)
    degrees = {nd: G.degree(nd) for nd in G.nodes()}
    max_d = max(degrees.values())
    winners = sorted([nd for nd, d in degrees.items() if d == max_d])
    parts = [f"{nd}({d})" for nd, d in sorted(degrees.items())]
    ans = ", ".join(winners)
    return (
        f"{desc}\n"
        f"Looking at each node, their degrees are: {', '.join(parts)}. "
        f"The highest degree is {max_d}, achieved by: {ans}.\n"
        f"The answer is {ans}."
    )


# def cot_node_degree(G, is_dir, q, a):
#     desc = describe_graph(G, is_dir)
#     nd = extract_single_node(q, [r"degree of node\s+([A-Z])\b"])
#     nbrs = visible_neighbors(G, nd, is_dir)
#     d = G.degree(nd)
#     if nbrs:
#         return (
#             f"{desc}\n"
#             f"Looking at node {nd}, I can see it connects to: {', '.join(nbrs)}. "
#             f"So the degree of node {nd} is {d}.\n"
#             f"The answer is {d}."
#         )
#     return (
#         f"{desc}\n"
#         f"Looking at node {nd}, I can see it has no connections to other nodes. "
#         f"So the degree of node {nd} is 0.\n"
#         f"The answer is 0."
#     )
def cot_node_degree(G, is_dir, q, a):
    desc = describe_graph(G, is_dir)
    nd = extract_single_node(q, [r"degree of node\s+([A-Z])\b"])
    nbrs = visible_neighbors(G, nd, is_dir)
    d = G.degree(nd)
    if len(G.nodes()) <= 8:
        checks = []
        for other in sorted(G.nodes()):
            if other == nd: continue
            if other in nbrs:
                checks.append(f"There is an edge between {nd} and {other}.")
            else:
                checks.append(f"There is no edge between {nd} and {other}.")
        check_str = " ".join(checks)
        return (
            # f"{desc}\n"
            f"Looking at node {nd}, I check each connection. {check_str} "
            f"So node {nd} has {d} connection(s).\n"
            f"The answer is {d}."
        )
    else:
        # 大图用简洁版
        return (
            # f"{desc}\n"
            f"Looking at node {nd}, I can see it connects to: {', '.join(nbrs)}. "
            f"So the degree of node {nd} is {d}.\n"
            f"The answer is {d}."
        )

def cot_edges_connected(G, is_dir, q, a):
    desc = describe_graph(G, is_dir)
    nd = extract_single_node(q, [r"connected to node\s+([A-Z])\b"])
    d = G.degree(nd)
        
    return (
        # f"{desc}\n"
        f"Looking at node {nd}, I can count {d} edge(s) connected to it.\n"
        f"The answer is {d}."
    )


def cot_in_degree(G, is_dir, q, a):
    desc = describe_graph(G, is_dir)
    nd = extract_single_node(q, [r"in-degree of node\s+([A-Z])\b"])
    preds = sorted(list(G.predecessors(nd)))
    indeg = G.in_degree(nd)
    if preds:
        return (
            # f"{desc}\n"
            f"Looking at the arrows pointing into node {nd}, I can see edges coming from: {', '.join(preds)}. "
            f"So the in-degree of node {nd} is {indeg}.\n"
            f"The answer is {indeg}."
        )
    return (
        # f"{desc}\n"
        f"Looking at node {nd}, I can see no arrows pointing into it. "
        f"So the in-degree of node {nd} is 0.\n"
        f"The answer is 0."
    )


def cot_out_degree(G, is_dir, q, a):
    desc = describe_graph(G, is_dir)
    nd = extract_single_node(q, [r"out-degree of node\s+([A-Z])\b"])
    succs = sorted(list(G.successors(nd)))
    outdeg = G.out_degree(nd)
    if succs:
        return (
            f"{desc}\n"
            f"Looking at the arrows going out from node {nd}, I can see edges to: {', '.join(succs)}. "
            f"So the out-degree of node {nd} is {outdeg}.\n"
            f"The answer is {outdeg}."
        )
    return (
        f"{desc}\n"
        f"Looking at node {nd}, I can see no arrows going out from it. "
        f"So the out-degree of node {nd} is 0.\n"
        f"The answer is 0."
    )


# --- L2: Edge / neighbor / component queries ---

def cot_is_edge(G, is_dir, q, a):
    desc = describe_graph(G, is_dir)
    m = re.search(r"edge between node\s+([A-Z])\s+and\s+node\s+([A-Z])", q)
    u, v = m.group(1), m.group(2)
    exists = G.has_edge(u, v) or G.has_edge(v, u)
    yn = "Yes" if exists else "No"
    if exists:
        return (
            f"{desc}\n"
            f"Looking at nodes {u} and {v}, I can see there is an edge connecting them.\n"
            f"The answer is {yn}."
        )
    return (
        f"{desc}\n"
        f"Looking at nodes {u} and {v}, I cannot see any edge between them.\n"
        f"The answer is {yn}."
    )


def cot_directed_edge(G, is_dir, q, a):
    desc = describe_graph(G, is_dir)
    m = re.search(r"directed edge from node\s+([A-Z])\s+to node\s+([A-Z])", q)
    u, v = m.group(1), m.group(2)
    exists = G.has_edge(u, v)
    yn = "Yes" if exists else "No"
    if exists:
        return (
            f"{desc}\n"
            f"Looking at node {u}, I can see an arrow pointing from {u} to {v}.\n"
            f"The answer is {yn}."
        )
    return (
        f"{desc}\n"
        f"Looking at node {u}, I cannot see any arrow from {u} to {v}.\n"
        f"The answer is {yn}."
    )


def cot_incoming_edge(G, is_dir, q, a):
    desc = describe_graph(G, is_dir)
    m = re.search(r"incoming edge to node\s+([A-Z])\s+from node\s+([A-Z])", q)
    target, source = m.group(1), m.group(2)
    exists = G.has_edge(source, target)
    yn = "Yes" if exists else "No"
    if exists:
        return (
            f"{desc}\n"
            f"Looking at node {target}, I can see an incoming arrow from {source}.\n"
            f"The answer is {yn}."
        )
    return (
        f"{desc}\n"
        f"Looking at node {target}, I cannot see any incoming arrow from {source}.\n"
        f"The answer is {yn}."
    )


def cot_points_to(G, is_dir, q, a):
    desc = describe_graph(G, is_dir)
    m = re.search(r"Does node\s+([A-Z])\s+point to node\s+([A-Z])", q)
    u, v = m.group(1), m.group(2)
    exists = G.has_edge(u, v)
    yn = "Yes" if exists else "No"
    if exists:
        return (
            f"{desc}\n"
            f"Looking at node {u}, I can see it has an arrow pointing to {v}.\n"
            f"The answer is {yn}."
        )
    return (
        f"{desc}\n"
        f"Looking at node {u}, I cannot see any arrow from {u} to {v}.\n"
        f"The answer is {yn}."
    )


def cot_are_neighbors(G, is_dir, q, a):
    desc = describe_graph(G, is_dir)
    m = re.search(r"Are node\s+([A-Z])\s+and\s+node\s*([A-Z])\s+neighbors", q)
    u, v = m.group(1), m.group(2)
    if is_dir:
        is_nbr = G.has_edge(u, v) or G.has_edge(v, u)
    else:
        is_nbr = G.has_edge(u, v)
    yn = "Yes" if is_nbr else "No"
    if is_nbr:
        return (
            f"{desc}\n"
            f"Looking at nodes {u} and {v}, I can see they are directly connected.\n"
            f"The answer is {yn}."
        )
    return (
        f"{desc}\n"
        f"Looking at nodes {u} and {v}, I cannot see a direct connection between them.\n"
        f"The answer is {yn}."
    )


def cot_list_neighbors(G, is_dir, q, a):
    desc = describe_graph(G, is_dir)
    nd = extract_single_node(q, [r"neighbors of node\s+([A-Z])\b"])
    nbrs = visible_neighbors(G, nd, is_dir)
    if not nbrs:
        return (
            f"{desc}\n"
            f"Looking at node {nd}, I cannot see any edges connecting it to other nodes. "
            f"It has no neighbors.\n"
            f"The answer is None."
        )
    ans = ", ".join(nbrs)
    return (
        f"{desc}\n"
        f"Looking at node {nd}, I can see it connects to: {ans}.\n"
        f"The answer is {ans}."
    )


def cot_same_component(G, is_dir, q, a):
    desc = describe_graph(G, is_dir)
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
    else:  # strongly connected
        same = nx.has_path(G, u, v) and nx.has_path(G, v, u)

    yn = "Yes" if same else "No"
    if same:
        return (
            f"{desc}\n"
            f"Tracing the edges in the graph, I can find a path connecting {u} and {v}, "
            f"so they are in the same {comp_type} component.\n"
            f"The answer is {yn}."
        )
    return (
        f"{desc}\n"
        f"Tracing the edges in the graph, I cannot find a path connecting {u} and {v} "
        f"{'in both directions ' if comp_type == 'strongly connected' else ''}"
        f"so they are not in the same {comp_type} component.\n"
        f"The answer is {yn}."
    )


# --- L3: Paths and cycles ---

def cot_is_path(G, is_dir, q, a):
    desc = describe_graph(G, is_dir)
    src, dst = extract_two_nodes(q)
    has = nx.has_path(G, src, dst)
    yn = "Yes" if has else "No"
    if has:
        path = nx.shortest_path(G, src, dst)
        steps = " → ".join(path)
        return (
            f"{desc}\n"
            f"Starting from node {src}, I trace the edges: {steps}. "
            f"I can reach node {dst}, so a path exists.\n"
            f"The answer is {yn}."
        )
    return (
        f"{desc}\n"
        f"Starting from node {src}, I trace all reachable edges but cannot find "
        f"a way to reach node {dst}.\n"
        f"The answer is {yn}."
    )


def cot_shortest_path(G, is_dir, q, a):
    desc = describe_graph(G, is_dir)
    src, dst = extract_two_nodes(q)
    path = nx.shortest_path(G, src, dst)
    steps = " → ".join(path)
    ans = ", ".join(path)
    return (
        f"{desc}\n"
        f"Starting from node {src}, I look for the shortest route to {dst}. "
        f"Tracing the edges: {steps}.\n"
        f"The answer is {ans}."
    )


def cot_shortest_path_length(G, is_dir, q, a):
    desc = describe_graph(G, is_dir)
    src, dst = extract_two_nodes(q)
    path = nx.shortest_path(G, src, dst)
    length = len(path) - 1
    steps = " → ".join(path)
    return (
        f"{desc}\n"
        f"Tracing the shortest route from {src} to {dst}: {steps}. "
        f"This path has {length} edge(s).\n"
        f"The answer is {length}."
    )


def cot_is_cycle(G, is_dir, q, a):
    desc = describe_graph(G, is_dir)
    try:
        nx.find_cycle(G)
        yn = "Yes"
        return (
            f"{desc}\n"
            f"Tracing the edges in the graph, I can find a path that leads back "
            f"to a previously visited node, forming a cycle.\n"
            f"The answer is {yn}."
        )
    except nx.NetworkXNoCycle:
        yn = "No"
        return (
            f"{desc}\n"
            f"Tracing every possible path in the graph, none of them lead back "
            f"to a previously visited node. There is no cycle.\n"
            f"The answer is {yn}."
        )


def cot_smallest_cycle(G, is_dir, q, a):
    desc = describe_graph(G, is_dir)
    min_len = float("inf")
    for node in G.nodes():
        for nbr in G.neighbors(node):
            H = G.copy()
            H.remove_edge(node, nbr)
            try:
                if nx.has_path(H, nbr, node):
                    cycle_len = nx.shortest_path_length(H, nbr, node) + 1
                    min_len = min(min_len, cycle_len)
            except Exception:
                pass

    if min_len == float("inf"):
        return (
            f"{desc}\n"
            f"Tracing all possible paths in the graph, I cannot find any cycle.\n"
            f"The answer is 0."
        )
    return (
        f"{desc}\n"
        f"Examining all possible cycles in the graph, the smallest cycle "
        f"I can find has length {min_len}.\n"
        f"The answer is {min_len}."
    )


def cot_cycles_include_node(G, is_dir, q, a):
    desc = describe_graph(G, is_dir)
    nd = extract_single_node(q, [r"include node\s+([A-Z])\b"])
    return (
        f"{desc}\n"
        f"Tracing all possible cycles that pass through node {nd}, "
        f"I can find {a} unique cycle(s).\n"
        f"The answer is {a}."
    )


# --- L4: Removal / resilience ---

def cot_remove_node_cc(G, is_dir, q, a):
    desc = describe_graph(G, is_dir)
    nd = extract_single_node(q, [r"If node\s+([A-Z])\b"])
    m = re.search(
        r"how many\s+(connected|weakly connected|strongly connected)\s+components", q
    )
    comp_type = m.group(1)

    H = G.copy()
    H.remove_node(nd)
    remaining_nodes = sorted(H.nodes())

    if comp_type == "connected":
        UH = H.to_undirected() if is_dir else H
        n_comp = nx.number_connected_components(UH)
    elif comp_type == "weakly connected":
        n_comp = nx.number_weakly_connected_components(H)
    else:
        n_comp = nx.number_strongly_connected_components(H)

    return (
        f"{desc}\n"
        f"If I remove node {nd} and all its edges, the remaining nodes are: "
        f"{', '.join(remaining_nodes)}. "
        f"Looking at how these remaining nodes connect, I can identify "
        f"{n_comp} {comp_type} component(s).\n"
        f"The answer is {n_comp}."
    )


def cot_remove_edge_reach(G, is_dir, q, a):
    desc = describe_graph(G, is_dir)
    u, v = extract_edge_nodes(q)
    m = re.search(r"can\s+([A-Z])\s+still\s+reach\s+([A-Z])", q)
    src, dst = m.group(1), m.group(2)

    H = G.copy()
    if H.has_edge(u, v):
        H.remove_edge(u, v)
    if not is_dir and H.has_edge(v, u):
        H.remove_edge(v, u)

    reachable = (
        nx.has_path(H, src, dst) if H.has_node(src) and H.has_node(dst) else False
    )
    yn = "Yes" if reachable else "No"

    if reachable:
        alt_path = nx.shortest_path(H, src, dst)
        steps = " → ".join(alt_path)
        return (
            f"{desc}\n"
            f"If I remove the edge between {u} and {v}, I look for another route "
            f"from {src} to {dst}. Tracing the remaining edges: {steps}. "
            f"{src} can still reach {dst}.\n"
            f"The answer is {yn}."
        )
    return (
        f"{desc}\n"
        f"If I remove the edge between {u} and {v}, I look for another route "
        f"from {src} to {dst}. Tracing all remaining edges, I cannot find a path. "
        f"{src} cannot reach {dst}.\n"
        f"The answer is {yn}."
    )


# ============================================================================
# 5. ROUTER
# ============================================================================

ROUTES = [
    # L1
    (r"^How many nodes are in the graph\?$", cot_num_nodes),
    (r"^How many edges are in the graph\?$", cot_num_edges),
    (r"^What is the total degree in the graph\?$", cot_total_degree),
    (r"^What is the highest degree in the graph\?$", cot_highest_degree),
    (r"^Which node has the highest degree in the graph\? List all nodes.$", cot_highest_degree_nodes),
    (r"What is the degree of node\s+[A-Z]\?$", cot_node_degree),
    (r"How many edges are connected to node\s+[A-Z]\?$", cot_edges_connected),
    (r"What is the in-degree of node\s+[A-Z]\?$", cot_in_degree),
    (r"What is the out-degree of node\s+[A-Z]\?$", cot_out_degree),
    # L2
    (r"Is there an edge between node", cot_is_edge),
    (r"Is there a directed edge from node", cot_directed_edge),
    (r"Is there a incoming edge to node", cot_incoming_edge),
    (r"Does node\s+[A-Z]\s+point to node", cot_points_to),
    (r"Are node\s+[A-Z]\s+and\s+node\s*[A-Z]\s+neighbors", cot_are_neighbors),
    (r"neighbors of node\s+[A-Z]\?", cot_list_neighbors),
    (r"Are node .+ in the same .+ component", cot_same_component),
    # L3
    (r"^Is there a path from", cot_is_path),
    (r"What is the shortest path from .+ to .+\?", cot_shortest_path),
    (r"What is the length of the shortest path from", cot_shortest_path_length),
    (r"Is there a cycle in the graph\?$", cot_is_cycle),
    (r"What is the length of the smallest cycle\?$", cot_smallest_cycle),
    (r"How many unique cycles include node", cot_cycles_include_node),
    # L4
    (r"If node .+ is removed, how many .+ components remain\?$", cot_remove_node_cc),
    (r"If the edge between .+ is removed, can .+ still reach", cot_remove_edge_reach),
]


def route_question(question: str):
    for pat, fn in ROUTES:
        if re.search(pat, question):
            return fn
    return None


# ============================================================================
# 6. MAIN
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
            cot = fn(G, is_dir, question, gt_answer)
        except Exception as e:
            print(f"  [ERROR] idx={i} ({fn_name}): {e}")
            stats[fn_name]["error"] += 1
            output.append(sample)
            continue

        # Verify answer
        m = re.search(r"The answer is (.+)\.$", cot)
        if m:
            cot_ans = m.group(1).strip()
            if cot_ans.lower() == gt_answer.lower():
                stats[fn_name]["ok"] += 1
            else:
                stats[fn_name]["mismatch"] += 1
                if stats[fn_name]["mismatch"] <= 2:
                    print(
                        f"  [MISMATCH] idx={i} ({fn_name}): "
                        f"cot_ans={cot_ans!r}, gt={gt_answer!r}"
                    )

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
