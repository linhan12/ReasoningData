import json
import networkx as nx 
import random
import os 
from argparse import ArgumentParser
import numpy as np
from collections import Counter
# question typeooo
# 基础结构
L1_QA = [
    {"Q": "How many nodes are in the graph?", "A": "A1", "diff": 0.2},
    {"Q": "How many edges are in the graph?", "A": "A2", "diff": 0.2},
    {"Q": "How many edges are connected to node {NODE}?", "A": "A3", "diff": 0.25},
    {"Q": "What is the degree of node {NODE}?", "A": "A4", "diff": 0.25},
    # The degree of a node in an undirected graph is the number of edges incident to that node, with each loop counted twice.
    {"Q": "What is the total degree in the graph?", "A": "A5", "diff": 0.3},
    {"Q": "What is the highest degree in the graph?", "A": "A6", "diff": 0.35},
    {"Q": "Which node has the highest degree in the graph? List all nodes if there are more than one answer.", "A": "A7", "diff": 0.35},
    {"Q": "What is the in-degree of node {NODE}?", "A": "A8", "diff": 0.35},
    {"Q": "What is the out-degree of node {NODE}?", "A": "A9", "diff": 0.35},
]
# 邻接 连通
L2_QA = [
    {"Q": "Is there an edge between node {NODE_1} and node {NODE_2}?","A": "A10", "diff": 0.4},
    # 1-2: only for undirected graph
    {"Q": "Are node {NODE_1} and node{NODE_2} neighbors?", "A": "A11", "diff": 0.4},
    {"Q": "Are node {NODE_1} and node {NODE_2} in the same connected component?", "A": "A12", "diff": 0.45},
    {"Q": "What are the neighbors of node {NODE_1}? List all neighbors.", "A": "A11_2", "diff": 0.45},
    {"Q": "Which nodes are the neighbors of node {NODE_1}? List all neighbors.", "A": "A11_2", "diff": 0.45},
    #  the following are for directed graph
    {"Q": "Are node {NODE_1} and node {NODE_2} in the same weakly connected component?", "A": "A13", "diff": 0.45},
    {"Q": "Are node {NODE_1} and node {NODE_2} in the same strongly connected component?", "A": "A14", "diff": 0.45},
    {"Q": "Is there a directed edge from node {NODE_1} to node {NODE_2}?", "A": "A15", "diff": 0.45},
    {"Q": "Is there a incoming edge to node {NODE_2} from node {NODE_1}?", "A": "A15", "diff": 0.45},
    {"Q": "Does node {NODE_1} point to node {NODE_2}?", "A": "A15", "diff": 0.45},
]
# 路径推理
L3_QA = [
    {"Q": "A cycle in a graph is a closed path in which no vertices (and hence no edges) are repeated, except for the starting and ending vertex. \
        Is there a cycle in the graph?", "A": "A16", "diff": 0.5},
    {"Q": "A cycle in a graph is a closed path in which no vertices (and hence no edges) are repeated, except for the starting and ending vertex. \
        How many unque cycles include node {NODE_1} in total?", "A": "A16_2", "diff": 0.6},
    {"Q": "A cycle in a graph is a closed path in which no vertices (and hence no edges) are repeated, except for the starting and ending vertex. \
        What is the length of the smallest cycle?", "A": "A16_1_1", "diff": 0.65},
    # {"Q": "A cycle in a graph is a closed path in which no vertices (and hence no edges) are repeated, except for the starting and ending vertex. What is the smallest cycle in the graph?", "A": "A16_1_2", "diff": 0.65},
    {"Q": "Is there a path from {NODE_1} to {NODE_2}?", "A": "A17", "diff": 0.6},
    {"Q": "What is the length of the shortest path from {NODE_1} to {NODE_2}?", "A": "A18", "diff": 0.7},
    {"Q": "What is the shortest path from {NODE_1} to {NODE_2}?", "A": "A18_2", "diff": 0.75}
]
# 反事实推理
L4_QA = [
    {"Q": "If the edge between {NODE_1} and {NODE_2} is removed, can {NODE_1} still reach {NODE_3}?", "A": "A19", "diff": 0.85},
    {"Q": "If node {NODE_1} is removed, how many connected components remain?", "A": "A20", "diff": 0.85},
    {"Q": "If node {NODE_1} is removed, how many strongly connected components remain?", "A": "A20", "diff": 0.85},
    {"Q": "If node {NODE_1} is removed, how many weakly connected components remain?", "A": "A20", "diff": 0.85}
]

# QUESTION_DIFFICULTY = {
#     "count_nodes": 0.2,
#     "count_edges": 0.2,
#     "degree": 0.35,
#     "connected": 0.4,
#     "cycle_check": 0.5,
#     "path_exist": 0.6,
#     "shortest_path": 0.7,
#     "reachable": 0.75,
#     "conditional_remove_node": 0.85,
#     "compositional_query": 1.0
# }

def construct_graph_from_json(graph_info: dict):
    
    nodes = list(graph_info["graph_info"]["nodes"].keys())
    edges = [(each["source"], each["target"]) for each in graph_info["graph_info"]["edges"]]
    G = nx.DiGraph() if "direct" in graph_info["graph_info"]["edges"][0]["relation"] else nx.Graph()
    G.add_nodes_from(nodes)
    G.add_edges_from(edges)
    return G

def solve_A1(G):
    return G.number_of_nodes()

def solve_A2(G):
    return G.number_of_edges()

#  A3 == A4
def solve_A3(G, node):
    if G.is_directed():
        return G.in_degree(node) + G.out_degree(node)
    else:
        return G.degree(node)
def solve_A4(G, node):
    if G.is_directed():
        return G.in_degree(node) + G.out_degree(node)
    else:
        return G.degree(node)

# 对于有向图，总度数= 总入度 + 总出度 
def solve_A5(G):
    return 2 * G.number_of_edges()

def solve_A6(G):
    if G.is_directed():
       max_degree = max(
            G.in_degree(n) + G.out_degree(n)
            for n in list(G.nodes())
        )
    else:
        max_degree = max(d for _, d in G.degree())
    return max_degree

def solve_A7(G):
    if G.is_directed():
        max_nodes = []
        degrees = [[n,G.in_degree(n) + G.out_degree(n)] for n in list(G.nodes())]
        _, max_degree = max(
            degrees, key = lambda x: x[1]
        )
        for n, nd in degrees:
            if nd == max_degree:
                max_nodes.append(n)
    else:
        max_nodes = []
        _, max_degree = max(G.degree(), key=lambda x: x[1])
        for n, nd in list(G.degree()):
            if nd == max_degree:
                max_nodes.append(n)
    
    return ", ".join(sorted(max_nodes))
    
def solve_A8(G, node):
    assert G.is_directed(), "Error: Graph is not directed!!!"
    return G.in_degree(node)

def solve_A9(G, node):
    assert G.is_directed(), "Error: Graph is not directed!!!"
    return G.out_degree(node)

def solve_A10(G, n1, n2):
    if G.has_edge(n1, n2) or G.has_edge(n2, n1):
        return "Yes"
    else:
        return "No"
    
def solve_A11(G, n1, n2):
    assert not G.is_directed(), "Error: Graph should not be directed!"
    if n2 in G.neighbors(n1):
        return "Yes"
    else:
        return "No"

def solve_A11_2(G, n1):
    assert not G.is_directed(), "Error: Graph should not be directed!"
    nbs = list(G.neighbors(n1))
    nbs = sorted(nbs)
    if nbs:
        return ", ".join(nbs)
    else:
        return "None" 

def solve_A12(G, n1, n2):
    assert not G.is_directed(), "Error: Graph should not be directed!"
    connected = nx.has_path(G, source = n1, target = n2)
    if connected:
        return "Yes"
    else:
        return "No"
   

def solve_A13(G, n1, n2):
    assert G.is_directed(), "Error: Graph should be directed!"
    connected = any(n1 in comp and n2 in comp
                for comp in nx.weakly_connected_components(G))
    if connected:
        return "Yes"
    else:
        return "No"
    

def solve_A14(G, n1, n2):
    assert G.is_directed(), "Error: Graph should be directed!"
    connected = any(n1 in comp and n2 in comp
                for comp in nx.strongly_connected_components(G))
    if connected:
        return "Yes"
    else:
        return "No"


def solve_A15(G, n1, n2):
    assert G.is_directed(), "Error: Graph should be directed!"
    if G.has_edge(n1, n2):
        return "Yes"
    else:
        return "No"
    

def solve_A16(G):
    if not G.is_directed():
        has_cycle = len(list(nx.cycle_basis(G))) > 0
    else:
        has_cycle = len(list(nx.simple_cycles(G))) > 0
    if has_cycle:
        return "Yes"
    else:
        return "No"
  

def find_smallest_cycle(G, version=1):
    if G.is_directed():
        cycles = list(nx.simple_cycles(G))
        if not cycles:
            return "No cycle."
        smallest = min(cycles, key = len)
        if version == 1:
            # return cycle length
            return len(smallest)
        else:
            # return cycle
            return smallest
    else:
        from collections import deque, defaultdict
        min_cycle_len = float('inf')
        min_cycle = None
        n = len(list(G.nodes))
        for start_node in G.nodes:
            dist = {node: -1 for node in G.nodes}
            parent = {node: None for node in G.nodes}
            
            dist[start_node] = 0
            queue = deque([start_node])
            while queue:
                u = queue.popleft()
                if dist[u] * 2 >= min_cycle_len:
                    break
                for v in G.neighbors(u):
                    if dist[v] == -1:
                        # 未访问过：记录信息，入队
                        dist[v] = dist[u] + 1
                        parent[v] = u
                        queue.append(v)
                    
                    elif v != parent[u]:
                        # 已访问过，且不是回头路 -> 发现环
                        current_len = dist[u] + dist[v] + 1
                        
                        if current_len < min_cycle_len:
                            min_cycle_len = current_len
                            
                            # --- 路径重构 ---
                            # 此时环的闭合处是边 (u, v)
                            # 我们分别从 u 和 v 回溯到 start_node
                            
                            # 1. 路径 u -> start
                            path_u = []
                            curr = u
                            while curr is not None:
                                path_u.append(curr)
                                curr = parent[curr]
                            
                            # 2. 路径 v -> start
                            path_v = []
                            curr = v
                            while curr is not None:
                                path_v.append(curr)
                                curr = parent[curr]
                            # 3. 拼接: start -> ... -> u -> v -> ... -> start
                            # path_u 是 [u, ..., start]，逆序后变为 [start, ..., u]
                            # path_v 是 [v, ..., start]
                            min_cycle = path_u[::-1] + path_v
        
        if version == 1:
            # return cycle length
            if min_cycle_len == float('inf'):
                return 0
            return min_cycle_len
        else:
            # return cycle
            return min_cycle
def solve_A16_1_1(G):
    return find_smallest_cycle(G, version=1)
# def solve_A16_1_2(G):
#     return find_smallest_cycle(G, version=2)
    
def solve_A16_2(G, node):
    if node not in G:
        return 0 
    
    if not G.is_directed():
        # has_cycle = len(list(nx.cycle_basis(G))) > 0
        DG = nx.DiGraph()
        DG.add_edges_from(G.edges())
        DG.add_edges_from([(v,u) for u, v in G.edges()])
        cycles = list(nx.simple_cycles(DG))
        
    else:
        cycles = list(nx.simple_cycles(G))
    count = 0
    for cycle in cycles:
        if node in cycle:
            count += 1
            
    return count

def solve_A17(G, n1, n2):
    if nx.has_path(G, source = n1, target = n2):
        return "Yes"
    else:
        return "No"

def solve_A18(G, n1, n2):
    try:
        length = nx.shortest_path_length(G, source=n1, target=n2)
    except nx.NetworkXNoPath:
        length = "No path."  # 或者 float('inf')
    return length

def solve_A18_2(G, n1, n2):
    if nx.has_path(G, n1, n2):
        path = nx.shortest_path(G, source=n1, target=n2)
        path = ", ".join(list(path))
    else:
        path = "No path."
    return path



def solve_A19(G, n1, n2, n3):
    assert G.has_edge(n1, n2) or G.has_edge(n2, n1), "Error: There is no edge between n1 and n2."
    H = G.copy()
    if G.has_edge(n1, n2):
        H.remove_edge(n1, n2)
    elif G.has_edge(n2, n1):
        H.remove_edge(n2, n1)
    # 判断可达性
    
    try:
        if nx.has_path(H, source = n1, target = n3):
            return "Yes"
        else:
            return "No"
    except nx.NetworkXNoPath:
        return "No"
    
def solve_A20(G, node, mode=None):
    H = G.copy()
    if node not in H:
        raise ValueError(f"Node {node} not in graph")
   
    H.remove_node(node)
    
    if H.is_directed():
        
        if mode == "weak":
            components = list(nx.weakly_connected_components(H))
        elif mode == "strong":
            components = list(nx.strongly_connected_components(H))
        else:
            raise ValueError("mode must be 'weak' or 'strong' for directed graphs")
    else:
       
        components = list(nx.connected_components(H))
    
    return len(components)

SOLVER_REGISTRY = {
    "A1": solve_A1,
    "A2": solve_A2,
    "A3": solve_A3,
    "A4": solve_A4,
    "A5": solve_A5,
    "A6": solve_A6,
    "A7": solve_A7,
    "A8": solve_A8,
    "A9": solve_A9,
    "A10": solve_A10,
    "A11": solve_A11,
    "A11_2": solve_A11_2,
    "A12": solve_A12,
    "A13": solve_A13,
    "A14": solve_A14,
    "A15": solve_A15,
    "A16": solve_A16,
    # "A16_1_2": solve_A16_1_2,
    "A16_1_1": solve_A16_1_1,
    "A16_2": solve_A16_2,
    "A17": solve_A17,
    "A18": solve_A18,
    "A18_2": solve_A18_2,
    "A19": solve_A19,
    "A20": solve_A20,
}

def gen_qa_l1(G):
    if G.is_directed():
        directed = True
    else:
        directed = False
    if not directed:
        random_pair = random.choice(L1_QA[:-2])
    else:
        random_pair = random.choice(L1_QA)
    question = random_pair["Q"]
    answer = random_pair["A"]
    q_diff = random_pair["diff"]
    answer_func = SOLVER_REGISTRY[answer]
    
    if "NODE" in question:
        node = random.choice(list(G.nodes))
        Q = question.format(NODE= node)
        A = answer_func(G, node)
    else:
        Q = question
        A = answer_func(G)
    
    return Q, str(A), q_diff

def gen_qa_l2(G):
    if not G.is_directed():
        qa_list = L2_QA[:5]
    else:
        qa_list = [L2_QA[0]] + L2_QA[5:]
        
    random_pair = random.choice(qa_list)
    question = random_pair["Q"]
    answer = random_pair["A"]
    q_diff = random_pair["diff"]
    answer_func = SOLVER_REGISTRY[answer]
    if "NODE_1" in question and "NODE_2" in question:
        n1, n2 = random.sample(list(G.nodes), k=2)
        Q = question.format(NODE_1=n1, NODE_2=n2)
        A = answer_func(G, n1, n2)
    elif "NODE_1" in question:
        node = random.choice(list(G.nodes))
        Q = question.format(NODE_1=node)
        A = answer_func(G, node)
    return Q, str(A), q_diff

def gen_qa_l3(G):
    random_pair = random.choice(L3_QA)
    question = random_pair["Q"]
    answer = random_pair["A"]
    q_diff = random_pair["diff"]
    answer_func = SOLVER_REGISTRY[answer]
    if "NODE_1" in question and "NODE_2" in question:
        n1, n2 = random.sample(list(G.nodes), k=2)
        while True:
            if nx.has_path(G, source = n1, target = n2):
                break
            n1, n2 = random.sample(list(G.nodes), k=2)
        Q = question.format(NODE_1=n1, NODE_2=n2)
        A = answer_func(G, n1, n2)
    elif "NODE_1" in question:
        node = random.choice(list(G.nodes))
        Q = question.format(NODE_1=node)
        A = answer_func(G, node)
    else:
        Q = question
        A = answer_func(G)
    return Q, str(A), q_diff
        
def gen_qa_l4(G):
    if not G.is_directed():
        random_pair = random.choice(L4_QA[:-2])
    else:
        random_pair = random.choice([L4_QA[0]] + L4_QA[2:])
    question = random_pair["Q"]
    answer = random_pair["A"]
    q_diff = random_pair["diff"]
    answer_func = SOLVER_REGISTRY[answer]
    if "NODE_2" in question and "NODE_3" in question:
        nodes = list(G.nodes)
        
        n1, n2 = random.choice(list(G.edges))
        nodes.remove(n1)
    
        n3 = random.choice(nodes)
        Q = question.format(NODE_1 = n1, NODE_2 = n2, NODE_3 = n3)
        A = answer_func(G, n1, n2, n3)
    elif "NODE_1" in question:
        n1 = random.choice(list(G.nodes))
        Q = question.format(NODE_1 = n1)
        if "strongly" in Q:
            A = answer_func(G, n1, mode="strong")
        elif "weakly" in Q:
            A = answer_func(G, n1, mode="weak")
        else:
            A = answer_func(G, n1)
    return Q, str(A), q_diff
def assign_difficulty_by_percentile(scores, num_levels=4):
    scores = np.array(scores)
    percentiles = [100*i/num_levels for i in range(1, num_levels)]
    boundaries = np.percentile(scores, percentiles)
    levels = []
    for s in scores:
        level = 1
        for b in boundaries:
            if s > b:
                level += 1
            else:
                break
        levels.append(level)
    level_size = Counter(levels)
    return levels, boundaries, level_size

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--data_dir", type = str)
    parser.add_argument("--max_index", type = int, default=0)
    args = parser.parse_args()
    image_dir = os.path.join(args.data_dir, "images")
    info_path = os.path.join(args.data_dir, "graph_map_plus_diff.jsonl")
    data = []
    with open(info_path, 'r') as f:
        for l in f:
            line = json.loads(l)
            if args.max_index > 0:
                if int(line["graph_id"].split("_")[-1])<= args.max_index:
                    data.append(line)
            else:
                data.append(line)
    print(f"graph_map_num:{len(data)}")
    
    image_list = os.listdir(image_dir)
    sort_image_list = sorted(image_list, key=lambda x: int(x.split("_")[0]))
    filtered_image_list = []
    for x in sort_image_list:
        if args.max_index > 0:
            if int(x.split("_")[0]) <= args.max_index:
                filtered_image_list.append(os.path.join(image_dir, x))
        else:
            filtered_image_list.append(os.path.join(image_dir, x))
    # 每个难度先生成一样数量的问题， 后面可以筛选改变比例
    question_difficulty_ratio = [1, 1, 1, 1]
    # total_num = len(data)
    total_num = len(filtered_image_list)
    l1, l2, l3, l4 = [int(each*total_num/sum(question_difficulty_ratio)) for each in question_difficulty_ratio]
    print(f"total_num:{total_num}")
    print("ratio:",l1, l2, l3, l4)
    dataset = []
    random.shuffle(filtered_image_list)
    for i in range(total_num):
        image_path = filtered_image_list[i]
        image_idx = int(os.path.basename(image_path).split("_")[0])
        each = data[image_idx]
        assert int(each["graph_id"].split("_")[-1]) == image_idx, f"unmatched image_idx:{image_idx}"
        graph_diff = each["graph_difficulty"]
        each_g = construct_graph_from_json(each)
        # digit = random.choice([0,1])
        # image_path = os.path.join(image_dir, f"{each['graph_id'].split('_')[1].strip()}_{digit}.jpg")
        if i < l1:
            Q_level = "L1"
            Q, A, q_diff = gen_qa_l1(each_g)
        elif i >= l1 and i < l1+l2:
            Q_level = "L2"
            Q, A, q_diff = gen_qa_l2(each_g)
        elif i >= l1+l2 and i < l1+l2+l3:
            Q, A, q_diff = gen_qa_l3(each_g)
            Q_level = "L3"
        else:
            Q_level = "L4"
            Q, A, q_diff = gen_qa_l4(each_g)
        diff = 0.6 * graph_diff + 0.4 * q_diff
        print(f"diff:{diff}, graph_diff:{graph_diff}, q_diff:{q_diff}")
        
        dataset.append([
            {"diff_score": round(diff,2)},
            {"Q_level": Q_level},
            {
            "role": "user",
            "content": [
                {
                    "type": "image", 
                    "image": image_path,
                },
                {"type": "text", "text": Q}
            ]
            },
            {
            "role": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": A
                }
            ]
            }
        ]
        )
    sort_dataset = sorted(dataset, key = lambda x: x[0]["diff_score"])
    scores = [s[0]["diff_score"] for s in sort_dataset]
    levels, boundaries, level_size = assign_difficulty_by_percentile(scores, num_levels=4)
    print(f"boundaries:{boundaries}")
    print(f"level_size:{level_size}")
    for i in range(len(sort_dataset)):
        level = levels[i]
        sort_dataset[i].append({"difficulty": f"L{level}"})

    outpath = os.path.join(args.data_dir, "train_graph.json")
    with open(outpath, 'w') as f:
        json.dump(sort_dataset, f, indent = 4)
    print(f"successfully write training data into {outpath}")
    
    # outpath = os.path.join(args.data_dir, "train_graph_l1.json")
    # with open(outpath, 'w') as f:
    #     json.dump(dataset[:l1], f, indent = 4)
    # print(f"successfully write l1 training data into {outpath}")
    
    # outpath = os.path.join(args.data_dir, "train_graph_l2.json")
    # with open(outpath, 'w') as f:
    #     json.dump(dataset[l1:l1+l2], f, indent = 4)
    # print(f"successfully write l2 training data into {outpath}")
    
    # outpath = os.path.join(args.data_dir, "train_graph_l3.json")
    # with open(outpath, 'w') as f:
    #     json.dump(dataset[l1+l2:l1+l2+l3], f, indent = 4)
    # print(f"successfully write l3 training data into {outpath}")
    
    # outpath = os.path.join(args.data_dir, "train_graph_l4.json")
    # with open(outpath, 'w') as f:
    #     json.dump(dataset[l1+l2+l3:], f, indent = 4)
    # print(f"successfully write l4 training data into {outpath}")
        
            