import json
import networkx as nx 
import random
import os 
from argparse import ArgumentParser

# question typeooo
# 基础结构
L1_QA = [
    {"Q": "How many nodes are in the graph?", "A": "A1"},
    {"Q": "How many edges are in the graph?", "A": "A2"},
    {"Q": "How many edges are connected to node {NODE}?", "A": "A3"},
    {"Q": "What is the degree of node {NODE}?", "A": "A4"},
    {"Q": "What is the total degree in the graph?", "A": "A5"},
    {"Q": "What is the highest degree in the graph?", "A": "A6"},
    {"Q": "Which node has the highest degree in the graph?", "A": "A7"},
    {"Q": "What is the in-degree of node {NODE}?", "A": "A8"},
    {"Q": "What is the out-degree of node {NODE}?", "A": "A9"},
]
# 邻接 连通
L2_QA = [
    {"Q": "Is there an edge between node {NODE_1} and node {NODE_2}?","A": "A10"},
    # 1-2: only for undirected graph
    {"Q": "Are node {NODE_1} and node{NODE_2} neighbors?", "A": "A11"},
    {"Q": "Are node {NODE_1} and node {NODE_2} in the same connected component?", "A": "A12"},
    
    # 3-7: the following are for directed graph
    {"Q": "Are node {NODE_1} and node {NODE_2} in the same weakly connected component?", "A": "A13"},
    {"Q": "Are node {NODE_1} and node {NODE_2} in the same strongly connected component?", "A": "A14"},
    {"Q": "Is there a directed edge from node {NODE_1} to node {NODE_2}?", "A": "A15"},
    {"Q": "Is there a incoming edge to node {NODE_2} from node {NODE_1}?", "A": "A15"},
    {"Q": "Does node {NODE_1} point to node {NODE_2}?", "A": "A15"},
]
# 路径推理
L3_QA = [
    {"Q": "Is there a cycle in the graph?", "A": "A16"},
    {"Q":"Is there a path from {NODE_1} to {NODE_2}?", "A": "A17"},
    {"Q": "What is the length of the shortest path from {NODE_1} to {NODE_2}?", "A": "A18"}
]
# 反事实推理
L4_QA = [
    {"Q": "If the edge between {NODE_1} and {NODE_2} is removed, can {NODE_1} still reach {NODE_3}?", "A": "A19"},
    {"Q": "If node {NODE_1} is removed, how many connected components remain?", "A": "A20"},
    {"Q": "If node {NODE_1} is removed, how many strongly connected components remain?", "A": "A20"},
    {"Q": "If node {NODE_1} is removed, how many weakly connected components remain?", "A": "A20"}
]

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
    return G.degree(node)
def solve_A4(G, node):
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
        degrees = [[n,G.in_degree(n) + G.out_degree(n)] for n in list(G.nodes())]
        node, _ = max(
            degrees, key = lambda x: x[1]
        )
    else:
        node, _ = max(G.degree(), key=lambda x: x[1])
    return node
    
def solve_A8(G, node):
    assert G.is_directed(), "Error: Graph is not directed!!!"
    return G.in_degree(node)

def solve_A9(G, node):
    assert G.is_directed(), "Error: Graph is not directed!!!"
    return G.out_degree(node)

def solve_A10(G, n1, n2):
    return G.has_edge(n1, n2) or G.has_edge(n2, n1)

def solve_A11(G, n1, n2):
    assert not G.is_directed(), "Error: Graph should not be directed!"
    return n2 in G.neighbors(n1)

def solve_A12(G, n1, n2):
    assert not G.is_directed(), "Error: Graph should not be directed!"
    connected = nx.has_path(G, source = n1, target = n2)
    return connected 

def solve_A13(G, n1, n2):
    assert G.is_directed(), "Error: Graph should be directed!"
    connected = any(n1 in comp and n2 in comp
                for comp in nx.weakly_connected_components(G))
    return connected 

def solve_A14(G, n1, n2):
    assert G.is_directed(), "Error: Graph should be directed!"
    connected = any(n1 in comp and n2 in comp
                for comp in nx.strongly_connected_components(G))
    return connected 

def solve_A15(G, n1, n2):
    assert G.is_directed(), "Error: Graph should be directed!"
    return G.has_edge(n1, n2)

def solve_A16(G):
    if not G.is_directed():
        has_cycle = len(list(nx.cycle_basis(G))) > 0
    else:
        has_cycle = len(list(nx.simple_cycles(G))) > 0
    return has_cycle

def solve_A17(G, n1, n2):
    return nx.has_path(G, source = n1, target = n2)

def solve_A18(G, n1, n2):
    try:
        length = nx.shortest_path_length(G, source=n1, target=n2)
    except nx.NetworkXNoPath:
        length = None  # 或者 float('inf')
    return length

def solve_A19(G, n1, n2, n3):
    assert G.has_edge(n1, n2) or G.has_edge(n2, n1), "Error: There is no edge between n1 and n2."
    H = G.copy()
    if G.has_edge(n1, n2):
        H.remove_edge(n1, n2)
    elif G.has_edge(n2, n1):
        H.remove_edge(n2, n1)
    # 判断可达性
    try:
        return nx.has_path(H, source = n1, target = n3)
    except nx.NetworkXNoPath:
        return False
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
    "A12": solve_A12,
    "A13": solve_A13,
    "A14": solve_A14,
    "A15": solve_A15,
    "A16": solve_A16,
    "A17": solve_A17,
    "A18": solve_A18,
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
    answer_func = SOLVER_REGISTRY[answer]
    
    if "NODE" in question:
        node = random.choice(list(G.nodes))
        Q = question.format(NODE= node)
        A = answer_func(G, node)
    else:
        Q = question
        A = answer_func(G)
    
    return Q, str(A)

def gen_qa_l2(G):
    if not G.is_directed():
        qa_list = L2_QA[:2]
    else:
        qa_list = [L2_QA[0]] + L2_QA[3:]
        
    random_pair = random.choice(qa_list)
    question = random_pair["Q"]
    answer = random_pair["A"]
    answer_func = SOLVER_REGISTRY[answer]
    # node1 and node2 in each question
    n1, n2 = random.sample(list(G.nodes), k=2)
    Q = question.format(NODE_1=n1, NODE_2=n2)
    A = answer_func(G, n1, n2)
    return Q, str(A)

def gen_qa_l3(G):
    random_pair = random.choice(L3_QA)
    question = random_pair["Q"]
    answer = random_pair["A"]
    answer_func = SOLVER_REGISTRY[answer]
    if "NODE_1" in question and "NODE_2" in question:
        n1, n2 = random.sample(list(G.nodes), k=2)
        while True:
            if nx.has_path(G, source = n1, target = n2):
                break
            n1, n2 = random.sample(list(G.nodes), k=2)
        Q = question.format(NODE_1=n1, NODE_2=n2)
        A = answer_func(G, n1, n2)
    else:
        Q = question
        A = answer_func(G)
    return Q, str(A)
        
def gen_qa_l4(G):
    if not G.is_directed():
        random_pair = random.choice(L4_QA[:-2])
    else:
        random_pair = random.choice([L4_QA[0]] + L4_QA[2:])
    question = random_pair["Q"]
    answer = random_pair["A"]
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
    return Q, str(A)

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--data_dir", type = str)
    args = parser.parse_args()
    image_dir = os.path.join(args.data_dir, "images")
    info_path = os.path.join(args.data_dir, "graph_map.jsonl")
    data = []
    with open(info_path, 'r') as f:
        for l in f:
            data.append(json.loads(l))
            
    # 每个难度先生成一样数量的问题， 后面可以筛选改变比例
    difficulty_ratio = [1, 1, 1, 1]
    total_num = len(data)
    l1, l2, l3, l4 = [int(each*total_num/sum(difficulty_ratio)) for each in difficulty_ratio]
    print("l1",l1)
    dataset = []
    random.shuffle(data)
    for i in range(total_num):
        each = data[i]
        each_g = construct_graph_from_json(each)
        digit = random.choice([0,1])
        image_path = os.path.join(image_dir, f"{each['graph_id'].split('_')[1].strip()}_{digit}.jpg")
        if i < l1:
            level = "L1"
            Q, A = gen_qa_l1(each_g)
        elif i >= l1 and i < l1+l2:
            level = "L2"
            Q, A = gen_qa_l2(each_g)
        elif i >= l1+l2 and i < l1+l2+l3:
            Q, A = gen_qa_l3(each_g)
            level = "L3"
        else:
            level = "L4"
            Q, A = gen_qa_l4(each_g)
        dataset.append([
            {"difficulty": level},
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
    
    outpath = os.path.join(args.data_dir, "train_graph.json")
    with open(outpath, 'w') as f:
        json.dump(dataset, f, indent = 4)
    print(f"successfully write training data into {outpath}")
    
    outpath = os.path.join(args.data_dir, "train_graph_l1.json")
    with open(outpath, 'w') as f:
        json.dump(dataset[:l1], f, indent = 4)
    print(f"successfully write l1 training data into {outpath}")
    
    outpath = os.path.join(args.data_dir, "train_graph_l2.json")
    with open(outpath, 'w') as f:
        json.dump(dataset[l1:l1+l2], f, indent = 4)
    print(f"successfully write l2 training data into {outpath}")
    
    outpath = os.path.join(args.data_dir, "train_graph_l3.json")
    with open(outpath, 'w') as f:
        json.dump(dataset[l1+l2:l1+l2+l3], f, indent = 4)
    print(f"successfully write l3 training data into {outpath}")
    
    outpath = os.path.join(args.data_dir, "train_graph_l4.json")
    with open(outpath, 'w') as f:
        json.dump(dataset[l1+l2+l3:], f, indent = 4)
    print(f"successfully write l4 training data into {outpath}")
        
            