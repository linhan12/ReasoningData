import json
import networkx as nx 
from gen_graph_question import solve_A7, solve_A11_2, solve_A18_2

def construct_graph_from_json(graph_info: dict):
    
    nodes = list(graph_info["graph_info"]["nodes"].keys())
    edges = [(each["source"], each["target"]) for each in graph_info["graph_info"]["edges"]]
    G = nx.DiGraph() if "direct" in graph_info["graph_info"]["edges"][0]["relation"] else nx.Graph()
    G.add_nodes_from(nodes)
    G.add_edges_from(edges)
    return G

if __name__ == "__main__":
    info_path = "/mnt/petrelfs/linhan/datasets/NativeAble_Graph/graph_diagram/rank0/graph_map_plus_diff.jsonl"
    qa_path = "/mnt/petrelfs/linhan/datasets/NativeAble_Graph/graph_diagram/rank0/train_graph_0421.json"
    info_data = []
    with open(info_path, 'r') as f:
        for l in f:
            line = json.loads(l)
            info_data.append(line)
    qa_list = json.load(open(qa_path))
    for each in qa_list:
        image = each[2]["content"][0]["image"]
        question = each[2]["content"][1]["text"]
        answer = each[3]["content"][0]["text"]
        if "Which node has the highest degree in the graph?" in question:
            img_id = int(image.split("/")[-1].split("_")[0])
            info = info_data[img_id]
            graph = construct_graph_from_json(info)
            each[3]["content"][0]["text"] = solve_A7(graph)
        elif "What is the shortest path from" in question:
            import re
            m = re.search(r'from\s+([A-Z])\s+to\s+([A-Z])\b', question)
            if m:
                src, dst = m.group(1), m.group(2)
                # print(src, dst)   # C D
            img_id = int(image.split("/")[-1].split("_")[0])
            info = info_data[img_id]
            graph = construct_graph_from_json(info)
            each[3]["content"][0]["text"] = solve_A18_2(graph, src, dst)
        elif "What are the neighbors of node" in question:
            node = question.split("?")[0].split("node")[-1].strip()
            img_id = int(image.split("/")[-1].split("_")[0])
            info = info_data[img_id]
            graph = construct_graph_from_json(info)
            each[3]["content"][0]["text"] = solve_A11_2(graph, node)
        elif "Which nodes are the neighbors of node" in question:
            node = question.split("?")[0].split("node")[-1].strip()
            img_id = int(image.split("/")[-1].split("_")[0])
            info = info_data[img_id]
            graph = construct_graph_from_json(info)
            each[3]["content"][0]["text"] = solve_A11_2(graph, node)
        elif "the length of the smallest cycle" in question:
            if answer == "No cycle.":
                each[3]["content"][0]["text"] = "0"
        elif "neighbors?" in question:
            question = each[2]["content"][1]["text"]
            node2 = question.split(" ")[-2]
            node2_sep = node2[-1]
            each[2]["content"][1]["text"] = question.replace(node2, f"node {node2_sep}")
            print(each[2]["content"][1]["text"])
    new_path = qa_path.replace(".json", "_0422_v2.json")
    with open(new_path, 'w') as f:
        json.dump(qa_list, f, indent=4)
    print(f"done")
    