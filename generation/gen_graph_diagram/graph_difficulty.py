import os
import json 
import argparse


# add graph difficulty into the graph_map.jsonl and results in a new graph_map path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph_map_path", type=str, default = None)
    args = parser.parse_args()
    graph_map_path = args.graph_map_path
    new_graph_map = graph_map_path.replace(".jsonl", "_plus_diff.jsonl")
    with open(graph_map_path, 'r') as f:
        for l in f:
            line = json.loads(l)
            N = len(line["graph_info"]["nodes"])
            E = len(line["graph_info"]["edges"])
            if "directly" in line["graph_info"]["edges"][0]["relation"]:
                # direct graph
                density = E / (N * (N - 1)) if N > 1 else 0      
            else:
                density = 2 * E / (N * (N - 1)) if N > 1 else 0    
            max_N = 20
            node_score = min(1.0, N/max_N)
            GraphDifficulty = min(1.0, 0.65 * node_score + 0.35 * density)
            print(f"N:{N}, E:{E}, graphdifficulty:{GraphDifficulty}")
            line["graph_difficulty"] = GraphDifficulty
            with open(new_graph_map, 'a') as fw:
                fw.write(json.dumps(line, ensure_ascii=False))
                fw.write("\n")
                fw.close()
    