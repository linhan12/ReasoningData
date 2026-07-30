from graph_to_prompt import *
from gen_graph_structure import generate_graph
from draw_graph_diagram import *
from PIL import Image
from tqdm import tqdm
import argparse
import torch
import os


        
def split_list(lst, rank, world_size):
    return lst[rank::world_size]

def get_slurm_info():
    rank = int(os.environ.get("SLURM_PROCID", 0))
    world_size = int(os.environ.get("SLURM_NTASKS", 1))
    local_rank = int(os.environ.get("SLURM_LOCALID", rank))
    return rank, local_rank, world_size

def generate_image(nodes, edges, pos_idx, graph_type, save_path, seed):
    
    if graph_type == "directed":
        G = nx.DiGraph()
    else:
        G = nx.Graph()
    G.add_nodes_from(nodes)
    G.add_edges_from(edges)
    
    gen = GraphImageGenerator(seed = seed)
    image, meta = gen.generate(G, pos_idx, graph_type)
    if meta is not None:
        overlap_info = {
            "pos_idx": pos_idx,
            "score": meta["score"],
            "overlap": meta["overlap"],
            "edge_overlap": meta["edge_overlap"],
            "point_edge_overlap": meta["point_edge_overlap"],
            "point_point_overlap": meta["point_point_overlap"],
            "layout": meta["layout"]
        }
    if image:
        rgb_image = image.convert("RGB")
        overlap = meta["overlap"]
        # 现在可以保存为 JPEG
        save_path = save_path.replace(".jpg", f"_overlap{overlap}.jpg")
        rgb_image.save(save_path)
        return True, overlap_info
    return False, None
        
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=str, default="geometric")
    args = parser.parse_args()
    
    rank, local_rank, world_size = get_slurm_info()
    print(f"rank:{rank}, local_rank{local_rank}, world_size:{world_size}")
    # sce = "real"
    sce = args.scene
    task = "Graph"
    print(f"============task: {task}, scene: {sce}============")
    save_dir = f"/mnt/petrelfs/linhan/datasets/SelfGen_{task}/{sce}/rank{rank}"
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(f"{save_dir}/images", exist_ok=True)
    # generate for geometric scene:
    # generate 800 images in each rank
    max_existed_index = 0
     
    
    if os.path.exists(f"{save_dir}/images"):
        existed_files = os.listdir(f"{save_dir}/images")
        existed_files_index = [int(each.split("_")[0]) for each in existed_files]
        existed_files_index = sorted(existed_files_index)
        if len(existed_files_index) > 0:
            # max_existed_index = existed_files_index[-1]
            max_existed_index = max(existed_files_index)
    print(f"rank{local_rank}_max_existed_index:{max_existed_index}")
    total_num = 4000
    target_num = int(total_num//world_size)
    for i in tqdm(range(target_num)):
        # if i < max_existed_index:
        #     continue
        
        print(f"rank:{rank}, i:{i}")
        
        graph = generate_graph(scene = sce)
        
        graph_id = f"{rank}_{i}"
       
    
        while True:
            graph = generate_graph(scene = sce)
            
            nodes_num = len(graph.nodes.keys())
            if nodes_num == 1:
                edges_num = 0
            else:
                edges_num = len(graph.edges)
            if sce == "graph_diagram":
                # if edges_num >=3 and edges_num <= 30 and nodes_num <= 26 and nodes_num > 5:
                if edges_num >=2 and edges_num <= 20 and nodes_num <= 20 and nodes_num >= 3:
                    break
            else:
                if edges_num <= 30 and nodes_num <= 50 and nodes_num > 1:
                    break
                
        print(f"generate graph: {nodes_num} nodes, {edges_num} edges,")
        
        graph_info = graph.to_dict()
        
        
        
            
        seed = 1234 + i
        nodes = list(graph.nodes.keys())
        
        edges = [(each.source, each.target)for each in graph.edges]
        graph_type = "directed" if "directly" in graph.edges[0].relation else "undirected"
        overlap_info = []
        for j in range(7):
            seed += j
            random.shuffle(nodes)
            # generate twice for each prompt
            image_path = os.path.join(save_dir, "images", f"{i}_{j}.jpg")
            _, overlap = generate_image(nodes, edges, j, graph_type, save_path=image_path, seed=seed)
            overlap_info.append(overlap)
        graph_map_path = os.path.join(save_dir, "graph_map.jsonl")
        with open(graph_map_path, 'a')as f:
            item = {
                "graph_id": graph_id,
                "graph_info": graph_info,
                "overlap": overlap_info,
            }
            json_line = json.dumps(item, ensure_ascii=False)
            f.write(json_line+"\n")
            
        
        
        
    