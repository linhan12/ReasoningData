from graph_to_prompt import *
# from code.ReasoningData.generation.gen_graph_structure import *
from gen_graph_structure import *
import torch 
from diffusers import DiffusionPipeline
import os
from PIL import Image
from tqdm import tqdm
import argparse

negative_prompt_geometric = '''multi-colored objects,
            gradient colors,
            mixed colors,
            wrong color,
            incorrect color assignment,
            color bleeding,
            extra colored shapes,
            background objects,
            stylized colors,
            artistic color variation
        '''
negative_prompt_real = ''' illustration,
                    digital art,
                    CGI,
                    3D render,
                    cinematic lighting,
                    unreal engine,
                    octane render,
                    studio lighting,
                    concept art,
                    hyper-detailed, 
                    floating objects,
                    levitating objects,
                    physically impossible placement'''
negative_prompt_geometric_mul = '''objects at different heights,
                    stacked objects,
                    floating objects,
                    3D depth,
                    perspective view,
                    overlapping,
                    occlusion,
                    cropped objects,
                    partial objects'''
negative_prompt_geometric_mul = r"""
top-down, overhead, bird's-eye view, orthographic, isometric, flat lay,
camera perpendicular, no perspective,

side view, profile view, back view,

extreme perspective, fisheye, ultra wide-angle,low angle, worm's-eye view,
wide-angle lens, fisheye, panoramic distortion,

depth of field, bokeh, blur,

overlapping, occlusion, stacked, floating, objects at different heights,
cropped, partial, out of frame,

too dark, harsh shadow, long shadow,
heavy ambient occlusion, strong vignette,

reflection, mirror, glossy, metallic,

extra objects, additional shapes, pedestal, tray, base plate, frame, border,
text, numbers, watermark, logo
"""
aspect_ratios = {
    "1:1": (1328, 1328),
    "16:9": (1664, 928),
    "9:16": (928, 1664),
    "4:3": (1472, 1104),
    "3:4": (1104, 1472),
    "3:2": (1584, 1056),
    "2:3": (1056, 1584),
}
        
def split_list(lst, rank, world_size):
    return lst[rank::world_size]

def get_slurm_info():
    rank = int(os.environ.get("SLURM_PROCID", 0))
    world_size = int(os.environ.get("SLURM_NTASKS", 1))
    local_rank = int(os.environ.get("SLURM_LOCALID", rank))
    return rank, local_rank, world_size

def generate_image(prompt, save_path, seed, steps=80, scale=7, negative_prompt = negative_prompt_geometric):
    width, height = aspect_ratios["16:9"]
    image = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        width=width,
        height=height,
        num_inference_steps=steps,
        true_cfg_scale=scale,
        generator=torch.Generator(device="cuda").manual_seed(seed)
    ).images[0]
    image.save(save_path)

    
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=str, default="geometric")
    args = parser.parse_args()
    
    rank, local_rank, world_size = get_slurm_info()
    print(f"rank:{rank}, local_rank{local_rank}, world_size:{world_size}")
    model_name = "/mnt/petrelfs/linhan/models/Qwen-Image"
    # Load the pipeline
    if torch.cuda.is_available():
        torch_dtype = torch.bfloat16
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
    else:
        torch_dtype = torch.float32
        device = "cpu"
    print("before loading")
    pipe = DiffusionPipeline.from_pretrained(model_name, torch_dtype=torch_dtype)
    pipe = pipe.to(device)
    print("load done")
    
    # sce = "real"
    sce = "geometric_multiply"
    sce = args.scene
    task = "Counting"
    print(f"============task: {task}, scene: {sce}============")
    if sce == "geometric_multiply":
        save_dir = f"/mnt/petrelfs/linhan/datasets/SelfGen_{task}/{sce}_orthographic_v2/rank{rank}"
    else:
        save_dir = f"/mnt/petrelfs/linhan/datasets/SelfGen_{task}/{sce}/rank{rank}"
    if sce=="geometric":
        save_dir = f"/mnt/petrelfs/linhan/datasets/SelfGen/rank{rank}"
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
    total_num = 1000
    target_num = int(total_num//world_size)
    for i in tqdm(range(target_num)):
        if i < max_existed_index:
            continue
        
        print(f"rank:{rank}")
        
        # graph = generate_graph(scene = sce)
        
        graph_id = f"{rank}_{i}"
       
    
        while True:
            if sce == "geometric_multiply":
                row_num = random.randint(3, 10)
                col_num = random.randint(3, 10)
                graph = generate_graph(scene = sce, nr = row_num, nc = col_num)
                if row_num < col_num:
                    field_ratio = "2:3"
                else:
                    field_ratio = "3:2"
            else:
                graph = generate_graph(scene = sce)
                field_ratio = "16:9"
            nodes_num = len(graph.nodes.keys())
            if nodes_num == 1:
                edges_num = 0
            else:
                edges_num = len(graph.edges)
            
            if edges_num <= 30 and nodes_num <= 50 and nodes_num > 1:
                break
        graph_info = graph.to_dict()
        print(f"generate graph: {nodes_num} nodes, {edges_num} edges,")
        if sce == "geometric":
            prompt = graph_to_text(graph)
            prompt_concise = graph_to_text_concise(graph)
            record = {"graph_id": graph_id, "prompt": prompt, "concise_prompt": prompt_concise, "image_path": [], "concise_image_path":[]}
            neg_prompt = negative_prompt_geometric
        elif sce == "real":
            prompt = graph_to_text_real_scene(graph)
            prompt_concise = None
            neg_prompt = negative_prompt_real
            record = {"graph_id": graph_id, "prompt": prompt, "image_path": []}
        elif sce == "geometric_multiply":
            prompt = None
            prompt_concise = graph_to_text_geomul_concise(graph, nr=row_num, nc = col_num)
            record = {"graph_id": graph_id, "concise_prompt": prompt_concise,"concise_image_path":[]}
            neg_prompt = negative_prompt_geometric_mul
            graph_info["num_row"] = row_num
            graph_info["num_col"] = col_num
        
        
        
        graph_map_path = os.path.join(save_dir, "graph_map.jsonl")
        with open(graph_map_path, 'a')as f:
            item = {
                "graph_id": graph_id,
                "graph_info": graph_info
            }
            json_line = json.dumps(item, ensure_ascii=False)
            f.write(json_line+"\n")
            
        seed = 1234 + i
        if sce == "geometric_multiply":
            step = 60
            scale = 10
        else:
            step = 70
            scale = 6.5
        for j in range(2):
            seed += j
            # generate twice for each prompt
            image_path = os.path.join(save_dir, "images", f"{i}_{j}.jpg")
            concise_image_path = os.path.join(save_dir, "images", f"{i}_{j}_concise.jpg")
            if prompt is not None:
                generate_image(prompt, save_path=image_path, seed=seed, negative_prompt=neg_prompt)
                record["image_path"].append(image_path)
            if prompt_concise is not None:
                if j == 0:
                    generate_image(prompt_concise, save_path=concise_image_path, seed=seed, steps = step, scale = scale, negative_prompt=neg_prompt)
                else:
                    generate_image(prompt_concise, save_path=concise_image_path, seed=seed, negative_prompt=neg_prompt)
                record["concise_image_path"].append(concise_image_path)
        
        record_path = os.path.join(save_dir, "graph_record.jsonl")
        with open(record_path, 'a')as f:
            json_line = json.dumps(record, ensure_ascii=False)
            f.write(json_line+"\n")
        
        
        
    