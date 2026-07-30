from transformers import AutoModelForImageTextToText, AutoProcessor
import torch
import argparse
import os
import json
from tqdm import tqdm
import re 
print(torch.cuda.is_available())
print(torch.__version__)
# default: Load the model on the available device(s)
# model = AutoModelForImageTextToText.from_pretrained(
#     "/mnt/petrelfs/linhan/models/Qwen3-VL-2B-Instruct", dtype="auto", device_map="auto"
# )
# processor = AutoProcessor.from_pretrained("/mnt/petrelfs/linhan/models/Qwen3-VL-2B-Instruct")
#  attn_implementation="flash_attention_2",
model_path = "/mnt/petrelfs/linhan/models/Qwen3-VL-32B-Thinking"
model = AutoModelForImageTextToText.from_pretrained(
   model_path , dtype=torch.bfloat16, attn_implementation="flash_attention_2", device_map="auto"
)
processor = AutoProcessor.from_pretrained(model_path)

# We recommend enabling flash_attention_2 for better acceleration and memory saving, especially in multi-image and video scenarios.
# model = AutoModelForImageTextToText.from_pretrained(
#     "Qwen/Qwen3-VL-235B-A22B-Instruct",
#     dtype=torch.bfloat16,
#     attn_implementation="flash_attention_2",
#     device_map="auto",
# )

def model_response(messages, max_tokens=2048):
    
# Preparation for inference
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    )
    inputs = inputs.to(model.device)

    # Inference: Generation of the output
    generated_ids = model.generate(**inputs, max_new_tokens=max_tokens)
    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    return output_text

def check_floating_existing(image_path):
    messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "image", 
                "image": image_path,
            },
            {"type": "text", "text": "Are there any objects floating in the air in the picture?"}
        ]
    }
    ]
    response = model_response(messages)[0]
    if "<think>" in response:
        response = response.split("<think>")[-1].strip()
    if "yes" in response.lower():
        return True
    else:
        return False

def get_slurm_info():
    rank = int(os.environ.get("SLURM_PROCID", 0))
    world_size = int(os.environ.get("SLURM_NTASKS", 1))
    local_rank = int(os.environ.get("SLURM_LOCALID", rank))
    return rank, local_rank, world_size

def write_to_jsonl(path, cont):
    with open(path, 'a') as f:
        f.write(json.dumps(cont, ensure_ascii=False))
        f.write("\n")
        
def compare_two_image(img1, img2, prompt):
    messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "image", 
                "image": img1,
            },
            {
                "type": "image", 
                "image": img2,
            },
            {"type": "text", "text": f"Which image matches this prompt? Image1, Image2 or None(neither image matches the prompt)? Prompt:{prompt}\nAftering thinking, put your final answer between <answer> and </answer>."}
        ]
    }
    ]
    response = model_response(messages)[0]
    response = response.lower()
    if "<think>" in response:
        response = response.split("<think>")[-1].strip()
    if "<answer>" in response and "</answer>" in response:
        response = response.split("<answer>")[-1].strip().split("</answer>")[0].strip()
    else:
        if response == "image1":
            return 0
        elif response == "image2":
            return 1
        print(f"Error in compare1: {response}")
        return None
    
    if "none" in response:
        print("both are bad")
        return None
    elif "image1" in response:
        print("image 1 is good")
        return 0
    elif "image2" in response:
        print("image 2 is good")
        return 1
    else:
        print(f"Error in compare2: {response}")
        return None
    
def better_to_count(img1, img2):
    messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "image", 
                "image": img1,
            },
            {
                "type": "image", 
                "image": img2,
            },
            {
                "type": "text",
                "text": """
                You are given two images. Choose the image that is more suitable for a visual counting task that is
                (1) still correctly countable by you, and
                (2) as difficult as possible for counting.
                
                Selection criteria:
                - The image must allow you to determine the exact number of objects with high confidence.
                - Prefer images that are close to your counting limit but still unambiguous.
                - Prefer higher object density, tighter spacing, partial occlusion, or overlapping objects,
                  as long as the count remains correct.
                - Prefer uniform object appearance that increases confusion between instances.
                - If only one image meets the above criteria, choose that one.
                - If neither image can be confidently and correctly counted by you, choose None.
                
                Output ONLY the final answer between <answer> and </answer>.
                Do NOT include any explanation, reasoning, or extra text.
                
                Choices: Image1, Image2, None.
                """
            }
            # {"type": "text", "text": """
            #         Which image is more suitable for counting task?                
            #         Output ONLY the final answer between <answer> and </answer>.
            #         Do not include any explanation or reasoning.
                    
            #         Choices: Image1, Image2, None.
            #     """}
        ]
    }
    ]
    response = model_response(messages)[0]
    if "</think>" in response:
        response = response.split("</think>")[-1].strip()
    if "<answer>" in response and "</answer>" in response:
        response = response.split("<answer>")[-1].strip().split("</answer>")[0].strip()
    else:
        print(f"no <answer>")
        return None, None
    response = response.lower()
    if "image1" in response:
        print("image 1 is good")
        return img1,0
    elif "image2" in response:
        print("image 2 is good")
        return img2,1
    else:
        print(f"Error in better_to_count: {response}")
        return None, None
 
def get_count_prompt(image, prompt):
    messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "image", 
                "image": image,
            },
            {"type": "text", "text": f"""
                    Rewrite the description with accurate object counts.
                    The reasoning content MUST be enclosed in a <think>...</think> block,
                    and the block MUST end with </think>.
                    
                    After </think>, output ONLY the rewritten description between <answer> and </answer>.
                    
                    Description requirement:
                    - Keep the EXACT same format and wording.
                    - Change ONLY the incorrect count numbers.
                    - Do not add or remove any sentences.

                    Original description:
                    {prompt}

                    
                """}
        ]
    }
    ]
    response = model_response(messages, max_tokens = 4096)[0]
    if "</think>" in response:
        response = response.split("</think>")[-1].strip()
    else:
        print("no </think>")
    if "<answer>" in response and "</answer>" in response:
        response = response.split("<answer>")[-1].strip().split("</answer>")[0].strip()
        print("success!")
    else:
        print(f"no <answer>")
        return None
    return response

def get_count_spec(node_dict):
    count_spec_dict = {}
    for value in node_dict.values():
        category, color = value["category"], value["color"]
        filter_key = ("category", category, "color", color)
        if filter_key not in count_spec_dict:
            count_spec_dict[filter_key] = {
                "target_filter": {"color": color, "category": category},
                "count": 1
            }
        else:
            count_spec_dict[filter_key]["count"] += 1
    count_specs = []
    for count in count_spec_dict.values():
        count_specs.append(count)
    return count_specs
def count_to_text(count_spec):
    if not count_spec:
        return None
    conditions = []
    # if count_spec.target_filter["color"]:
    #     conditions.append(f"the color is {count_spec.target_filter['color']}")
    # if count_spec.target_filter["category"]:
    #     conditions.append(f"the category is {count_spec.target_filter['category']}")
    if count_spec['target_filter']['color'] is None or 'natural' in count_spec['target_filter']['color']:
        conditions = count_spec['target_filter']['category']
    else:
        conditions = f"{count_spec['target_filter']['color']} {count_spec['target_filter']['category']}".strip()

    return (
        f"- There are exactly {count_spec['count']} {conditions}."
    )
def render_inventory(nodes):
    from collections import Counter
    counter = Counter(n["category"] for n in nodes.values())
    parts = [f"{v} {k}s" if v > 1 else f"{v} {k}" for k, v in counter.items()]
    return f"The scene contains {len(nodes)} objects:" + ", ".join(parts) + "."

def render_scene(scene) -> str:
    if scene is None:
        return ""
    if scene["type"] == "real":
        subtype_map = {
            "indoor": "indoor environment",
            "desk": "desk scene",
            "supermarket": "supermarket interior",
            "street": "street scene",
            "industry": "industrial environment",
        }
        if scene["subtype"]:
            subtype = scene['subtype'].replace("_", " ") if "_" in scene['subtype'] else scene['subtype']
            return f"- A realistic {subtype} scene."
        else:
            return "- A realistic scene."

    elif scene["type"] == "geometric":
        subtype_map = {
            "simple_shapes": "simple geometric shapes",
            "mixed_shapes": "mixed geometric shapes",
            # "structured_layout": "a structured geometric layout",
        }
        if scene["subtype"]:
            return f"- A geometric scene with {subtype_map[scene['subtype']]}."
        else:
            return "- A geometric scene."
    elif scene["type"] == "graph_diagram":
        return ""
    else:
        raise ValueError(f"Unknown scene type: {scene['type']}")
def render_view(view):
    if view is None:
        return ""
    if view["distance"] is None and view["angle"] is None:
        return ""
    distance_map = {
        "far": "distant",
        "medium": "medium-distance",
        "close": "close-up",
    }

    angle_map = {
        "front": "front view",
        "side": "side view",
        "top": "top-down view",
        "bird-eye": "bird's-eye view",
    }

    return f"- Rendered from a {distance_map[view['distance']]} {angle_map[view['angle']]}."

def global_to_text(global_spec):
    # GlobalSpec → Scene + View
    scene = global_spec["scene"]
    view = global_spec['view']
    scene_text = render_scene(scene)
    view_text = render_view(view)
    text = [scene_text, view_text]
    text = [each for each in text if each]
    return text
def occlusion_to_text(o):
    if o is None:
        return None
    parts = []
    parts.append(f"{o['degree']}ly occluded")

def flip_to_text(f):
    if f is None:
        return None
    return f"{f['type']}ly flipped"

def deformation_to_text(d):
    # return example: slightly bent; moderately folded; severely twisted; rolled
    if d is None:
        return None
    if d["degree"]:
        return f"{d['degree']}ly {d['type']}"
    return d['type']

def transformation_to_text(t) -> str:
    # [scale] → [deformation] → object → [rotation] → [flip]
    # example: a small, slightly bent cube, rotated by 45 degrees and horizontally flipped
    text = """"""
    flip = flip_to_text(t["flip"])
    if flip:
        text += f"""- Flip: {flip}\n"""
    
        
    deformation = deformation_to_text(t["deformation"])
    if deformation:
        text += f"""- Deformation: {deformation}\n"""
        
    return text

def node_to_text(node, followed = []):
    # NodeSpec → Object descriptions（object-level）
    parts = []
    
    
    # 0. predicate
    if followed:
        predicate = "are"
        node_id = node["node_id"] + ', ' + ', '.join(followed)
    else:
        node_id = node["node_id"]
        predicate = "is a"
        
    # 1. occlurion
    occlusion = ""
    if node["occlusion"] is not None:
        occlusion = occlusion_to_text(node["occlusion"])
    
    # 2. transformation
    # pre = ''
    # post = ''
    trans = ''
    if node["transformation"] is not None:
        trans = transformation_to_text(node["transformation"])
    # 3. object identity
    obj = ''
    if node["color"]:
        obj += node["color"] + ' '
    obj += node["category"]
        
    if not node_id.startswith("obj"):
        node_id = f"Node {node_id}"
    # 4. merge occlusion
    if occlusion:
        obj = f"{node_id} {predicate} {occlusion} {obj}."
    else:
        obj = f"{node_id} {predicate} {obj}."
    # node.description = obj
    obj_desc = f'''
{node_id}:
- Category: {node['category']}
- Color: {node['color']}'''
    if trans:
        obj_desc = f'''
{obj_desc}
{trans}'''
    if occlusion:
        obj_desc = f'''
{obj_desc}
- Occlusion: {occlusion}'''
    return obj_desc.strip()

if __name__ ==  "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", type=str, default = None)
    parser.add_argument("--nid", type=int, default = 0)
    parser.add_argument("--scene", type=str, default = "real")
    args = parser.parse_args()
    
    dataset_dir = args.dataset_dir
    rank, local_rank, world_size = get_slurm_info()
    rank = args.nid
    local_rank = args.nid
    print(f"rank:{rank}, local_rank{local_rank}, world_size:{world_size}")
    
    rank_image_dir = os.path.join(dataset_dir, f"rank{rank}", "images")
    graph_map_path = os.path.join(dataset_dir, f"rank{rank}","graph_map.jsonl")
    record_path = os.path.join(dataset_dir, f"rank{rank}","graph_record.jsonl")
    graph_map = []
    with open(graph_map_path, 'r') as f:
        for l in f:
            graph_map.append(json.loads(l))
    graph_record = []
    if os.path.exists(record_path):
        with open(record_path, 'r') as f:
            for l in f:
                graph_record.append(json.loads(l))
    print(f"rank:{rank}, rank_image_dir:{rank_image_dir}")
    file_list = os.listdir(rank_image_dir)
    new_graph_map_path = graph_map_path.replace('.jsonl', '_checked.jsonl')
    existed = []
    with open(new_graph_map_path) as f:
        for l in f:
            existed.append(json.loads(l))
    max_existed = max([int(e["graph_id"].split("_")[-1].strip()) for e in existed])
    print(f"new_graph_map_path:{new_graph_map_path}")
    print(f"max exited:{max_existed}")
    # for file in tqdm(file_list):
    for each in tqdm(graph_map):
        image_id = each["graph_id"]
        idx = int(image_id.split("_")[1])
        print(f"====================== rank{rank}, id{idx} ======================")
        feasible = []
        if idx <= max_existed:
            continue
        for j in range(2):
            if args.scene == "geometric":
                image_path = os.path.join(rank_image_dir, f"{idx}_{j}_concise.jpg")
            else:
                image_path = os.path.join(rank_image_dir, f"{idx}_{j}.jpg")
            if not os.path.exists(image_path):
                feasible = []
                break
            assert os.path.exists(image_path), f"Error: inexisted image path:{image_path}"
            is_float = check_floating_existing(image_path)
            if is_float:
                print(f"delete this image {image_path}")
                os.remove(image_path)
            else:
                feasible.append(image_path)
        if len(feasible) == 1:
            print("keep the single unfloating one")
            new_path = os.path.join(os.path.dirname(feasible[0]),f"{idx}.jpg")
            os.rename(feasible[0], new_path)
            write_to_jsonl(new_graph_map_path, each)
        elif len(feasible) == 2:
            print(f"neither floating, now we compare which is more matched with the prompt ")
            if graph_record:
                prompt = graph_record[idx]["prompt"]
                prompt_seg = prompt.split("\n\n\n")
                used = []
                for seg in prompt_seg:
                    if "Scene Descriptions" in seg:
                        used.append(seg.strip())
                    elif "Counting Constraints" in seg:
                        used.append(seg.strip())
                    elif "Object Specification" in seg:
                        used.append(seg.strip())
                prompt = "\n\n\n".join(used)
            else:
                prompt = []
                nodes = graph_map[idx]["graph_info"]["nodes"]
                counting = graph_map[idx]["graph_info"]["count_spec"]
                scene = graph_map[idx]["graph_info"]["global_spec"]
                prompt.append("Scene Descriptions:")
                prompt += (global_to_text(scene))
                prompt.append("\n")
                prompt.append("Counting Constraints")
                prompt.append(render_inventory(nodes))
                count_text = [count_to_text(each_count) for each_count in counting]
                if count_text:
                    prompt += count_text
                prompt.append("\n")
                prompt.append("Object Specification:")
                for node in nodes.values():
                    prompt.append(node_to_text(node))
                prompt.append("\n")
                prompt = "\n".join(prompt)
                
            
            out = compare_two_image(feasible[0], feasible[1], prompt)
            if out is not None:
                # out = 0 or 1 最终选择的那个
                print(f"we directly find the matched image")
                new_path = os.path.join(os.path.dirname(feasible[out]),f"{idx}.jpg")
                os.rename(feasible[out], new_path)
                # os.remove(feasible[1-out])
                write_to_jsonl(new_graph_map_path, each)
                print("keep the single unfloating one")
                better = None
            else:
                # better = better_to_count(feasible[0], feasible[1])
                # update_prompt = get_count_prompt(better, prompt)
                # os.remove(feasible[0])
                # os.remove(feasible[1])
                print(f"neither floating, now we compare which is more matched with the prompt ")
               
                better, better_idx = better_to_count(feasible[0], feasible[1])
            
                if better is None:
                    print("neither images are good for count, skip")
                    continue
                # update_prompt = get_count_prompt(better, prompt)
                max_retries = 3
                i = 0
                update_prompt = None
                while i < max_retries:
                    print(f"try {i}")
                    update_prompt = get_count_prompt(better, prompt)
                    if update_prompt is not None:
                        print("update prompt succeed")
                        break
                    i += 1
                    print("update prompt fail")
                
                if update_prompt is not None:
                    if "Object Specification" in update_prompt:
                        print(f"format correct")
                        obj_spec = update_prompt.split("Object Specification:")[-1].strip()
                        obj_list = obj_spec.split("obj_")
                        
                        obj_dict = dict()
                        for desc in obj_list:
                            if not desc:
                                continue
                            try:
                                key, value = desc.split(":\n", 1)
                            except Exception as e:
                                print(f"exception:{e}. Description: {desc}")
                            obj_dict[f"obj_{key.strip()}"] = value.strip()
                        
                        node_dict = {}
                        for obj, text in obj_dict.items():
                            match = re.search(r'Category:\s*(\w+).*Color:\s*(\w+)', text, re.DOTALL)
                            if match:
                                category = match.group(1)
                                color = match.group(2)
                                print(f"Category: {category}, Color: {color}")
                                node_dict[obj] = {
                                    "node_id": obj,
                                    "category": category,
                                    "color": color,
                                    "transformation": "null", 
                                    "occlusion": "null", 
                                    "others": "null"
                                }
                        target_filter = get_count_spec(node_dict)
                        
                        each["graph_info"]["nodes"] = node_dict
                        each["graph_info"]["count_spec"] = target_filter
                        
                        each["graph_info"].pop("edges")
                        each["graph_info"].pop("groups")
                        write_to_jsonl(new_graph_map_path, each)
                        
                        # os.remove(feasible[1-better_idx])
                        new_path = os.path.join(os.path.dirname(better),f"{idx}.jpg")
                        os.rename(better, new_path)
                    else:
                        print(f"format error")
    print("end!!!!!!!")