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
            {"type": "text", "text": f"Which image matches this prompt? Image1, Image2 or None(neither image matches the prompt)? Carefully check the Shape Specification part in the prompt. Prompt:{prompt}\nAftering thinking, put your final answer between <answer> and </answer>."}
        ]
    }
    ]
    if len(prompt) > 1000:
        response = model_response(messages, max_tokens=4096)[0]
    else:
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
            #         Which image is more suitable for counting task? If both are countable, choose the image that are more densely packed to make counting harder.               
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
        print(f"no <answer>:{response}")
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
 
def get_count_prompt(image, obj_desc):
    messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "image", 
                "image": image,
            },
            {
                "type": "text",
                "text": f"""
                    Determine the grid layout of the identical {obj_desc} in the image.

                    The objects form a regular grid under a perspective (angled) view.
                    Identify the number of rows and the number of columns.
                    
                    Output ONLY the result in the format:
                    <answer>rows x columns</answer>
                    
                    Do NOT include any explanation, reasoning, or extra text.
                """
            }
            # {"type": "text", "text": f"""
            #         Rewrite the description with accurate object counts. Ensure the correct Layout Description.
            #         The reasoning content MUST be enclosed in a <think>...</think> block,
            #         and the block MUST end with </think>.
                    
            #         After </think>, output ONLY the rewritten description between <answer> and </answer>.
                    
            #         Description requirement:
            #         - Keep the EXACT same format and wording.
            #         - Change ONLY the incorrect count numbers.
            #         - Do not add or remove any sentences.

            #         Original description:
            #         {prompt}

                    
            #     """}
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
    if os.path.exists(new_graph_map_path):
        with open(new_graph_map_path) as f:
            for l in f:
                existed.append(json.loads(l))
                
        max_existed = max([int(e["graph_id"].split("_")[-1].strip()) for e in existed])
    else:
        max_existed = -1
    print(f"new_graph_map_path:{new_graph_map_path}")
    print(f"max existed:{max_existed}")
    # for file in tqdm(file_list):
    for each in tqdm(graph_map):
        image_id = each["graph_id"]
        idx = int(image_id.split("_")[1])
        print(f"====================== rank{rank}, id{idx} ======================")
        feasible = []
        if idx <= max_existed:
            continue
        for j in range(2):
            if args.scene == "geometric" or args.scene == "geometric_multiply":
                image_path = os.path.join(rank_image_dir, f"{idx}_{j}_concise.jpg")
            else:
                image_path = os.path.join(rank_image_dir, f"{idx}_{j}.jpg")
            if not os.path.exists(image_path):
                feasible = []
                break
            assert os.path.exists(image_path), f"Error: inexisted image path:{image_path}"
            
            feasible.append(image_path)
        if len(feasible) < 2:
            continue
        elif len(feasible) == 2:
            prompt = graph_record[idx]["concise_prompt"]
            # prompt_seg = prompt.split("\n\n\n")
            # used = []
            # for seg in prompt_seg:
            #     if "Counting Constraints" in seg:
            #         used.append(seg.strip())
            #     elif "Object Requirements" in seg:
            #         used.append(seg.strip())
            #     elif "Shape Specification" in seg:
            #         used.append(seg.strip())
            #     elif "Layout Description" in seg:
            #         used.append(seg.strip())
            # prompt = "\n\n\n".join(used)
        
            
            out = compare_two_image(feasible[0], feasible[1], prompt)
            if out is not None:
                # out = 0 or 1 最终选择的那个
                print(f"we directly find the matched image")
                new_path = os.path.join(os.path.dirname(feasible[out]),f"{idx}.jpg")
                os.rename(feasible[out], new_path)
                if "num_row" not in each["graph_info"] and "num_col" not in each["graph_info"]:
                    match_row_col = re.search(r"the\sgrid\smust\sremain\sclearly\s(\w+)\srows\s×\s(\w+)\scolumns", prompt, re.DOTALL)
                    if match_row_col is not None:
                        prompt_row = match_row_col.group(1)
                        prompt_col = match_row_col.group(2)
                        each["graph_info"]["num_row"] = prompt_row
                        each["graph_info"]["num_col"] = prompt_col
                    else:
                        print(f"Error: incorrect match in row and col: {prompt}")
                # os.remove(feasible[1-out])
                write_to_jsonl(new_graph_map_path, each)
                print("keep the single unfloating one")
                better = None
            else:
                # better = better_to_count(feasible[0], feasible[1])
                # update_prompt = get_count_prompt(better, prompt)
                # os.remove(feasible[0])
                # os.remove(feasible[1])
                print(f"which is better to count")
               
                better, better_idx = better_to_count(feasible[0], feasible[1])
            
                if better is None:
                    print("neither images are good for count, skip")
                    continue
                # update_prompt = get_count_prompt(better, prompt)
                match_content = re.search(r'Exactly\s(\w+)\sidentical\s(\w+)\s(\w+).', prompt, re.DOTALL)
                if match_content is not None:
                    count = match_content.group(1)
                    count = int(count)
                    obj_color = match_content.group(2)
                    obj_category_plural = match_content.group(3)
                max_retries = 3
                i = 0
                update_prompt = None
                while i < max_retries:
                    print(f"try {i}")
                    update_prompt = get_count_prompt(better, obj_color + " " + obj_category_plural)
                    if update_prompt is not None:
                        print("update prompt succeed")
                        break
                    i += 1
                    print("update prompt fail")
                print(f"update_prompt:{update_prompt}")
                if update_prompt is not None:
                   
                        
                        # obj_spec = update_prompt.split("Object Requirements:")[-1].strip()
                        # if "Shape Specification" in obj_spec:
                        #     obj_spec, obj_spec_post = obj_spec.split("Shape Specification:")
                        #     obj_spec = obj_spec.strip()
                        # if "Layout Description:" in obj_spec_post:
                        #     obj_spec_post = obj_spec_post.strip("Layout Description:")[-1].strip()
                            
                    match = re.search(r'(\w+)\s*x\s*(\w+)', update_prompt, re.DOTALL)
                    if match is not None:
                        print(f"format correct")
                        nr = match.group(1)
                        nc = match.group(2)
                        nr = int(nr)
                        nc = int(nc)
                    else:
                        print(f"format error: cannot find layout description in {update_prompt}")
                        nr, nc = None, None
                        continue
                    # assert count == nr * nc, f"count != nr * nc: {count} != {nr}*{nc}"
                    
                    new_count = nr * nc
                    print(f"{new_count} {obj_color} {obj_category_plural} are arranged in {nr} * {nc} layout")
                    
                    node_dict = dict()
                    for i in range(new_count):
                        obj_name = f"obj_{i+1}"
                        node_dict[obj_name] = {
                            "node_id": obj_name,
                            "category": obj_category_plural,
                            "color": obj_color,
                            "transformation": "null", 
                            "occlusion": "null", 
                            "others": "null"
                        }
                    target_filter = get_count_spec(node_dict)
                    
                    each["graph_info"]["nodes"] = node_dict
                    each["graph_info"]["count_spec"] = target_filter
                    each["graph_info"]["num_row"] = nr
                    each["graph_info"]["num_col"] = nc
                    each["graph_info"].pop("edges")
                    each["graph_info"].pop("groups")
                    write_to_jsonl(new_graph_map_path, each)
                    
                    # os.remove(feasible[1-better_idx])
                    new_path = os.path.join(os.path.dirname(better),f"{idx}.jpg")
                    os.rename(better, new_path)
                    
                        
    print("end!!!!!!!")