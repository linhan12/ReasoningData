from transformers import AutoModelForImageTextToText, AutoProcessor
import torch
import argparse
import os
import json
from tqdm import tqdm

print(torch.cuda.is_available())
print(torch.__version__)
# default: Load the model on the available device(s)
# model = AutoModelForImageTextToText.from_pretrained(
#     "/mnt/petrelfs/linhan/models/Qwen3-VL-2B-Instruct", dtype="auto", device_map="auto"
# )
# processor = AutoProcessor.from_pretrained("/mnt/petrelfs/linhan/models/Qwen3-VL-2B-Instruct")
#  attn_implementation="flash_attention_2",
model_path = "/mnt/petrelfs/linhan/models/Qwen3-VL-8B-Instruct"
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

def model_response(messages):
    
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
    generated_ids = model.generate(**inputs, max_new_tokens=2048)
    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    print(output_text)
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
            {"type": "text", "text": f"Which image matches this prompt? Image1, Image2 or None? Prompt:{prompt}"}
        ]
    }
    ]
    response = model_response(messages)[0]
    if "<think>" in response:
        response = response.split("<think>")[-1].strip()
    if response.lower() == "none":
        return None
    elif response.lower() == "image1":
        return 0
    elif response.lower() == "image2":
        return 1
    else:
        print(f"Error: {response}")
        return None
    
 
if __name__ ==  "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", type=str, default = None)
    args = parser.parse_args()
    
    image_dir = args.image_dir
    rank, local_rank, world_size = get_slurm_info()
    print(f"rank:{rank}, local_rank{local_rank}, world_size:{world_size}")
    
    rank_image_dir = os.path.join(image_dir, f"rank{rank}", "images")
    graph_map_path = os.path.join(image_dir, "graph_map.jsonl")
    record_path = os.path.join(image_dir, "graph_record.jsonl")
    graph_map = []
    with open(graph_map_path, 'r') as f:
        for l in f:
            graph_map.append(json.loads(l))
    graph_record = []
    with open(record_path, 'r') as f:
        for l in f:
            graph_record.append(json.loads(l))
    print(f"rank:{rank}, rank_image_dir:{rank_image_dir}")
    file_list = os.listdir(rank_image_dir)
    new_graph_map_path = graph_map_path.replace('.jsonl', '_checked.jsonl')
    # for file in tqdm(file_list):
    for each in graph_map:
        image_id = each["graph_id"]
        idx = image_id.split("_")[1]
        feasible = []
        for j in range(2):
            image_path = os.path.join(rank_image_dir, f"{idx}_{j}.jpg")
            assert os.path.exists(image_path), f"Error: inexisted image path:{image_path}"
            is_float = check_floating_existing(image_path)
            if is_float:
                print(f"delete this image {image_path}")
                os.remove(image_path)
            else:
                feasible.append(image_path)
        if len(feasible) == 1:
            new_path = os.path.join(os.path.dirname(feasible[0]),f"{idx}.jpg")
            os.rename(feasible[0], new_path)
            write_to_jsonl(new_graph_map_path, each)
        elif len(feasible) == 2:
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
            out = compare_two_image(feasible[0], feasible[1], prompt)
            if out is not None:
                # out = 0 or 1 最终选择的那个
                new_path = os.path.join(os.path.dirname(feasible[out]),f"{idx}.jpg")
                os.rename(feasible[out], new_path)
                os.remove(feasible[1-out])
                write_to_jsonl(new_graph_map_path, each)
            else:
                os.remove(feasible[0])
                os.remove(feasible[1])