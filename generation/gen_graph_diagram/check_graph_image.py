from transformers import AutoModelForImageTextToText, AutoProcessor
import torch
import argparse
import os
import random
import json 
import re 
from tqdm import tqdm 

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


def inference(messages):
    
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
    # print(output_text)
    return output_text[0]

def message_format(path):
    # messages = [
    #     {
    #     "role": "user",
    #     "content": [
    #         {
    #             "type": "image", 
    #             "image": path
    #         },
    #         {"type": "text", "text": """Determine whether the graph image (directed or undirected) has any ambiguous edge connections or directions.
    #             If the graph is visually clear and unambiguous, output YES.
    #             Otherwise, output AMBIGUOUS. Output ONLY: <answer>YES</answer> or <answer>NO</answer>"""}
    #         ]
    #         }
    #     ]
    # return messages 
    messages = [
        {
        "role": "user",
        "content": [
            {
                "type": "image", 
                "image": path
            },
            {"type": "text", "text": """Are there approximately overlapping edges or overlapping nodes in the graph that make it difficult to see the relationship between nodes and edges? Directly respond with YES or NO. Output ONLY:
            <answer>YES</answer> or <answer>NO</answer>"""}
            ]
            }
        ]
    return messages 
def check_image(image_path, another_path):
        
    for path in [image_path, another_path]:
        messages = message_format(path)
        check = inference(messages=messages)
        match = re.search(r'<answer>\s*(\w+)\s*</answer>', check, re.DOTALL)
        if match is not None:
            print(f"format correct")
            out = match.group(1)
            if out.lower() == "yes":
                return True, image_path
            else:
                print(f"{path} is not clear.")
        else:
            print(f"not matched format:{check}")
            
    return False, None

def check_single_image(image_path):
        
    for path in [image_path]:
        messages = message_format(path)
        check = inference(messages=messages)
        match = re.search(r'<answer>\s*(\w+)\s*</answer>', check, re.DOTALL)
        if match is not None:
            print(f"format correct")
            out = match.group(1)
            if out.lower() == "yes":
                return True, image_path
            else:
                print(f"{path} is not clear.")
        else:
            print(f"not matched format:{check}")
            
    return False, None

def check_by_overlap(image_path_list):
    # 根据overlapped数量进行筛选
    zero_overlap = []
    all_overlap = []
    print(f"image_path_list:{image_path_list}")
    for image_path in image_path_list:
        image_name = os.path.basename(image_path)
        match = re.search(r'_(\w+)_overlap(\w+).jpg', image_name, re.DOTALL)
        if match:
            pos_idx = int(match.group(1))
            overlap = int(match.group(2))
            if overlap == 0:
                zero_overlap.append(image_path)
            all_overlap.append({"path": image_path, "overlap": overlap})
        else:
            print(f"error overlap match:{image_name}")
    
    if zero_overlap:
        if len(zero_overlap) == 1:
            return zero_overlap[0]
        elif len(zero_overlap) > 0:
            zero_overlap = [each for each in zero_overlap if "_1_overlap" not in each]
            
            return zero_overlap
    else:
        print(f"all_overlap:{all_overlap}")
        all_overlap = sorted(all_overlap, key=lambda d: d["overlap"], reverse=False)
        min_overlap = all_overlap[0]["overlap"]
        min_overlap_path = [each["path"] for each in all_overlap if each["overlap"] == min_overlap]
        return min_overlap_path
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--nid", type = int, default = 1)
    parser.add_argument("--dataset_dir", type = str, default = "/mnt/petrelfs/linhan/datasets/SelfGen_Graph/graph_diagram/rank0")
    args = parser.parse_args()
    
    # train_path = os.path.join(args.dataset_dir, f"train_graph_l{args.nid}.json")
    # train_data = json.load(open(train_path, 'r'))
    # write_train_path = os.path.join(args.dataset_dir, f"train_graph_l{args.nid}_checked.json")
    
    check_data = []
    image_dir = os.path.join(args.dataset_dir, "images")
    image_list = [each for each in os.listdir(image_dir) if each.endswith(".jpg")]
    image_list = sorted(image_list, key=lambda e:int(e.split("_")[0].strip()), reverse=False)
    descending_image_list = sorted(image_list, key=lambda e:int(e.split("_")[0].strip()))
    
    # group the same index_prefix image and check_by_overlap
    # cur_img = 0
    # cur_img_list = []
    # for image in tqdm(image_list):
    #     image_path = os.path.join(image_dir, image)
    #     img_idx = int(image.split("_")[0].strip())
        
    #     if img_idx == cur_img:
    #         cur_img_list.append(image_path)
            
    #     elif img_idx == cur_img + 1:
    #         last_remain_pos_idx = check_by_overlap(cur_img_list)
    #         for each in cur_img_list:
    #             if each not in last_remain_pos_idx:
    #                 new_each = each.replace(".jpg", "_error.jpg")
    #                 print(f"rename:{each} -> {new_each}")
    #                 os.rename(each, new_each)
    #         cur_img += 1
    #         cur_img_list = [image_path]
    
    # check the images in the descending order
    for image in descending_image_list:
        image_path = os.path.join(image_dir, image)
        
            
            
    # for each in tqdm(train_data):
    #     question = each[1]["content"][1]["text"]
    #     if question == "How many nodes are in the graph?":
    #         check_data.append(each)
    #         continue 
    #     image_path = each[1]["content"][0]["image"]
    #     image_name = os.path.basename(image_path)
    #     print(f"=========Checking {image_name}==========")
    #     image_id = image_name.split("_")[0]
    #     digit = int(image_name[-5])
    #     assert digit == 0 or digit == 1, f"error: digit is not 0/1, digit:{digit}"
    #     another_digit = 1-digit
    #     another_image_path = image_path.replace(f"_{digit}.jpg", f"_{another_digit}.jpg")
    #     result, path = check_image(image_path, another_image_path)
    #     another_image_path_new = another_image_path.replace(".jpg", "_amb.jpg")
    #     image_path_new = image_path.replace(".jpg", "_amb.jpg")
        
    #     if result:
    #         print(f"another_image_path:{another_image_path}")
    #         print(f"image_path:{image_path}")
    #         if path == image_path:
    #             os.rename(another_image_path, another_image_path_new)
    #             print(f"rename1: {another_image_path} -> {another_image_path_new}")
    #             check_data.append(each)
    #         elif path == another_image_path:
                
    #             os.rename(image_path, image_path_new)
    #             print(f"rename2: {image_path} -> {image_path_new}")
                
    #             each[1]["content"][0]["image"] = another_image_path
    #             check_data.append(each)
    #     else:
    #         os.rename(image_path, image_path_new)
    #         os.rename(another_image_path, another_image_path_new)
    #         print("rename3")
            
    # with open(write_train_path, 'w') as f:
    #     json.dump(check_data, f, indent = 4)
        