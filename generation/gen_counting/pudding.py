
import os
import json
from tqdm import tqdm
import re 


# default: Load the model on the available device(s)
# model = AutoModelForImageTextToText.from_pretrained(
#     "/mnt/petrelfs/linhan/models/Qwen3-VL-2B-Instruct", dtype="auto", device_map="auto"
# )
# processor = AutoProcessor.from_pretrained("/mnt/petrelfs/linhan/models/Qwen3-VL-2B-Instruct")
#  attn_implementation="flash_attention_2",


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

def write_to_jsonl(path, cont):
    with open(path, 'a') as f:
        f.write(json.dumps(cont, ensure_ascii=False))
        f.write("\n")
        
if __name__ == "__main__":
    path = "/mnt/petrelfs/linhan/datasets/SelfGen_Counting/real/rank0/graph_map_checked.jsonl"
    new_path = "/mnt/petrelfs/linhan/datasets/SelfGen_Counting/real/rank0/graph_map_checked_pudding.jsonl"
    graph_map = []
    with open(path, 'r') as f:
        for l in f:
            graph_map.append(json.loads(l))
    
    for idx, each in enumerate(graph_map):
        count_spec =  each["graph_info"]["count_spec"]
        flag = False
        for each_count in count_spec:
            print(each_count)
            if each_count["target_filter"]["color"] == "blue" and each_count["target_filter"]["category"] == "cup":
                flag = True
            else:
                flag = False
                break
        if flag:
            print(f"this sample need rewrite:{each}")
            node_dict = each["graph_info"]["nodes"]
            target_filter = get_count_spec(node_dict)
            each["graph_info"]["count_spec"] = target_filter
            write_to_jsonl(new_path, each)
        else:
            write_to_jsonl(new_path, each)
            