import json
import os
import re 

def read_jsonl(path):
    data = []
    with open(path, 'r') as f:
        for l in f:
            data.append(json.loads(l))
    return data

def write_jsonl(path, line):
    with open(path, 'a') as f:
        f.write(json.dumps(line))
        f.write("\n")
        

if __name__ == "__main__":
    dir_path = "/mnt/petrelfs/linhan/datasets/SelfGen_Counting/geometric_multiply_orthographic_v2/rank0"
    path = os.path.join(dir_path, "graph_map.jsonl")
    path_new = os.path.join(dir_path, "graph_map_new.jsonl")
    record_path = os.path.join(dir_path, "graph_record.jsonl")
    check_path = os.path.join(dir_path, "graph_map_checked.jsonl")
    check_path_new = os.path.join(dir_path, "graph_map_checked_new.jsonl")
    
    record = read_jsonl(record_path)
    map_data = read_jsonl(path)
    check_data = read_jsonl(check_path)
    assert len(record) == len(map_data), f"unequal length of record({len(record)}) and map_data({len(map_data)})"
    
    # for i in range(len(record)):
    #     prompt = record[i]["concise_prompt"]
        
    #     match_row_col = re.search(r"the\sgrid\smust\sremain\sclearly\s(\w+)\srows\s×\s(\w+)\scolumns", prompt, re.DOTALL)
    #     if match_row_col is not None:
    #         prompt_row = match_row_col.group(1)
    #         prompt_col = match_row_col.group(2)
    #         map_data[i]["graph_info"]["num_row"] = prompt_row
    #         map_data[i]["graph_info"]["num_col"] = prompt_col
    #         write_jsonl(path_new, map_data[i])
    #     else:
    #         print(f"error: not matched num and row:{prompt}")
    
    for j in range(len(check_data)):
        if "num_row" not in check_data[j]["graph_info"] and "num_col" not in check_data[j]["graph_info"]:
            idx = int(check_data[j]["graph_id"].split("_")[-1].strip())
            respond_record = record[idx]
            assert respond_record["graph_id"] == check_data[j]["graph_id"], f"unmatched id:{respond_record['graph_id']} and {check_data[j]['graph_id']}"
            prompt = respond_record["concise_prompt"]
            match_row_col = re.search(r"the\sgrid\smust\sremain\sclearly\s(\w+)\srows\s×\s(\w+)\scolumns", prompt, re.DOTALL)
            if match_row_col is not None:
                prompt_row = match_row_col.group(1)
                prompt_col = match_row_col.group(2)
                check_data[j]["graph_info"]["num_row"] = prompt_row
                check_data[j]["graph_info"]["num_col"] = prompt_col
        else:
            print("directly write into")
           
        write_jsonl(check_path_new, check_data[j])
    
    print("end")
            

    
    