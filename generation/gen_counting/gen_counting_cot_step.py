import json
import os
import re

COLOR = ["red", "yellow", "blue", "green", "black", "white", "grey", "pink", "brown", "none"]

def solve_A1_step(cate_pul, old_cot, concise_answer):
    # observation -> counting -> conclusion
    segs = old_cot.split(".")
    
    count_all = ""
    sub_count = []
    for seg in segs:
        if "Therefore there are" in seg:
            count_all = seg.strip()
        elif "There are exactly one" in seg:
            count_all = seg.replace("are exactly one", "is exactly 1").strip()
        elif "Therefore there are 1" in seg:
            count_all = seg.replace("are exactly 1", "is exactly 1").strip()
        elif "There is exactly 1" in seg:
            count_all = seg.strip()
        elif "Final answer" not in seg:
            # print(f"not countall:{seg}")
            sub_count.append(seg.strip())
    # print(f"count_all:{count_all}")
    answer = f"The image contains several {cate_pul}.\n"
    answer += f"Counting all visible {cate_pul} gives:"
    for idx, sub in enumerate(sub_count):
        if "There is" in sub:
            sub = sub.replace("There is", "").strip()
        elif "There are" in sub:
            sub = sub.replace("There are", "").strip()
        sub = sub.lower()
        if idx < len(sub_count) - 1:
            answer += " " + sub.lower() + ";"
        else:
            answer += " " + sub.lower() + "."

    # if concise_answer == 1:
    #     answer += "\n"
    # else:
    if count_all:
        answer += " " + count_all + "."
    answer += "\n"
    answer += f"So the answer is {concise_answer}."
    return answer

def solve_A2_step(color, cate_pul, old_cot, concise_answer):
    # observation -> filtering-> counting-> conclusion
    try: 
        segs = old_cot.split(".")
        # assert len(segs) == 2, f"Error: >2 segs, {segs}"
        if len(segs) == 3 and "There is 1" in segs[0]:
            segs = segs[1:]
        assert "There are" in segs[0] or "There is" in segs[0], f"segs[0] error:{segs[0]}"
        if "There are exactly one" in segs[0]:
            segs[0] = segs[0].replace("are exactly one", "is exactly 1")
        answer = f"The image contains several {color} {cate_pul}.\n"
        answer += f"We focus on the {cate_pul} that are {color}.\n"
        answer += f"Counting the visible {color} {cate_pul} gives: {segs[0].lower().strip()}.\n"
        answer += f"The answer is {concise_answer}."
    except Exception as e:
        print(f"exception from solve_a2:{e}")
        answer = None
    return answer 

def solve_A3_step(color, old_cot, concise_answer):
    # observation -> filtering -> counting -> conclusion
    segs = old_cot.split(".")
    sub_count = []
    count_all = ""
    for seg in segs:
        if "Therefore" in seg:
            count_all = seg.strip()
        elif "is exactly one" in seg:
            count_all = seg.strip()
        elif "Final answer" not in seg:
            sub_count.append(seg.strip())
    answer = "The image contains multiple items of different colors.\n"
    answer += f"We focus on the items that are {color}.\n"
    answer += f"Counting the visible {color} items gives:"
    for idx, sub in enumerate(sub_count):
        if "There is" in sub:
            sub = sub.replace("There is", "").strip()
        elif "There are" in sub:
            sub = sub.replace("There are", "").strip()
        sub = sub.lower()
        if idx < len(sub_count) - 1:
            answer += " " + sub.lower() + ";"
        else:
            answer += " " + sub.lower() + "."
            
    # if concise_answer == 1:
    #     answer += "\n"
    # else:
    if count_all:
        answer += " " + count_all + "."
    answer += "\n"
    answer += f"The answer is {concise_answer}."
    return answer

def solve_A5_step(color1, color2, old_cot, type = 0):
    segs = old_cot.split("\n")
    final_answer = segs[-1].split("answer:")[-1].strip()
    compare_result = segs[-2].strip()
    item1, item2 = segs[0].lower().strip(), segs[1].lower().strip()
    try:
        item1_obj, item1_num = item1.split(":")
        item2_obj, item2_num = item2.split(":")
        item1_num = int(item1_num.strip())
        item2_num = int(item2_num.strip())
    except:
        print(f"except:{old_cot}")
        return None, None
    if item1_num == item2_num:
        if type == 0:
            final_answer = "equal"
        elif type == 1:
            final_answer = "equal"
        elif type == 2:
            final_answer = 0
    elif item1_num > item2_num:
        if type == 0:
            final_answer = "more"
        elif type == 1:
            final_answer = item1_obj
        elif type == 2:
            final_answer = int(item1_num - item2_num)
    else:
        if type == 0:
            final_answer = "fewer"
        elif type == 1:
            final_answer = item2_obj
        elif type == 2:
            final_answer = int(item1_num - item2_num)
            
    answer = "The image contains items of different colors.\n"
    answer += f"We compare the {color1} items and the {color2} items.\n"
    answer += f"Counting result: {item1}; {item2}. So {compare_result.replace('So', '').strip().lower()}\n"
    answer += f"The answer is {final_answer}."
    return answer, str(final_answer)
def solve_A6_step(cate1, cate2, old_cot, type = 0):
    segs = old_cot.split("\n")
    # final_answer = segs[-1].split("answer:")[-1].strip()
    compare_result = segs[-2].strip()
    item1, item2 = segs[0].lower().strip(), segs[1].lower().strip()
    try:
        item1_obj, item1_num = item1.split(":")
        item2_obj, item2_num = item2.split(":")
        item1_num = int(item1_num.strip())
        item2_num = int(item2_num.strip())
    except:
        print(f"except:{old_cot}")
        return None, None
    if item1_num == item2_num:
        if type == 0:
            final_answer = "equal"
        elif type == 1:
            final_answer = "equal"
        elif type == 2:
            final_answer = 0
    elif item1_num > item2_num:
        if type == 0:
            final_answer = "more"
        elif type == 1:
            final_answer = item1_obj
        elif type == 2:
            final_answer = int(item1_num - item2_num)
    else:
        if type == 0:
            final_answer = "fewer"
        elif type == 1:
            final_answer = item2_obj
        elif type == 2:
            final_answer = int(item1_num - item2_num)
            
    answer = "The image contains multiple types of objects.\n"
    answer += f"We compare the {cate1} and the {cate2}.\n"
    answer += f"Counting result: {item1}; {item2}. So {compare_result.replace('So', '').strip().lower()}\n"
    answer += f"The answer is {final_answer}."
    return answer, str(final_answer)
if __name__ == "__main__":
    path = "/mnt/petrelfs/linhan/datasets/NativeAble/train_geometric_v2_checkqa.json"
    outpath = "/mnt/petrelfs/linhan/datasets/NativeAble/train_geometric_v2_checkqa_step_0401.json" #其中有23个没有被转化为step格式，因为是llm modified
    outpath_pure = "/mnt/petrelfs/linhan/datasets/NativeAble/train_geometric_v2_checkqa_steppure_0401.json"
    path = "/mnt/petrelfs/linhan/datasets/NativeAble_Counting/real/train_real_update_ans.json"
    outpath = "/mnt/petrelfs/linhan/datasets/NativeAble_Counting/real/train_real_update_ans_step_0401.json"
    outpath_pure = "/mnt/petrelfs/linhan/datasets/NativeAble_Counting/real/train_real_update_ans_steppure_0401.json"
    data = json.load(open(path))
    except_count = 0
    pure_step_data = []
    for each in data:
        difficulty = each[0]["difficulty"]
        question = each[1]["content"][1]["text"]
        answer = each[2]["content"][0]["text"]
        concise_answer = each[3]["concise_answer"]
        # try:
        if "*" in answer and "-" in answer:
            step_cot = None
        elif difficulty == "L1":
            pattern = r'many\s+([A-Za-z\s]+?)\s+are'
            match = re.search(pattern, question)
            if match:
                match_cont = match.group(1)
                match_cont = match_cont.split(" ")
                if len(match_cont) == 1:
                    answer_type = "A1"
                    category = match_cont[0]
                    step_cot = solve_A1_step(category, answer, concise_answer)
                else:
                    if "items" in match_cont:
                        answer_type = "A3"
                        color = match_cont[0]
                        step_cot = solve_A3_step(color, answer, concise_answer)
                    else:
                        answer_type = "A2"
                        color = match_cont[0]
                        category = match_cont[1]
                        step_cot = solve_A2_step(color, category, answer, concise_answer)
        elif difficulty == "L2":
            if "Are there more" in question:
                
                if "in the image" in question:
                    pattern = r'more (\w+) than (\w+) in the image'
                    match = re.search(pattern, question)
                    cate1, cate2 = match.group(1), match.group(2)
                    answer_type = "A6"
                    step_cot, concise_answer = solve_A6_step(cate1, cate2, answer)
                else:
                    pattern = r'more (\w+) items than (\w+) items'
                    match = re.search(pattern, question)
                    answer_type = "A5"
                    color1, color2 = match.group(1), match.group(2)
                    step_cot, concise_answer = solve_A5_step(color1, color2, answer)
            elif "Which is more in the image" in question:
                pattern = r', (\w+) items or (\w+) items'
                match = re.search(pattern, question)
                obj_1, obj_2 = match.group(1), match.group(2)
                if obj_1 in COLOR:
                    color1, color2 = obj_1, obj_2
                    answer_type = "A5_type1"
                    step_cot, concise_answer = solve_A5_step(color1, color2, answer, type=1)
                else:
                    cate1, cate2 = obj_1, obj_2
                    answer_type = "A6_type1"
                    step_cot, concise_answer = solve_A6_step(cate1, cate2, answer, type=1)
            else:
                if "items" in question:
                    pattern = r'more (\w+) items than (\w+) items are there'
                    match = re.search(pattern, question)
                    color1, color2 = match.group(1), match.group(2)
                    answer_type = "A5_type2"
                    step_cot, concise_answer = solve_A5_step(color1, color2, answer, type=2)
                else:
                    
                    pattern = r'more (\w+) than (\w+) are there'
                    match = re.search(pattern, question)
                    cate1, cate2 = match.group(1), match.group(2)
                    answer_type = "A6_type2"
                    step_cot, concise_answer = solve_A6_step(cate1, cate2, answer, type=2)
                    
        
        if step_cot is not None:
            print(f"answer_type:{answer_type}")
            print("==========old==========")
            print(answer)
            print("==========new==========")
            print(step_cot)
            each[2]["content"][0]["text"] = step_cot
            each[3]["concise_answer"] = concise_answer
            pure_step_data.append(each)
        else:
            print(f"{answer_type} keep the cot:{answer}")
            import re

            text = "Final answer:{{cushions}}"
            match = re.search(r'{{(.*?)}}', answer)
            if match:
                content = match.group(1)
                
                old_cot_seg = answer.split("\n")
                each[2]["content"][0]["text"] = "\n".join(old_cot_seg[:-1]) + f"\nThe answer is {content}"
                print("Final answer in {{}}:",content)  # cushions
                print(f"new_cot:", each[2]["content"][0]["text"])
        # except Exception as e:
        #     print(f"Exception:{e}")
        #     except_count += 1
    with open(outpath, 'w') as f:
        json.dump(data, f, indent=4)
    with open(outpath_pure, 'w') as f:
        json.dump(pure_step_data, f, indent=4)
    print(f"pure ratio: {len(pure_step_data)}/{len(data)}")
                
                    