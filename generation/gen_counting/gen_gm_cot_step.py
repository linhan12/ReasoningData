import json
import re 
import os 

def solve_A7_step(old_cot, concise_answer, color, cate, rephrase = False):
    segs = old_cot.split(".")
    assert len(segs) == 2, f"Assert: not len2 for {segs}"
    assert "Final answer" in segs[-1], f"Assert: not endwith Final answer:{segs[-1]}"
    if not rephrase:
        answer = f"The {color} {cate} are arranged on a regular grid.\n"
        answer += f"Counting the rows gives {concise_answer}.\n"
        answer += f"So the answer is {concise_answer}."
    else:
        answer = f"The {color} {cate} are arranged evenly in columns.\n"
        answer += f"Each column contains {concise_answer} {color} {cate}.\n"
        answer += f"So the answer is {concise_answer}."
    return answer 

def solve_A8_step(old_cot, concise_answer, color, cate, rephrase = False):
    segs = old_cot.split(".")
    assert len(segs) == 2, f"Assert: not len2 for {segs}"
    assert "Final answer" in segs[-1], f"Assert: not endwith Final answer:{segs[-1]}"
    if not rephrase:
        answer = f"The {color} {cate} are arranged on a regular grid.\n"
        answer += f"Counting the columns gives {concise_answer}.\n"
        answer += f"So the answer is {concise_answer}."
    else:
        answer = f"The {color} {cate} are arranged evenly in rows.\n"
        answer += f"Each  column contains {concise_answer} {color} {cate}.\n"
        answer += f"So the answer is {concise_answer}."
    return answer 

def solve_A9_step(old_cot, concise_answer, color, cate):
    segs = old_cot.strip().split("\n")
    # assert len(segs) == 2, f"Assert: not len2 for {segs}"
    assert "Final answer" in segs[-1], f"Assert: not endwith Final answer:{segs[-1]}"
    for seg in segs:
        if "-" in seg and "rows" in seg:
            seg = seg.split("-")[-1].split("rows")[0].strip()
            row = int(seg)
        elif "-" in seg and "in each row" in seg:
            seg = seg.split("-")[-1].split(cate)[0].strip()
            col = int(seg)
    assert row*col==concise_answer, f"Assert: unequal {row}*{col} != {concise_answer}, {old_cot}"
    answer = f"The {color} {cate} are arramged on a regular grid.\n"
    answer += f"There are {row} rows and {col} columns.\n"
    answer += f"Using rows * columns, the total is {row} * {col} = {concise_answer}.\n"
    answer += f"So the answer is {concise_answer}."
    return answer 

if __name__ == "__main__":
    path = "/mnt/petrelfs/linhan/datasets/NativeAble_Counting/geometric_multiply_orthographic_v2/train_geometric_multiply_corcol_0326.json"
    outpath = "/mnt/petrelfs/linhan/datasets/NativeAble_Counting/geometric_multiply_orthographic_v2/train_geometric_multiply_corcol_step_0326.json"
    data = json.load(open(path))
    
    for each in data:
        question = each[1]["content"][1]["text"]
        answer = each[2]["content"][0]["text"]
        concise_answer = each[3]["concise_answer"]
        if "How many rows" in question or "in each column" in question:
            answer_type = "A7"
            if "How many rows" in question:
                rephrase = False
                pattern = r'How many rows are the (\w+)\s(\w+)\sarranged in'
            else:
                rephrase = True
                pattern =  r'How many (\w+)\s(\w+) are there in each column'
            match = re.search(pattern, question)
            color, cate = match.group(1), match.group(2)
            step_cot = solve_A7_step(answer, concise_answer, color, cate, rephrase)
        elif "How many columns" in question or "in each row" in question:
            answer_type = "A8"
            if "How many columns" in question:
                rephrase = False
                pattern = r'How many columns are the (\w+)\s(\w+)\sarranged in'
            else:
                rephrase = True
                pattern =  r'How many (\w+)\s(\w+) are there in each row'
            match = re.search(pattern, question)
            color, cate = match.group(1), match.group(2)
            step_cot = solve_A8_step(answer, concise_answer, color, cate, rephrase)

        elif "According to the arrangement" in question:
            answer_type = "A9"
            pattern =  r'how many (\w+)\s(\w+) are there in the image'
            match = re.search(pattern, question)
            color, cate = match.group(1), match.group(2)
            step_cot = solve_A9_step(answer, concise_answer, color, cate)
        
        each[2]["content"][0]["text"] = step_cot
        print(f"=====old====")
        print(answer)
        print(f"====new====")
        print(step_cot)
    with open(outpath, 'w') as f:
        json.dump(data, f, indent=4)
    print(f"{len(data)} wrote into {outpath}")