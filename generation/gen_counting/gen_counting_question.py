import json
import os
from argparse import ArgumentParser
import random

DATADIR_DICT = {
    "geometric_multiply": "/mnt/petrelfs/linhan/datasets/SelfGen_Counting/geometric_multiply_orthographic_v2",
    "real": "/mnt/petrelfs/linhan/datasets/SelfGen_Counting/real",
    "geometric": "/mnt/petrelfs/linhan/datasets/SelfGen"
}

L1_QA = [
    {"Q": "How many {Category} are there in the image?", "A": "A1"},
    {"Q": "How many {Color} {Category} are there in the image?", "A": "A2"},
    {"Q": "How many {Color} items are there in the image?", "A": "A3"},
    # {"Q": "How many objects are there in total in the image?", "A": "A4"},
]

L2_QA = [
    {"Q": "Are there more {Color1} items than {Color2} items, or are they equal?", "A": "A5"},
    {"Q": "Which is more in the image, {Color1} items or {Color2} items?", "A": "A5_type1"},
    {"Q": "How many more {Color1} items than {Color2} items are there?", "A": "A5_type2"},
    {"Q": "Are there more {Category1} than {Category2} in the image, or are they equal?", "A": "A6"},
    {"Q": "Which is more in the image, {Category1} items or {Category2} items?", "A": "A6_type1"},
    {"Q": "How many more {Category1} than {Category2} are there?", "A": "A6_type2"},
]

# geometric_multiply
L3_QA = [
    {"Q": "How many rows are the {Color} {Category} arranged in, in the image?", "A": "A7"},
    {"Q": "How many columns are the {Color} {Category} arranged in, in the image?", "A": "A8"},
    {"Q": "How many {Color} {Category} are there in each row?", "A": "A8_type1"},
    {"Q": "How many {Color} {Category} are there in each column?", "A": "A7_type1"},
    {"Q": "According to the arrangement pattern of the objects, how many {Color} {Category} are there in the image?", "A": "A9"}
]

def is_identical(name1, name2):
    if name1.lower() == name2.lower():
        return True
    if name1.endswith("s"):
        name1 = name1[:-1]
    if name2.endswith("s"):
        name2 = name2[:-1]
    if name1 == "tori":
        name1 = "torus"
    if name2 == "tori":
        name2 = "torus"
    return name1.lower() == name2.lower()
    
def solve_A1(G, category):
    num = 0
    count_specs = G["graph_info"]["count_spec"]
    ans = ""
    cate_plural = get_plural(category)
        
    for each in count_specs:
        target = each["target_filter"]      
        if is_identical(target["category"], category):
            count = each["count"]
            color = target["color"]
            num += count
            if count > 1:
                ans += f"There are {count} {color} {cate_plural}."
            else:
                ans += f"There is 1 {color} {category}."
    if num > 1:
        ans += f"Therefore there are {num} {cate_plural} in total. \nFinal answer: {{{num}}}"
        return  num, ans
    elif num == 1:
        return 1, f"There are exactly one {category} in the image. \nFinal answer: {{{num}}}"

def solve_A2(G, color, category):
    num = 0
    count_specs = G["graph_info"]["count_spec"]
    for each in count_specs:
        target = each["target_filter"]
        if target["color"] is None or "natural" in target["color"] or target["color"] == "None":
            continue
        if is_identical(target["category"], category) and target["color"].lower() == color.lower():
            count = each["count"]
            num += count
    
    if num > 1:
        cate_plural = get_plural(category)
        
        return  num, f"There are {num} {color} {cate_plural}. \n Final answer: {{{num}}}"
    elif num == 1:
        return 1, f"There are exactly one {color} {category} in the image.\n Final answer: {{{num}}}"
    

def solve_A3(G, color):
    num = 0
    count_specs = G["graph_info"]["count_spec"]
    ans = ""
    for each in count_specs:
        target = each["target_filter"]
        if target["color"] is None or "natural" in target["color"] or target["color"] == "None":
            continue
        if target["color"].lower() == color.lower():
            count = each["count"]
            num += count
            category = target["category"]
            if count > 1:
                ans += f"There are {count} {color} {get_plural(category)}."
            else:
                ans += f"There is 1 {color} {category}."
    if num > 1:
        ans += f"Therefore there are {num} {color} items. \n Final answer: {{{num}}}"
        return  num, ans
    elif num == 1:
        ans += f"There is exactly one {color} item in the image. \n Final answer: {{{num}}}"
        return 1, ans
    



def solve_A4(G):
    return len(G["graph_info"]["nodes"])


def solve_A5(G, color1, color2, return_subtraction=False, return_spec=False):
    num1 = 0
    num2 = 0
    count_specs = G["graph_info"]["count_spec"]
    for each in count_specs:
        target = each["target_filter"]
        if target["color"] is None or "natural" in target["color"] or target["color"] == "None":
            continue
        if target["color"].lower() == color1.lower():
            num1 += each["count"]
        elif target["color"].lower() == color2.lower():
            num2 += each["count"]
    color1_fu = color1[0].upper() + color1[1:]
    color2_fu = color2[0].upper() + color2[1:]
    
    if num1 > num2:
        if return_subtraction:
            out = f"""{color1_fu}: {num1}
{color2_fu}: {num2}
{num1} - {num2} = {num1-num2}
So, there are {num1-num2} more {color1} items than {color2} items. \nFinal answer: {{{num1-num2}}}"""
        elif return_spec:
            out = f"""{color1_fu}: {num1}
{color2_fu}: {num2}
{num1} - {num2} = {num1-num2}
So, there are {num1-num2} more {color1} items than {color2} items. \nFinal answer: {{{color1}}}"""

        else:
            out = f"""{color1_fu}: {num1}
{color2_fu}: {num2}
{num1} - {num2} = {num1-num2} > 0
So, there are more {color1} items than {color2} items. \nFinal answer: {'more'}"""
    elif num1 ==  num2:
        if return_subtraction:
            out = f"""{color1_fu}: {num1}
    {color2_fu}: {num2}
    {num1} = {num2}
    So, there are the same number of {color1} items and {color2} items. \nFinal answer:{0}"""
        elif return_spec:
            out = f"""{color1_fu}: {num1}
    {color2_fu}: {num2}
    {num1} = {num2}
    So, there are the same number of {color1} items and {color2} items. \nFinal answer:{'equal'}"""
        else:
            out = f"""{color1_fu}: {num1}
    {color2_fu}: {num2}
    {num1} = {num2}
    So, there are the same number of {color1} items and {color2} items. \nFinal answer: {'equal'}"""
    else:
        if return_subtraction:
            out = f"""{color1_fu}: {num1}
{color2_fu}: {num2}
{num1} - {num2} = {num1-num2} < 0
Actually, there are {abs(num1-num2)} fewer {color1} items than {color2} items. \nFinal answer: {'fewer'}"""
        elif return_spec:
            out = f"""{color1_fu}: {num1}
{color2_fu}: {num2}
{num1} - {num2} = {num1-num2} < 0
Actually, there are {abs(num1-num2)} fewer {color1} items than {color2} items. \nFinal answer: {{{color2}}}"""

        else:
            out = f"""{color1_fu}: {num1}
{color2_fu}: {num2}
{num1} - {num2} = {num1-num2} < 0
Actually, there are fewer {color1} items than {color2} items. \nFinal answer:{'fewer'}"""
    return num1-num2, out

def solve_A6(G, category1, category2, return_subtraction=False, return_spec=False):
    num1 = 0
    num2 = 0
    count_specs = G["graph_info"]["count_spec"]
    for each in count_specs:
        target = each["target_filter"]
        if is_identical(target["category"], category1):
            num1 += each["count"]
        elif is_identical(target["category"], category2):
            num2 += each["count"]
    cate1_plural = get_plural(category1)
    cate2_plural = get_plural(category2)
    cate1_plural_fu = cate1_plural[0].upper() + cate1_plural[1:]
    cate2_plural_fu = cate2_plural[0].upper() + cate2_plural[1:]
    if num1 > num2:
        if return_subtraction:
            out = f"""{cate1_plural_fu}: {num1}
{cate2_plural_fu}: {num2}
{num1} - {num2} = {num1-num2}
So, there are {num1-num2} more {cate1_plural} than {cate2_plural}. \nFinal answer: {{{num1-num2}}}"""
        elif return_spec:
            out = f"""{cate1_plural_fu}: {num1}
{cate2_plural_fu}: {num2}
{num1} - {num2} = {num1-num2}
So, there are {num1-num2} more {cate1_plural} than {cate2_plural}. \nFinal answer: {{{category1}}}"""
        else:
            out = f"""{cate1_plural_fu}: {num1}
{cate2_plural_fu}: {num2}
{num1} - {num2} = {num1-num2} > 0
So, there are more {cate1_plural} than {cate2_plural}. \nFinal answer: {'more'}"""
    elif num1 ==  num2:
        if return_subtraction:
            out = f"""{cate1_plural_fu}: {num1}
    {cate2_plural_fu}: {num2}
    {num1} = {num2}
    There are the same number of {cate1_plural} and {cate2_plural}. \n Final answer:{0}"""
        elif return_spec:
            out = f"""{cate1_plural_fu}: {num1}
    {cate2_plural_fu}: {num2}
    {num1} = {num2}
    There are the same number of {cate1_plural} and {cate2_plural}. \n Final answer:{'equal'}"""
        else:
            out = f"""{cate1_plural_fu}: {num1}
    {cate2_plural_fu}: {num2}
    {num1} = {num2}
    There are the same number of {cate1_plural} and {cate2_plural}. \n Final answer:{'equal'}"""
    else:
        if return_subtraction:
            out =  f"""{cate1_plural_fu}: {num1}
{cate2_plural_fu}: {num2}
{num1} - {num2} = {num1-num2} < 0
Actually, there are {abs(num1-num2)} fewer {cate1_plural} than {cate2_plural}. \nFinal answer:{'fewer'}"""
        elif return_spec:
            out =  f"""{cate1_plural_fu}: {num1}
{cate2_plural_fu}: {num2}
{num1} - {num2} = {num1-num2} < 0
Actually, there are {abs(num1-num2)} fewer {cate1_plural} than {cate2_plural}. \nFinal answer:{{{category2}}}"""

        else:
            out = f"""{cate1_plural_fu}: {num1}
{cate2_plural_fu}: {num2}
{num1} - {num2} = {num1-num2} < 0
Actually, there are fewer {cate1_plural} than {cate2_plural}. \nFinal answer:{'fewer'}"""
    return num1-num2, out

def solve_A7(G, rephrase = False):
    num = int(G["graph_info"]["num_row"])
    color = G["graph_info"]["nodes"]["obj_1"]["color"]
    category = G["graph_info"]["nodes"]["obj_1"]["category"]
    cate_plural = get_plural(category)
    out = f"There are {num} rows of {color} {cate_plural}. \nFinal answer: {num}"
    if rephrase:
        out = f"There are {num} {color} {cate_plural} in each column. \nFinal answer: {num}"
    
    return num, out

def solve_A8(G, rephrase=False):
    num = int(G["graph_info"]["num_col"])
    color = G["graph_info"]["nodes"]["obj_1"]["color"]
    category = G["graph_info"]["nodes"]["obj_1"]["category"]
    cate_plural = get_plural(category)
    out = f"There are {num} columns of {color} {cate_plural}. \nFinal answer: {num}"
    if rephrase:
        out = f"There are {num} {color} {cate_plural} in each row. \nFinal answer: {num}"
    return num, out

def solve_A9(G):
    col_num = int(G["graph_info"]["num_col"])
    row_num = int(G["graph_info"]["num_row"])
    color = G["graph_info"]["nodes"]["obj_1"]["color"]
    category = G["graph_info"]["nodes"]["obj_1"]["category"]
    cate_plural = get_plural(category)
    out = f"""The {color} {cate_plural} are arranged in a grid pattern:
- {row_num} rows
- {col_num} {cate_plural} in each row
So the total is:
{row_num} * {col_num} = {row_num*col_num}
The {color} {cate_plural} are arranged in {row_num} * {col_num} grid layout, so there are {row_num*col_num} {color} {cate_plural} in the image. \nFinal answer:{{{row_num*col_num}}}
"""
    return col_num * row_num, out


SOLVER_REGISTRY = {
    "A1": solve_A1,
    "A2": solve_A2,
    "A3": solve_A3,
    "A4": solve_A4,
    "A5": solve_A5,
    "A5_type1": solve_A5,
    "A5_type2": solve_A5,
    "A6": solve_A6,
    "A6_type1": solve_A6,
    "A6_type2": solve_A6,
    "A7": solve_A7,
    "A8": solve_A8,
    "A7_type1": solve_A7,
    "A8_type1": solve_A8,
    "A9": solve_A9,
}

def get_plural(text):
    irregular = {
        "man": "men",
        "woman": "women",
        "child": "children",
        "person": "people",
        "mouse": "mice",
        "goose": "geese",
        "tooth": "teeth",
        "foot": "feet",
        "torus": "tori"
    }
    f_exceptions = {"roof", "chef", "chief", "proof"}
    if text in irregular:
        return irregular[text]
    if text.endswith(("s", "x", "z", "ch", "sh")):
        return text + "es"
    if text.endswith("y") and text[-2].lower() not in "aeiou":
        return text[:-1] + "ies"
    if text.endswith("fe"):
        return text[:-2] + "ves"
    if text.endswith("f") and text not in f_exceptions:
        return text[:-1] + "ves"

    return text + "s"

def get_random_category(G):
    categories = [v["category"] for k,v in G["graph_info"]["nodes"].items()]
    categories = list(set(categories))
    category = random.choice(categories)
    return category

def get_random_2category(G):
    categories = [v["category"] for k,v in G["graph_info"]["nodes"].items()]
    categories = list(set(categories))
    if len(categories) == 2:
        return categories
    elif len(categories) == 1:
        return False
    category = random.sample(categories, k=2)
    return category

def get_random_color(G):
    colors = [v["color"] for k,v in G["graph_info"]["nodes"].items() if v["color"] is not None and v["color"] != "None" and "natural" not in v["color"]]
    if not colors:
        print(f"no color!!!!{G['graph_id']},{G['graph_info']}")
        return False
    colors = list(set(colors))
    color = random.choice(colors)
    return color

def get_random_2color(G):
    colors = [v["color"] for k,v in G["graph_info"]["nodes"].items() if v["color"] is not None and v["color"] != "None" and "natural" not in v["color"] ]
    if not colors:
        print(f"no color!!!!{G['graph_id']},{G['graph_info']}")
        return False
    colors = list(set(colors))
    if len(colors) == 2:
        return colors
    elif len(colors) == 1:
        return False
    color = random.sample(colors, k=2)
    return color

def get_random_cate_color(G):
    pairs = [each["target_filter"] for each in G["graph_info"]["count_spec"]]
    pairs = [each for each in pairs if each["color"] is not None and each["color"] != "None" and "natural" not in each["color"]]
    if not pairs:
        return False
    random_pair = random.choice(pairs)

    return random_pair

def get_L1_qa(each_g):
    available_qa = L1_QA
    while True:
        qa_pair = random.choice(available_qa)
        Q = qa_pair["Q"]
        A = qa_pair["A"]
        if "{Category}" in Q and "{Color}" not in Q:
            category = get_random_category(each_g)
            cate_plural = get_plural(category)
            question = Q.format(Category=cate_plural)
            assert A == "A1", f"A != A1, A= {A}"
            concise_answer, answer = solve_A1(each_g, category)
            break
        elif "{Color}" in Q and "{Category}" not in Q:
            color = get_random_color(each_g)
            if color:
                question = Q.format(Color=color)
                assert A == "A3", f"A != A3, A= {A}"
                concise_answer, answer = solve_A3(each_g,color)
                break
            else:
                available_qa.remove(qa_pair)
                continue
        elif "{Color}" in Q and "{Category}" in Q:
            out = get_random_cate_color(each_g)
            if out:
                category, color = out["category"], out["color"]
                cate_plural = get_plural(category)
                question = Q.format(Category=cate_plural, Color=color)
                assert A == "A2", f"A != A2, A= {A}"
                concise_answer, answer = solve_A2(each_g,color, category)
                break
            else:
                available_qa.remove(qa_pair)
                continue
        else:
            question = Q
            assert A == "A4", f"A != A4, A= {A}"
            concise_answer, answer = solve_A4(each_g)
            break
    return question, concise_answer, answer

def get_L2_qa(each_g):
    available_qa = L2_QA
    flag1 = True
    flag2 = True
    while True:
        qa_pair = random.choice(available_qa)
        Q = qa_pair["Q"]
        A = qa_pair["A"]
        if "type2" in A:
            subtraction = True 
        else:
            subtraction = False
        if "type1" in A:
            specification = True
        else:
            specification = False
        ans_func = SOLVER_REGISTRY[A]
        if "{Color1}" in Q:
            colors = get_random_2color(each_g)
            if colors:
                color1, color2 = colors
                question = Q.format(Color1 = color1, Color2 = color2)
                concise_answer, answer = ans_func(each, color1, color2, return_subtraction = subtraction, return_spec = specification)
                break
            else:
                available_qa = L2_QA[3:]
                flag1 = False
        elif "{Category1}" in Q:
            categories = get_random_2category(each_g)
            if categories:
                category1, category2 = categories
                cate1_plural = get_plural(category1)
                cate2_plural = get_plural(category2)
                question = Q.format(Category1 = cate1_plural, Category2 = cate2_plural)
                concise_answer, answer = ans_func(each, category1, category2, return_subtraction=subtraction, return_spec = specification)
                break
            else:
                available_qa = L2_QA[:3]
                flag2 = False
        if not flag1 and not flag2:
            print(f"L2 is not feasible!!!!! {each['graph_id']}, {each['graph_info']['count_spec']}")
            question, concise_answer, answer = get_L1_qa(each)
            break
        
    return question, concise_answer, answer
if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--data_dir", type = str)
    parser.add_argument("--scene", type = str)
    args = parser.parse_args()
    data = []
    for i in range(8):
        print(i)
        info_path = os.path.join(args.data_dir, f"rank{i}", "graph_map_checked.jsonl")
        with open(info_path, 'r') as f:
            for l in f:
                data.append(json.loads(l))
    
    total_num = len(data)
    dataset = []
    count = 0
    difficulty_ratio = [1, 1]
    l1, l2 = [int(each*total_num/sum(difficulty_ratio)) for each in difficulty_ratio]
    print(f"l1: {l1}, l2: {l2}")
    # for i in range(8):
    #     image_dir = os.path.join(args.data_dir, f"rank{i}", "images")
    #     info_path = os.path.join(args.data_dir, f"rank{i}", "graph_map_checked.jsonl")
    #     data = []
    #     with open(info_path, 'r') as f:
    #         for l in f:
    #             data.append(json.loads(l))
    
    random.shuffle(data)
    for each in data:
        rank, idx = each["graph_id"].split("_")
        rank = int(rank)
        idx = int(idx)
        if args.scene == "geometric_multiply":
                level = "L3"
                qa_pair = random.choice(L3_QA)
                Q = qa_pair["Q"]
                ans_func = SOLVER_REGISTRY[qa_pair["A"]]
                color = each["graph_info"]["nodes"]["obj_1"]["color"]
                category = each["graph_info"]["nodes"]["obj_1"]["category"]
                cate_plural = get_plural(category)
                question = Q.format(Color=color, Category=cate_plural)
                # print(f"each graph:{each}")
                if "type1" in qa_pair["A"]:
                    concise_answer, answer = ans_func(each, rephrase = True)
                else:
                    concise_answer, answer = ans_func(each)
        else:
            if count < l1:
                level = "L1"
                question, concise_answer, answer = get_L1_qa(each)
                # available_qa = L1_QA
                # while True:
                #     qa_pair = random.choice(available_qa)
                #     Q = qa_pair["Q"]
                #     A = qa_pair["A"]
                #     if "{Category}" in Q and "{Color}" not in Q:
                #         category = get_random_category(each)
                #         cate_plural = get_plural(category)
                #         question = Q.format(Category=cate_plural)
                #         assert A == "A1", f"A != A1, A= {A}"
                #         answer = solve_A1(each, category)
                #         break
                #     elif "{Color}" in Q and "{Category}" not in Q:
                #         color = get_random_color(each)
                #         if color:
                #             question = Q.format(Color=color)
                #             assert A == "A3", f"A != A3, A= {A}"
                #             answer = solve_A3(each,color)
                #             break
                #         else:
                #             available_qa.remove(qa_pair)
                #             continue
                #     elif "{Color}" in Q and "{Category}" in Q:
                #         out = get_random_cate_color(each)
                #         if out:
                #             category, color = out["category"], out["color"]
                #             cate_plural = get_plural(category)
                #             question = Q.format(Category=cate_plural, Color=color)
                #             assert A == "A2", f"A != A2, A= {A}"
                #             answer = solve_A2(each,color, category)
                #             break
                #         else:
                #             available_qa.remove(qa_pair)
                #             continue
                #     else:
                #         question = Q
                #         assert A == "A4", f"A != A4, A= {A}"
                #         answer = solve_A4(each)
                #         break
            else:
                level = "L2"
                question, concise_answer, answer = get_L2_qa(each)
                # available_qa = L2_QA
                # flag1 = True
                # flag2 = True
                # while True:
                #     qa_pair = random.choice(available_qa)
                #     Q = qa_pair["Q"]
                #     A = qa_pair["A"]
                #     if "type2" in A:
                #         subtraction = True 
                #     else:
                #         subtraction = False
                #     ans_func = SOLVER_REGISTRY[A]
                #     if "{Color1}" in Q:
                #         colors = get_random_2color(each)
                #         if colors:
                #             color1, color2 = colors
                #             question = Q.format(Color1 = color1, Color2 = color2)
                #             answer = ans_func(each, color1, color2, return_subtraction = subtraction)
                #             break
                #         else:
                #             available_qa = L2_QA[3:]
                #             flag1 = False
                #     elif "{Category1}" in Q:
                #         categories = get_random_2category(each)
                #         if categories:
                #             category1, category2 = categories
                #             cate1_plural = get_plural(category1)
                #             cate2_plural = get_plural(category2)
                #             question = Q.format(Category1 = cate1_plural, Category2 = cate2_plural)
                #             answer = ans_func(each, category1, category2, return_subtraction=subtraction)
                #             break
                #         else:
                #             available_qa = L2_QA[:3]
                #             flag2 = False
                #     if not flag1 and not flag2:
                #         print(f"L2 is not feasible!!!!! {each['graph_id']}, {each['graph_info']['count_spec']}")
                                            
        count += 1
        image_path = os.path.join(args.data_dir, f"rank{rank}",  "images", f"{idx}.jpg")
        assert os.path.exists(image_path), f"not exist path:{image_path}"
        
        dataset.append([
        {"difficulty": level},
        {
        "role": "user",
        "content": [
            {
                "type": "image", 
                "image": image_path,
            },
            {"type": "text", "text": question}
        ]
        },
        {
        "role": "assistant",
        "content": [
            {
                "type": "text",
                "text": answer
            }
        ]
        },
        {
            "concise_answer": concise_answer
        }
        ])
    outpath = os.path.join(args.data_dir, f"train_{args.scene}_v2.json")
    
    with open(outpath, 'w') as f:
        json.dump(dataset, f, indent = 4)
    print(f"End: write dataset({len(dataset)}) into {outpath}")