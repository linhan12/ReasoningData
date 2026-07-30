import json
import os

from generate_text_question import *


QA_dict = {
    "What's the word written in the red bounding box?": "A1",
    "Is the word in the red bounding box pure Chinese, pure English or others?": "A3",
    "What's the word in the image?": "A2",
    "What texts can be seen in the image? List all words.": "A4",
    "What are the English words in the image? List all words.": "A5",
    "What is the longest word shown in the image?": "A6",
    "What are the Chinese words in the image? List all words.": "A7",
    "What are the pure numeric words in the image? List all words.": "A8",
    "What are the mixed words containing numbers in the image? List all words.": "A9"
}

if __name__ == "__main__":
    graph_map = json.load(open("/mnt/petrelfs/linhan/datasets/NativeAble_TextRec/text_plus_bg/graph_map_new.json", 'r'))
    data = json.load(open("/mnt/petrelfs/linhan/datasets/NativeAble_TextRec/text_plus_bg/train_text_new_filtered_4300.json"))
    
    for each in data:
        for g in graph_map:
                if g["image_path"] == each[1]["content"][0]["image"]:
                    break
        question = each[1]["content"][1]["text"] 
        if each[0]["difficulty"] == "L1":
            if question == "What's the word written in the red bounding box?":
                answer = solve_A1_prec(g)
            elif question == "What's the word in the image?":
                answer = solve_A2_prec(g)
            elif question == "Is the word in the red bounding box pure Chinese, pure English or others?":
                answer = solve_A3_prec(g)
            else:
                print(f"unmatched question: {question}")
        elif each[0]["difficulty"] == "L2":
            answer = solve_A4_prec(g)
        elif each[0]["difficulty"] == "L3":
            if question == "What are the English words in the image? List all words in ascending order based on the Unicode code point value.":
                answer = solve_A5_prec(g)
            elif question == "What is the longest word shown in the image?":
                answer = solve_A6_prec(g)
            elif question == "What are the Chinese words in the image? List all words in ascending order based on the Unicode code point value.":
                answer = solve_A7_prec(g)
            elif question == "What are the pure numeric words in the image? List all words in ascending order based on the Unicode code point value.":
                answer = solve_A8_prec(g)
            elif question=="What are the mixed words containing numbers in the image? List all words in ascending order based on the Unicode code point value.":
                answer = solve_A9_prec(g)
            else:
                print(f"unmatched question:{question}")
        else:
            
            if "English" in question and "Chinese" not in question:
                answer = solve_A11_prec(g)
            elif "Chinese" in question and "English" not in question:
                answer = solve_A12_prec(g)
            elif "English" in question and "Chinese" in question:
                answer = solve_A13_prec(g)
            else:
                answer = solve_A10_prec(g)
        each[2]["content"][0]["text"] = answer
    new_path = "/mnt/petrelfs/linhan/datasets/NativeAble_TextRec/text_plus_bg/train_text_new_filtered_4300_cot_0325.json"
    with open(new_path, 'w') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)