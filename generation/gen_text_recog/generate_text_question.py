import json
import os
import random 
import re

L1_QA = [
    # boundingbox文本识别
    {"Q": "What's the word written in the red bounding box?", "A": "A1"}, # >1 text in the image?
    {"Q": "Is the word in the red bounding box pure Chinese, pure English or others?", "A": "A3"}, # >1 text
    {"Q": "What's the word in the image?", "A": "A2"}, # only 1 text
]

# 全图识别
L2_QA = [
    {"Q": "What texts can be seen in the image? List all words.","A": "A4"},
]
# 条件化文字识别
L3_QA = [
    {"Q": "What are the English words in the image? List all words.", "A": "A5"},
    {"Q": "What is the longest word shown in the image?", "A": "A6"},
    {"Q": "What are the Chinese words in the image? List all words.", "A": "A7"},
    {"Q": "What are the pure numeric words in the image? List all words.", "A": "A8"},
    {"Q": "What are the mixed words containing numbers in the image? List all words.", "A": "A9"},
]
# 计数
L4_QA = [
    {"Q": "How many words are shown in the image?", "A": "A10"},
    {"Q": "How many English words are shown in the image?", "A": "A11"},
    {"Q": "How many Chinese words are shown in the image?", "A": "A12"},
    {"Q": "Are there more Chinese words than English words in the image?", "A": "A13"}
]


def solve_A1(info_map):
    assert info_map["bbox_text"] is not None, "Assert: bbox_text is None!!!"
    answer = "The text in the bounding box is: " + info_map["bbox_text"] + '.'
    answer += f"\nFinal answer: {{{info_map['bbox_text']}}}"
    return answer

def solve_A1_prec(info_map):
    # observation-> conclusion
    assert info_map["bbox_text"] is not None, "Assert: bbox_text is None!!!"
    if len(info_map["bbox_text"]) == 1:
        answer = "The word in the bounding box is: " + info_map["bbox_text"][0] + f".\nSo the answer is {info_map['bbox_text'][0]}."
    else:
        answer = "The words in the bounding box are: " + info_map["bbox_text"] + f".\nSo the answer is {info_map['bbox_text']}."

    return answer

def solve_A2(info_map):
    assert len(info_map["success_text"]) == 1, "Assert: more than one text in the image!!!"
    answer = info_map["success_text"][0]
    answer = f"The text in the image is '{answer}'. \nFinal answer: {{{info_map['success_text'][0]}}}"
    return answer

def solve_A2_prec(info_map):
    # observation-> conclusion
    assert len(info_map["success_text"]) == 1, "Assert: more than one text in the image!!!"
    answer = "The word is "+info_map["success_text"][0]+"." + f"\nSo the answer is '{info_map['success_text'][0]}'."
    return answer

def contain_ch(text):
    ch_pattern = re.compile(r'[\u4e00-\u9fff]+')  # 基本汉字范围
    contain_ch = bool(ch_pattern.search(text))
    return contain_ch

def pure_en(text):
    en_pattern = r'^[a-zA-Z\s-]+$'
    only_en = bool(re.match(en_pattern, text))
    return only_en

def is_digits_only(text):
    if text is None:
        return False
    return text.isdigit()

def is_mix_number(text):
    pattern = r'[0-9]'
    contain_num = re.search(pattern, text)
    if contain_num and not text.isdigit():
        return True
    else:
        return False
    
def solve_A3(info_map):
    
    """检查字符串是否包含中文字符"""
    
    text = info_map["bbox_text"]
    
    answer = f"The text in the red bounding box is {text}."
    if contain_ch(text):
        answer += " It consists only of Chinese characters, so the answer is pure Chinese. \nFinal answer: {Chinese}"
        
    elif pure_en(text):
        answer += " It consists only of English letters, so the answer is pure English. \nFinal answer: {English}"
    else:
        answer += " It is not purely Chinese or purely English, so the answer is others. \nFinal answer: {Others}"
          
    return answer
def solve_A3_prec(info_map):
    # observation -> classification -> conclusion
    """检查字符串是否包含中文字符"""
    #  识别 判断 结论
    text = info_map["bbox_text"]
    
    answer = f"The text in the red bounding box is {text}.\n"
    if contain_ch(text):
        answer += " It consists only of Chinese characters.\nThe answer is pure Chinese."
        
    elif pure_en(text):
        answer += " It consists only of English letters.\nSo the answer is pure English."
    else:
        answer += " It is not purely Chinese or purely English.\nSo the answer is others."
          
    return answer

def solve_A4(info_map):
    ans_str = ', '.join(sorted(info_map['success_text']))
    if len(info_map['success_text']) > 1:
        answer = "The texts can be seen in the image are: " + ans_str +"."
    else:
        answer = "The text can be seen in the image is: " + ans_str +"."
    answer += f"\nFinal answer:{{{ans_str}}}"
    return answer
    
def solve_A4_prec(info_map):
# observation -> conclusion
    answer = f"The visible words in the image are {info_map['success_text']}.\n"
    answer += "So the answer is "+ ', '.join(sorted(info_map['success_text'])) + "."
    return answer

def solve_A5(info_map):
    output = []
    answer = ""
    for text in info_map["success_aug_text"]:
        if pure_en(text):
            output.append(text)
            answer += f"'{text}' is a pure English word."
        else:
            answer += f"'{text}' is not an English word."
    if len(output) == 0:
        inexist_tmp = ["No English word in the image, so the answer is 0.", "No English words are visible in the image, so the answer is 0."]
        answer += random.choice(inexist_tmp) + "\nFinal answer: {Not exist}"
    output = sorted(output)
    if len(output) == 1:
        answer +=  f"Therefore, the English word in the image is: '{output[0]}'. \nFinal answer: {{{output[0]}}}"
    else:
        answer += f"Therefore, the English words in the image are: {', '.join(output)}.\nFinal answer:{{{', '.join(output)}}}"
    return answer

def solve_A5_prec(info_map):
    # observation -> classification -> conclusion
    output = []
    answer = f"The visible words in the image are {info_map['success_aug_text']}.\n"
    for text in info_map["success_aug_text"]:
        if pure_en(text):
            output.append(text)
            answer += f"'{text}' is a pure English word."
        else:
            answer += f"'{text}' is not an English word."
    if len(output) == 0:
        inexist_tmp = ["No English word in the image.\nSo the answer is None.", "No English words are visible in the image.\nSo the answer is None."]
        answer += random.choice(inexist_tmp)
        return answer
    output = sorted(output)
    if len(output) == 1:
        answer +=  f"\nTherefore, the English word visible in the image is: '{output[0]}'."
    else:
        answer += f"\nTherefore, the English words visible in the image are: {', '.join(output)}."  +"."
    return answer
     
def solve_A6(info_map):
    text = info_map["success_aug_text"]
    
    if len(text) == 1:
        answer = f"There is exactly one word in the image: {text}. Thus the longest word is {text}. \nFinal answer:{{{text}}}"
    else:
        answer = f"The words in the image are: {', '.join(text)}."
        sort_text = sorted(info_map["success_aug_text"], key=lambda word: len(word), reverse=True)
        if len(sort_text[0]) == len(sort_text[1]):
            print(f"more than on longest word!!:{sort_text}")
            return False
        print("exactly one longest word")
        answer += f"The longest word is {sort_text[0]}. \nFinal answer:{{{sort_text[0]}}}"
    return answer

def solve_A6_prec(info_map):
    # observation -> comparison -> conclusion
    text = info_map["success_aug_text"]
    if len(text) == 1:
        answer = f"There is exactly one word in the image: {text[0]}.\n Thus the longest word is {text[0]}.\nSo the answer is {text[0]}"
    else:
        answer = f"The words in the image are: {', '.join(text)}.\n"
        sort_text = sorted(info_map["success_aug_text"], key=lambda word: len(word), reverse=True)
        if len(sort_text[0]) == len(sort_text[1]):
            print(f"more than on longest word!!:{sort_text}")
            return False
        print("exactly one longest word")
        answer += f"Among the visible words, '{sort_text[0]}' has the longest length.\nSo the answer is '{sort_text[0]}'."
    return answer

def solve_A7(info_map):
    output = []
    answer = "Let's check each word in the image and look for Chinese words."
    for text in info_map["success_aug_text"]:
        if contain_ch(text):
            output.append(text)
            answer += f" '{text}' is a Chinese word."
        else:
            answer += f" '{text}' is not a Chinese word."
    if len(output) == 0:
        inexist_tmp = ["There is no Chinese word in the image.", "The image contains no Chinese words."]
        answer += random.choice(inexist_tmp)+ "\nFinal answer: {None}"
        return answer
    sorted_output = sorted(output)
    sorted_output_str = ", ".join(sorted_output)
    answer += " Thus all the Chinese words in the image: " + sorted_output_str
    answer += f"\nFinal answer: {{{sorted_output_str}}}"
    return answer

def solve_A7_prec(info_map):
    # observation -> classification -> conclusion
    output = []
    # answer = "Let's check each word in the image and look for Chinese words."
    answer = f"The visible words in the image are {info_map['success_aug_text']}.\n"
    for text in info_map["success_aug_text"]:
        if contain_ch(text):
            output.append(text)
            answer += f" '{text}' is a Chinese word."
        else:
            answer += f" '{text}' is not a Chinese word."
    if len(output) == 0:
        inexist_tmp = ["No Chinese word visible in the image.\nSo the answer is None.", "No Chinese words are visible in the image.\nSo the answer is None."]
        answer += random.choice(inexist_tmp)
        return answer
    sorted_output = sorted(output)
    sorted_output_str = ", ".join(sorted_output)
    answer += "\nThus all the Chinese words in the image: " + sorted_output_str +"."
    # answer += f"\nFinal answer: {{{sorted_output_str}}}"
    return answer
    
def solve_A8(info_map):
    output = []
    answer = "Let's check each word in the image and look for pure numeric words."

    for text in info_map["success_aug_text"]:
        if is_digits_only(text):
            output.append(text)
            answer += f" '{text}' is a pure numeric word."
        else:
            answer += f" '{text}' is not a pure numeric word."
    if len(output) == 0:
        inexist_tmp = ["There is no pure numeric word in the image.", "The image contains no pure numeric words."]
        answer += random.choice(inexist_tmp) + "\nFinal answer: {None}"
        return answer
    sorted_output = sorted(output)
    sorted_output_str = ", ".join(sorted_output)
    answer += " Thus all the pure numeric words in the image: " + sorted_output_str
    answer += f"\nFinal answer: {{{sorted_output_str}}}"
    
    return answer

def solve_A8_prec(info_map):
    output = []
    answer = "Let's check each word in the image and look for pure numeric words."
    answer = f"The visible words in the image are {info_map['success_aug_text']}.\n"
    for text in info_map["success_aug_text"]:
        if is_digits_only(text):
            output.append(text)
            answer += f" '{text}' is a pure numeric word."
        else:
            answer += f" '{text}' is not a pure numeric word."
    if len(output) == 0:
        inexist_tmp = ["No pure numeric word in the image.\nSo the answer is None.", "No pure numeric words are visible in the image.\nSo the answer is None."]
        answer += random.choice(inexist_tmp) + "\nFinal answer: {0}"
        return answer
    sorted_output = sorted(output)
    sorted_output_str = ", ".join(sorted_output)
    answer += "\nThus all the pure numeric words visible in the image: " + sorted_output_str +"."
    # answer += f"\nFinal answer: {{{sorted_output_str}}}"
    
    return answer
    
def solve_A9(info_map):
    output = []
    answer = "Let's check each word in the image and look for mixed words containing numbers."
    for text in info_map["success_aug_text"]:
        if is_mix_number(text):
            output.append(text)
            answer += f" '{text}' is a mixed word."
        else:
            answer += f" '{text}' is not a mixed word."
    if len(output) == 0:
        inexist_tmp = ["There is no mixed word in the image.", "The image contains no pure mixed words."]
        answer += random.choice(inexist_tmp)
        return answer
    sorted_output = sorted(output)
    sorted_output_str = ", ".join(sorted_output)
    answer += " Thus all the mixed words containing numbers in the image: " + sorted_output_str
    answer += f"\nFinal answer: {{{sorted_output_str}}}"
    
    return answer

def solve_A9_prec(info_map):
    # observation -> classification -> conclusion
    output = []
    answer = "Let's check each word in the image and look for mixed words containing numbers."
    answer = f"The visible words in the image are {info_map['success_aug_text']}.\n"
    for text in info_map["success_aug_text"]:
        if is_mix_number(text):
            output.append(text)
            answer += f" '{text}' is a mixed word."
        else:
            answer += f" '{text}' is not a mixed word."
    if len(output) == 0:
        inexist_tmp = ["No mixed word in the image.\nSo the answer is None.", "No pure mixed words are visible in the image.\nSo the answer is None."]
        answer += random.choice(inexist_tmp)
        return answer
    sorted_output = sorted(output)
    sorted_output_str = ", ".join(sorted_output)
    answer += "\nThus all the mixed words containing numbers visible in the image: " + sorted_output_str +"."
    # answer += f"\nFinal answer: {{{sorted_output_str}}}"
    
    return answer
    
def solve_A10(info_map):
    shown_text = info_map["success_aug_text"]
    answer = "The texts shown in the image are: " + str(shown_text) + "."
    answer += f"So there are {len(shown_text)} texts."
    answer += f"\n Final answer: {{{len(shown_text)}}}"
    return answer

def solve_A10_prec(info_map):
    # observation -> counting -> conclusion
    shown_text = info_map["success_aug_text"]
    answer = "The texts visible in the image are: " + str(shown_text) + ".\n"
    answer += f"By counting the visible words in the image, there are {len(shown_text)} words.\nSo the answer is {len(shown_text)}."
    # answer += f"\n Final answer: {{{len(shown_text)}}}"
    return answer

def solve_A11(info_map):
    output = []
    all_texts = str(info_map["success_aug_text"])
    answer = f"The texts shown in the image are: {all_texts}. We can check each text one by one and count the English words."
    
    for text in info_map["success_aug_text"]:
        if pure_en(text):
            output.append(text)
            answer += f" '{text}' is an English word."

    if len(output) == 0:
        inexist_tmp = ["But there is no English word shown in the image.", "However, the image contains no English words."]
        answer +=  random.choice(inexist_tmp) + "\n Final answer: {0}"
    else:
        answer += f" Therefore, there is {len(output)} English words. \nFinal answer: {{{len(output)}}}"
    return answer

def solve_A11_prec(info_map):
    # observation -> classification -> counting -> conclusion
    output = []
    all_texts = str(info_map["success_aug_text"])
    answer = f"The image contains words: {all_texts}.\n"
    
    for text in info_map["success_aug_text"]:
        if pure_en(text):
            output.append(text)
    if len(output) > 1:
        answer += "By checking the visible words one by one, " + ", ".join(output) + f" are English words.\nSo there are {len(output)} English words.\nThe answer is {len(output)}."
    elif len(output) == 1:
        answer += "By checking the visible words one by one, only " + f"'{output[0]}'" + " is English word.\nSo there is 1 English words.\nThe answer is 1."
    else:
        inexist_tmp = ["no English word in the image.\nSo there is 0 English word.\nThe answer is 0.", "there is no English word.\nSo there is 0 English word.\nThe answer is 0."]
        answer += "By checking the visible texts, " + random.choice(inexist_tmp)
    
    return answer

def solve_A12(info_map):
    output = []
    all_texts = str(info_map["success_aug_text"])
    answer = f"The texts shown in the image are: {all_texts}. Now we need to check each text one by one and count the Chinese words."

    for text in info_map["success_aug_text"]:
        if contain_ch(text):
            output.append(text)
            answer += f" '{text}' is a Chinese word."
    if len(output) == 0:
        inexist_tmp = ["But there is no Chinese word in the image.", "However, the image contains no Chinese words."]
        answer += random.choice(inexist_tmp) + "\n Final answer: {0}"
    else:
        answer += f" Therefore, there is {len(output)} Chinese words. \nFinal answer: {{{len(output)}}}"
    return answer
def solve_A12_prec(info_map):
    # observation -> classification -> counting -> conclusion
    output = []
    all_texts = str(info_map["success_aug_text"])
    answer = f"The visible words are: {all_texts}."
    answer += "\n"
    for text in info_map["success_aug_text"]:
        if contain_ch(text):
            output.append(text)
            
    if len(output) > 1:
        answer += "By checking the visible words one by one, " + ", ".join(output) + f" are Chinese words.\nSo there are {len(output)} Chinese words.\nThe answer is {len(output)}"
    elif len(output) == 1:
        answer += "By checking the visible words one by one, only " + f"'{output[0]}'" + " is Chinese word.\nSo there is 1 Chinese words.\n The answer is 1."
    else:
        inexist_tmp = ["no Chinese word in the image.\nSo there is 0 Chinese word.\n", "there is no Chinese word.\nSo there is 0 Chinese word.\n"]
        answer += "By checking the visible texts, " + random.choice(inexist_tmp) + "The answer is 0."
    return answer

def solve_A13(info_map):
    ch = []
    en = []
    all_texts = str(info_map["success_aug_text"])
    answer = f"The texts shown in the image are: {all_texts}. Now we need to check each text and count the English words and Chinese words separately."

    for text in info_map["success_aug_text"]:
        if contain_ch(text):
            ch.append(text)
            answer += f" '{text}' is a Chinese word."
        elif pure_en(text):
            en.append(text)
            answer += f" '{text}' is an English word."
    answer += f" Let's count Chinese words and English words now."
    if len(ch) == 0:
        answer += " There is no Chinese word,"
    elif len(ch) == 1:
        answer += " There is exactly one Chinese word,"
    else:
        answer += f" There are {len(ch)} Chinese words,"
    if len(en) == 0:
        answer += " while there is no English word."
    elif len(en) == 1:
        answer += " while there is exactly one English word."
    else:
        answer += f" while there are {len(ch)} English words."
   
    if len(ch) > len(en):
        answer += " Therefore there are more Chinese words than English words in the image.\n Final answer: {Yes}"
    else:
        answer += " So there are more English words than Chinese words in the image.\n Final answer: {No}"
    return answer

def solve_A13_prec(info_map):
    # observation -> classification -> counting+comparing -> conclusion
    ch = []
    en = []
    all_texts = str(info_map["success_aug_text"])
    answer = f"The visible words in the image are: {all_texts}."
    answer += "\n"
    for text in info_map["success_aug_text"]:
        if contain_ch(text):
            ch.append(text)
            # answer += f" '{text}' is a Chinese word."
        elif pure_en(text):
            en.append(text)
            # answer += f" '{text}' is an English word."
    # answer += f" Let's count Chinese words and English words now."
    if len(ch) == 0:
        answer += "By checking each word, no Chinese word exists "
        count_ch = "no Chinese word"
    elif len(ch) == 1:
        answer += f"By checking each word, only '{ch}' is a Chinese word "
        count_ch = "exactly 1 Chinese word"
    else:
        answer += f"By checking each word, {', '.join(ch)} are Chinese word "
        count_ch = f"{len(ch)} Chinese words"
        
    if len(en) == 0:
        answer += "and no English word exists."
        count_en = "no English word"
    elif len(en) == 1:
        answer += f"and '{en}' is an English word."
        count_en = "exactly 1 English word"
    else:
        answer += f"and {', '.join(en)} are English words."
        count_en = f"{len(en)} English words"
    answer += "\n"
    
    answer += f"The image contains {count_ch} and {count_en}."
    if len(ch) > len(en):
        answer += " So there are more Chinese words than English words.\nThe answer is yes."
    elif len(ch) < len(en):
        answer += " So there are more English words than Chinese words in the image.\nThe answer is no."
    else:
        answer += " So there are as many English words as Chinese words.\nThe answer is no."   
    return answer


SOLVER_REGISTRY = {
    "A1": solve_A1,
    "A2": solve_A2,
    "A3": solve_A3,
    "A4": solve_A4,
    "A5": solve_A5,
    "A6": solve_A6,
    "A7": solve_A7,
    "A8": solve_A8,
    "A9": solve_A9,
    "A10": solve_A10,
    "A11": solve_A11,
    "A12": solve_A12,
    "A13": solve_A13,
 
}

if __name__ == "__main__":
    dataset_dir = "/mnt/petrelfs/linhan/datasets/SelfGen_TextRec/text_plus_bg/"
    map_path = os.path.join(dataset_dir, "graph_map_L4.json")
    graph_map = json.load(open(map_path, 'r'))
    dataset = []
    for info_map in graph_map:
        diff = info_map["difficulty"]
        if diff == "L1":
            if len(info_map["success_text"]) > 1:
                qa_pair = random.choice(L1_QA[:2])
            else:
                qa_pair = L1_QA[-1]
        elif diff == "L2":
            qa_pair = L2_QA[0] 
        elif diff == "L3":
            qa_pair = random.choice(L3_QA)  
        elif diff == "L4":
            qa_pair = random.choice(L4_QA)
            
        image_path = info_map["image_path"]
        Q = qa_pair["Q"]
        
        answer_func = SOLVER_REGISTRY[qa_pair["A"]]
        
        A = answer_func(info_map)
        if not A:
            for _ in range(5):
                qa_pair = random.choice(L3_QA)
                Q = qa_pair["Q"]
                answer_func = SOLVER_REGISTRY[qa_pair["A"]]
                A = answer_func(info_map)
                if A:
                    break
        if not A:
            print("skip this image")
            continue
        if not A.endswith('.'):
            A = A + "."
        dataset.append([
            {"difficulty": diff},
            {
            "role": "user",
            "content": [
                {
                    "type": "image", 
                    "image": image_path,
                },
                {"type": "text", "text": Q}
            ]
            },
            {
            "role": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": A
                }
            ]
            }
        ])
    result_path = os.path.join(dataset_dir, "train_text_L4.json")
    with open(result_path, 'w') as f:
        json.dump(dataset, f, ensure_ascii=False, indent = 4)
    print(f"successfully write data into {result_path}")
        

