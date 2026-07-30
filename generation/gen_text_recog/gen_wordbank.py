from wordfreq import top_n_list, zipf_frequency
import random
import re
from nltk.corpus import wordnet as wn


def contains_chinese(text):
    return any('\u4e00' <= c <= '\u9fff' for c in text)

def valid_en_word(w):
    return (
        w.isalpha()
        and 1 < len(w) <= 20
        and w.islower()
    )

def valid_zh_word(w):
    return (
        contains_chinese(w)
        and 2 <= len(w) <= 6
    )

# nltk wordnet
def rare_en_words():
    rare_words = set()
    for syn in wn.all_synsets():
        for lemma in syn.lemmas():
            rare_words.add(lemma.name())
    return list(rare_words)

def build_numbers(n=5000):
    nums = set()
    for _ in range(n):
        nums.add(str(random.randint(0, 9999)))
        nums.add(f"{random.randint(1,99)}%")
        nums.add(f"{random.randint(1,256)}GB")
        nums.add(f"v{random.randint(1,5)}.{random.randint(0,9)}")
        nums.add(f"{random.randint(1,24)}/7")

    number = [x for x in nums if x.isdigit()]
    num_mix = [x for x in nums if not x.isdigit()]

    print(f"[NUM] pure={len(number)}, "
          f"mix={len(num_mix)}")
    return number, num_mix

# def build_chinese_from_file(path):
#     with open(path, "r", encoding="utf-8") as f:
#         words = [line.strip() for line in f]

#     zh_words = [
#         w for w in words if valid_zh_word(w)
#     ]

#     print(f"[ZH] words={len(zh_words)}")

# CC-CEDICT词库
def extract_zh_words_from_cedict(path):
    words = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.strip().split(" ")
            if len(parts) >= 2:
                simplified = parts[1]
                if 2 <= len(simplified) <= 6:
                    words.add(simplified)
    return list(words)

# THUOCL清华中文词库
# def load_thuocl(path):
#     with open(path, "r", encoding="utf-8") as f:
#         return [
#             line.split()[0]
#             for line in f
#             if 2 <= len(line.split(' ')[0]) <= 6
#         ]
def load_thuocl(path, thre_freq = 0, thre_num = 0):
    load_data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            # print(line.split(' '))
           
            if len(line.split()) > 2 or len(line.split()) == 0:
                continue
            word, freq = line.split()
            if 2 <= len(word) <= 8:
                if thre_freq:
                    if int(freq) >= thre_freq:
                        load_data.append(word)
                elif thre_num:
                    if len(load_data) < thre_num:
                        load_data.append(word)
                else:
                    load_data.append(word)
    return load_data


en_words = top_n_list("en", 100000)

en_words = [w for w in en_words if valid_en_word(w)]
en_words = [w.replace("_", " ") if "_" in w else w for w in en_words]
print(f"en_words:{len(en_words)}")

rare_words = rare_en_words()
rare_words = [w.replace("_", " ") if "_" in w else w for w in rare_words]

zh_words = extract_zh_words_from_cedict("/mnt/petrelfs/linhan/code/ReasoningData/generation/zh_words/cedict_ts.u8")

path_list = ["/mnt/petrelfs/linhan/code/ReasoningData/generation/zh_words/THUOCL_animal.txt", "/mnt/petrelfs/linhan/code/ReasoningData/generation/zh_words/THUOCL_diming.txt", "/mnt/petrelfs/linhan/code/ReasoningData/generation/zh_words/THUOCL_chengyu.txt"]
zh_words_extend = []
zh_words_extend += load_thuocl(path_list[0], thre_freq=5500)
zh_words_extend += load_thuocl(path_list[1], thre_freq=9400)
zh_words_extend += load_thuocl(path_list[2], thre_num=8000)

number, num_mix = build_numbers()

wordbank = {
    "en_high": en_words[:10000],   # wordfreq top 10k
    "en_mid":  en_words[10000:],   # 10k–100k
    "en_low": rare_words,   # rare words
    "zh_word": zh_words,
    "zh_word_extend": zh_words_extend,
    "numbers": number  ,   # 2024, 3.14
    "numbers_mix": num_mix,   # 1024GB
}

import json
bank_path = "/mnt/petrelfs/linhan/code/ReasoningData/generation/wordbank/wordbank_v1.json"
with open(bank_path, 'w', encoding="utf-8") as f:
    json.dump(wordbank, f, ensure_ascii=False, indent = 4)

print(f"INFO of WORDBANK:\n en_high: {len(wordbank['en_high'])}\n en_mid: {len(wordbank['en_mid'])}\n en_low: {len(wordbank['en_low'])}\n zh_word: {len(wordbank['zh_word'])}\n zh_word_extend: {len(wordbank['zh_word_extend'])}\n numbers: {len(wordbank['numbers'])}\n number_mix: {len(wordbank['numbers_mix'])}")