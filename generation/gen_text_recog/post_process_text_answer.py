import json
import os

# transfer the str type answer into sorted list to prevent 
if __name__ == "__main__":
    path = "/mnt/petrelfs/linhan/datasets/SelfGen_TextRec/text_plus_bg/train_text_new_filtered.json"
    data = json.load(open(path))
    for each in data:
        ans = each[2]["content"][0]["text"]
        if "," in ans and ans.endswith("."):
            ans = ans[:-1]
            ans_list = ans.split(",")
            ans_list = [each for each in ans_list if each]
            sort_ans_list = sorted(ans_list)
            ans = ', '.join(sort_ans_list) + '.'