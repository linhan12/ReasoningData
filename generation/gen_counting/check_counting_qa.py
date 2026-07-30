import os
import json
import re 
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor
import torch
import argparse

print(torch.cuda.is_available())
print(torch.__version__)
# default: Load the model on the available device(s)
# model = AutoModelForImageTextToText.from_pretrained(
#     "/mnt/petrelfs/linhan/models/Qwen3-VL-2B-Instruct", dtype="auto", device_map="auto"
# )
# processor = AutoProcessor.from_pretrained("/mnt/petrelfs/linhan/models/Qwen3-VL-2B-Instruct")
#  attn_implementation="flash_attention_2",
model_path = "/mnt/petrelfs/linhan/models/Qwen3-VL-32B-Instruct"
model = AutoModelForImageTextToText.from_pretrained(
   model_path , dtype=torch.bfloat16, attn_implementation="flash_attention_2", device_map="auto"
)
processor = AutoProcessor.from_pretrained(model_path)


def inference_qwen3(prompt, image_path):
    # base64_images = [pil_to_base64(img) for img in images]
    content = []
    
    content.append({"type": "image", "image": image_path})
    content.append({"type":"text", "text": prompt})
    messages = [
    {
        "role": "user",
        "content": content
    }
    ]
    inputs = processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt"
    )
    inputs = inputs.to(model.device)

    # Inference: Generation of the output
    generated_ids = model.generate(**inputs, max_new_tokens=512)
    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    # print(output_text)
    return output_text[0]

def check_answer(question, answer, image):
    prompt = question + f" The answer {{{answer}}} is correct or wrong? Please judege the given answer. Output 'Correct' or 'Wrong'."
    output = inference_qwen3(prompt, image)
    if "correct" in output.lower():
        print(f"correct")
        return True
    elif "wrong" in output.lower():
        print(f"wrong")
        return False
    else:
        print(f"ambiguous check: {output}")
        return False
    
def update_answer(question, image):
    prompt = question + " After reasoning, write the answer in curly braces,  like this: 'Final answer:{{final answer}}'"
    output = inference_qwen3(prompt, image)
    pattern = r"\{(.*?)\}"
    pattern = r"\{([^{}]*)\}"
    try:
        parsed_answer = re.findall(pattern, output)[-1]
    except:
        parsed_answer = None
        pass
    print(f"udate_answer:{parsed_answer}")
    return output, parsed_answer

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--nid", type = int, default = 1)
    args = parser.parse_args()
    nid = args.nid
    print(f"nid:{nid}")
    data_path = "/mnt/petrelfs/linhan/datasets/NativeAble_Counting/real/train_real.json"
    update_path = data_path.replace(".json", f"_l{nid}_update_ans.jsonl")
    only_update_path = data_path.replace(".json", f"_l{nid}_update_ans_only.jsonl")
    data = json.load(open(data_path))
    err_case = []
    print(f"data_num:{len(data)}")
    for i in tqdm(range(len(data))):
        each = data[i]
        if each[0]["difficulty"] == f"L{nid}":
            image = each[1]["content"][0]["image"]
            question = each[1]["content"][1]["text"]
            answer = each[2]["content"][0]["text"].split("Final answer:")[-1].strip()
            check_ans = check_answer(question, answer, image)
            if check_ans:
                pass
            else:
                print("update_answer ing")
                err_case.append(each)
                new_ans, concise_ans = update_answer(question, image)
                data[i][2]["content"][0]["text"] = new_ans
                data[i][3]["concise_answer"] = concise_ans
                print(f" write into update:{data[i]}")
                with open(only_update_path, 'a') as f:
                    f.write(json.dumps(data[i]))
                    f.write('\n')
            with open(update_path, 'a') as f:
                f.write(json.dumps(data[i]))
                f.write('\n')
            
        else:
            continue
    print(f"error_Case:{len(err_case)}")
    for case in err_case:
        print(f"err_image:{case[1]['content'][0]['image']}")