import json
import os
from transformers import AutoModelForImageTextToText, AutoProcessor
import torch
from tqdm import tqdm

print(torch.cuda.is_available())
print(torch.__version__)
# default: Load the model on the available device(s)
# model = AutoModelForImageTextToText.from_pretrained(
#     "/mnt/petrelfs/linhan/models/Qwen3-VL-2B-Instruct", dtype="auto", device_map="auto"
# )
# processor = AutoProcessor.from_pretrained("/mnt/petrelfs/linhan/models/Qwen3-VL-2B-Instruct")
#  attn_implementation="flash_attention_2",
model_path = "/mnt/petrelfs/linhan/models/Qwen3-VL-32B-Thinking"
model = AutoModelForImageTextToText.from_pretrained(
model_path , dtype=torch.bfloat16, attn_implementation="flash_attention_2", device_map="auto"
)
processor = AutoProcessor.from_pretrained(model_path)

def inference(messages):
    
    # Preparation for inference
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    )
    inputs = inputs.to(model.device)

    # Inference: Generation of the output
    generated_ids = model.generate(**inputs, max_new_tokens=2048)
    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    # print(output_text)
    return output_text[0]

def check_box_content_single(image_path, question, answer):
    messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "image", 
                "image": image_path,
            },
            {"type": "text", "text": """Check whether the red bounding box contains overlapping text.
            Output format:
            <answer>YES</answer> or <answer>NO</answer>
            """}
            # {"type": "text", "text": """Check whether the red bounding box contains ONLY ONE complete and readable English word or Chinese word,
            # without any extra characters, partial words, overlapping text, or text from other languages.
            # Output format:
            # <answer>YES</answer> or <answer>NO</answer>
            # """
            # }
            # {"type": "text", "text": "Does the red bounding box contain exactly one compleete English word or Chinese word without any other partial words?"}
            # {"type": "text", "text": "How many complete or partial English words and Chinese words are there in the red bounding box in the image？ Output the final answer in <answer> and </answer>"}
        ]
    }
    ]
    response = inference(messages)
    if "<answer>" in response and "</answer>" in response:
        response = response.split("<answer>")[-1].split("</answer>")[0].strip()
    else:
        print(f"error format:{response}")
        return None
    if response.lower() == "yes":
        return True
    elif response.lower() == "no":
        return False
    return response

def check_partial_visible(image_path):
    messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "image", 
                "image": image_path,
            },
            {"type": "text", "text": """Check whether there is truncated or cropped text.
            Output format:
            <answer>YES</answer> or <answer>NO</answer>
            """}
            # {"type": "text", "text": """Check whether the red bounding box contains ONLY ONE complete and readable English word or Chinese word,
            # without any extra characters, partial words, overlapping text, or text from other languages.
            # Output format:
            # <answer>YES</answer> or <answer>NO</answer>
            # """
            # }
            # {"type": "text", "text": "Does the red bounding box contain exactly one compleete English word or Chinese word without any other partial words?"}
            # {"type": "text", "text": "How many complete or partial English words and Chinese words are there in the red bounding box in the image？ Output the final answer in <answer> and </answer>"}
        ]
    }
    ]
    response = inference(messages)
    if "<answer>" in response and "</answer>" in response:
        response = response.split("<answer>")[-1].split("</answer>")[0].strip()
    else:
        print(f"error format:{response}")
        return None
    if response.lower() == "yes":
        return True
    elif response.lower() == "no":
        return False
    return response

if __name__ == "__main__":
    data_path = "/mnt/petrelfs/linhan/datasets/SelfGen_TextRec/text_plus_bg/train_text.json"
    with open(data_path, 'r') as f:
        data = json.load(f)
    
    for each in tqdm(data):
        assert each[1]["role"] == "user", f"error indexd: {each}"
        image_path = each[1]["content"][0]["image"]
        question = each[1]["content"][1]["text"]
        answer = each[2]["content"][0]["text"]
        if each[0]["difficulty"] == "L1":
            # if "red bounding box" in question:
            #     result = check_box_content_single(image_path, question, answer)
            #     if result:
            #         print(f"result={result}, error_path:{image_path}")
            #         error_path = image_path.replace(".jpg", "_overlap.jpg")
            #         os.rename(image_path, error_path)
            # else:
            #     continue
            pass
        # elif each[0]["difficulty"] == "L3":
        #     result = check_partial_visible(image_path)
        #     if result:  
        #         print(f"result={result}, error_path:{image_path}")
        #         error_path = image_path.replace(".jpg", "_partial.jpg")
        #         os.rename(image_path, error_path)
        #     else:
        #         continue
        elif each[0]["difficulty"] == "L3":
            if not os.path.exists(image_path):
                continue
            index = image_path.split("l3_")[-1].split(".jpg")[0]
            if int(index) < 783:
                continue
            
            result = check_partial_visible(image_path)
            if result:  
                print(f"result={result}, error_path:{image_path}")
                error_path = image_path.replace(".jpg", "_partial.jpg")
                os.rename(image_path, error_path)
            else:
                continue
    
    

    

