# main.py
import json
import os
from tqdm import tqdm
from vlm_describer import VLMDescriber
from description_cleaner import DescriptionCleaner
from cot_builder import CoTBuilder
from config import Config

def extract_target_desc(question, metadata):
    """
    从 question 和 metadata 提取 target description。
    例如 "How many blue boxes are there?" -> "blue boxes"
    优先用 metadata 字段(如果有 color 和 class),否则用正则从 question 提取。
    """
    import re
    # 优先 metadata
    if "target_class" in metadata:
        cls = metadata["target_class"]
        color = metadata.get("target_color", "")
        return f"{color} {cls}".strip()
    # fallback: 从 question 提取
    m = re.search(r"how many (.+?) (?:are there|is there|do you see)", question, re.I)
    if m:
        return m.group(1).strip()
    return "items"

def process_one_sample(sample, describer, cleaner, builder, task_type):
    """
    处理一条样本,返回新的训练样本(或 None 如果失败)。
    """
    try:
        # 解析原样本结构(根据你的实际数据格式调整)
        image_path = sample[1]["content"][0]["image"]
        question = sample[1]["content"][1]["text"]
        ground_truth = sample[3]["concise_answer"]
        difficulty = sample[0]["difficulty"]
        
        if task_type == "counting":
            target_desc = extract_target_desc(question, sample)
            
            # Step 1: VLM 生成描述
            raw_description = describer.describe(
                image_path, 
                task_type="counting",
                target_desc=target_desc,
            )
            
            # Step 2: 清洗
            cleaned = cleaner.clean(raw_description)
            
            # Step 3: 拼接 CoT
            cot = builder.build(
                task_type="counting",
                ground_truth=ground_truth,
                vlm_description=cleaned if cleaner.is_valid(cleaned) else None,
                target_desc=target_desc,
            )
            
            # Step 4: 长度检查
            if len(cot) < Config.MIN_COT_LENGTH:
                # 兜底再保底:用 fallback 模板
                cot = builder.build_counting_cot_fallback(target_desc, ground_truth)
            
            # Step 5: 构造 SFT 样本
            return {
                "difficulty": difficulty,
                "image_path": image_path,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": image_path},
                            {"type": "text", "text": question},
                        ],
                    },
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": cot}],
                    },
                ],
                "concise_answer": ground_truth,
                "raw_vlm_description": raw_description,  # 保留以便调试
                "cleaned_description": cleaned,
            }
    except Exception as e:
        print(f"Failed on {sample.get('image_path', 'unknown')}: {e}")
        return None
# main.py 处理函数
def process_one_sample(sample, describer, cleaner, builder):
    try:
        # Step 1: 生成描述(可能是 1 个或 2 个)
        raw_descs = describer.describe_for_sample(sample)
        
        # Step 2: 清洗每个描述
        cleaned_descs = {}
        for key, desc in raw_descs.items():
            cleaned = cleaner.clean(desc)
            if cleaner.is_valid(cleaned):
                cleaned_descs[key] = cleaned
            # 失败的就不放进去,builder 自动走 fallback
        
        # Step 3: 构造 CoT
        cot = builder.build(sample, vlm_descriptions=cleaned_descs)
        
        # Step 4: 长度 sanity check
        if len(cot) < Config.MIN_COT_LENGTH:
            print(f"Warning: short CoT ({len(cot)} chars) for {sample.get('image_path')}")
        
        # Step 5: 构造 SFT 样本
        return {
            "qa_type": sample["qa_type"],
            "image_path": sample["image_path"],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": sample["image_path"]},
                        {"type": "text", "text": sample["question"]},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": cot}],
                },
            ],
            "answer": sample["answer"],
            "_debug_raw_descs": raw_descs,
            "_debug_cleaned_descs": cleaned_descs,
        }
    except Exception as e:
        print(f"Failed on {sample.get('image_path', 'unknown')}: {e}")
        import traceback; traceback.print_exc()
        return None
    
def load_existing_outputs(path):
    """支持断点续跑"""
    if not os.path.exists(path):
        return set()
    seen = set()
    with open(path) as f:
        for line in f:
            try:
                obj = json.loads(line)
                seen.add(obj["image_path"])
            except:
                pass
    return seen

def main():
    # 初始化
    print("Loading VLM...")
    describer = VLMDescriber(Config.VLM_MODEL_PATH, Config.DEVICE)
    cleaner = DescriptionCleaner()
    builder = CoTBuilder()
    
    # 加载已处理的(断点续跑)
    done = load_existing_outputs(Config.OUTPUT_SFT_DATA)
    print(f"Already processed: {len(done)}")
    
    # 加载原始 metadata
    samples = []
    if Config.INPUT_METADATA.endswith(".jsonl"):
        with open(Config.INPUT_METADATA) as f:
            for line in f:
                samples.append(json.loads(line))
    elif Config.INPUT_METADATA.endswith(".json"):
        samples = json.load(open(Config.INPUT_METADATA))
    
    
    print(f"Total samples: {len(samples)}, to process: {len(samples) - len(done)}")
    
    # 处理并写入(每条立即 flush,防止崩溃丢数据)
    with open(Config.OUTPUT_SFT_DATA, "a") as f_out:
        for sample in tqdm(samples):
            if "image_path" in sample:
                image_path = sample.get("image_path")
            else:
                image_path = sample[1]["content"][0]["image"]
            if image_path in done:
                continue
            
            result = process_one_sample(sample, describer, cleaner, builder)
            if result is not None:
                f_out.write(json.dumps(result, ensure_ascii=False) + "\n")
                f_out.flush()
    
    print(f"Done. Output: {Config.OUTPUT_SFT_DATA}")

if __name__ == "__main__":
    main()