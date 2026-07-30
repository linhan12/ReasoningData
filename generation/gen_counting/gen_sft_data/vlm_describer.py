import json
# VLM 生成位置描述 + 模板包装
import os 
# vlm_describer.py
import torch
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from PIL import Image

class VLMDescriber:
    def __init__(self, model_path, device="cuda"):
        self.device = device
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        self.processor = AutoProcessor.from_pretrained(model_path)
    
    def _build_prompt_counting(self, target_desc):
        """
        关键设计:
        1. 明确说"不要数总数",只描述位置
        2. 给出输出格式示例,引导模型按列表方式输出
        3. 禁止使用数字总结
        """
        return (
            f"Look carefully at this image and describe the locations of "
            f"each {target_desc} you can see. For each one, mention:\n"
            f"- Its rough position (e.g., top-left, center, bottom-right)\n"
            f"- Any nearby or adjacent objects\n"
            f"- Its appearance (size, shade, distinguishing features)\n\n"
            f"IMPORTANT RULES:\n"
            f"1. Describe each {target_desc} on a separate line starting with '- '\n"
            f"2. DO NOT count or give a total number\n"
            f"3. DO NOT use phrases like 'there are N' or 'I count N'\n"
            f"4. Keep your description concise — one line per object, "
            f"   no more than 20 words per line\n"
            f"5. Just describe what you observe, location by location\n\n"
            f"Begin your description:"
        )
    
    def _build_prompt_graph(self, question_context):
        return (
            f"Look at this graph/diagram carefully. Describe what you observe:\n"
            f"- List the nodes/elements you can identify and their rough positions\n"
            f"- Describe the connections or edges between them\n"
            f"- Note any labels, weights, or arrows\n\n"
            f"IMPORTANT: Only describe what you see. Do not solve the problem "
            f"or give a final answer. Just describe the structure."
        )
    
    def _build_prompt_text(self, region_hint=""):
        return (
            f"Look at the text in this image. {region_hint}\n"
            f"Describe each character or word you can see:\n"
            f"- Mention the visual features of each character (shape, style)\n"
            f"- Note the order from left to right\n\n"
            f"IMPORTANT: Only describe the visual features. Do not give "
            f"the final answer as a complete word/string."
        )
    
    @torch.no_grad()
    def describe(self, image_path, task_type, **kwargs):
        """
        task_type: 'counting' | 'graph' | 'text'
        kwargs: 
          - counting: target_desc (e.g., "blue boxes")
          - graph: question_context
          - text: region_hint
        """
        if task_type == "counting":
            prompt = self._build_prompt_counting(kwargs["target_desc"])
        elif task_type == "graph":
            prompt = self._build_prompt_graph(kwargs.get("question_context", ""))
        elif task_type == "text":
            prompt = self._build_prompt_text(kwargs.get("region_hint", ""))
        else:
            raise ValueError(f"Unknown task_type: {task_type}")
        
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        
        generated_ids = self.model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.3,
            do_sample=True,
            top_p=0.9,
        )
        generated_ids_trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        description = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        
        return description.strip()
    def describe_for_sample(self, sample):
        """
        根据 qa_type 决定要生成几个描述。
        L1: 一个描述(主目标)
        L2: 两个描述(group_a 和 group_b)
        """
        qa_type = sample["qa_type"]
        image_path = sample["image_path"]
        
        if qa_type == "A1":
            target = sample["target_category"]
            desc = self.describe(image_path, "counting", target_desc=target)
            return {"main": desc}
        
        elif qa_type == "A2":
            target = f"{sample['target_color']} {sample['target_category']}"
            desc = self.describe(image_path, "counting", target_desc=target)
            return {"main": desc}
        
        elif qa_type == "A3":
            target = f"{sample['target_color']} items"
            desc = self.describe(image_path, "counting", target_desc=target)
            return {"main": desc}
        
        elif qa_type in ("A5", "A5_type1", "A5_type2"):
            target_a = f"{sample['color1']} items"
            target_b = f"{sample['color2']} items"
            desc_a = self.describe(image_path, "counting", target_desc=target_a)
            desc_b = self.describe(image_path, "counting", target_desc=target_b)
            return {"group_a": desc_a, "group_b": desc_b}
        
        elif qa_type in ("A6", "A6_type1", "A6_type2"):
            target_a = sample["category1"]
            target_b = sample["category2"]
            desc_a = self.describe(image_path, "counting", target_desc=target_a)
            desc_b = self.describe(image_path, "counting", target_desc=target_b)
            return {"group_a": desc_a, "group_b": desc_b}

