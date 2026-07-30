"""
Rewrite counting task reasoning using Qwen3-VL-32B-Thinking as teacher model,
running directly with Hugging Face Transformers (no API server needed).

Usage:
    python rewrite_counting_hf.py \
        --input data/counting_original.jsonl \
        --output data/counting_rewritten.jsonl \
        --model-path Qwen/Qwen3-VL-32B-Thinking \
        --batch-size 4 \
        --device-map auto

Requirements:
    pip install torch transformers accelerate pillow tqdm
    # For Qwen-VL support, also install:
    pip install qwen-vl-utils

Input format (JSONL, one sample per line):
    {
        "id": "cnt_00001",
        "image": "/path/to/image.jpg",
        "question": "How many red circles are in the image?",
        "answer": "4",
        "meta": {...}  # optional
    }

Output format (JSONL):
    {
        "id": "cnt_00001",
        "image": "/path/to/image.jpg",
        "question": "...",
        "answer": "4",
        "reasoning": "...",        # cleaned reasoning for SFT
        "raw_thinking": "...",     # raw model output including <think> blocks
        "teacher_model": "Qwen3-VL-32B-Thinking",
        "quality_flags": {...}
    }
"""

import argparse
import json
import logging
import re
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor

try:
    from qwen_vl_utils import process_vision_info
    HAS_QWEN_UTILS = True
except ImportError:
    HAS_QWEN_UTILS = False


# ============================================================================
# Prompt templates (same as API version)
# ============================================================================

SYSTEM_PROMPT = """You are a careful visual reasoning teacher. You will be shown images and counting questions, along with the correct answer. Your task is to construct an authentic step-by-step thinking process that leads to this answer, grounded in real visual observation of the image.

Requirements for your thinking:

1. ESTABLISH A SCAN ORDER. Begin by deciding how you will scan the image: "I'll go row by row from top to bottom", "I'll start from the left and work right", or "I'll scan region by region". Commit to an order before you start counting.

2. SHOW INCREMENTAL COUNTING. As you scan, track the running count explicitly:
   "I see a red circle in the upper left — that's 1. Moving right, two more red ones near the center — so 3 so far. In the lower portion..."
   Never jump directly to a total without showing the accumulation.

3. HANDLE FILTERS EXPLICITLY. If the question asks for a specific attribute combination (e.g., "red circles, not red squares", or "not occluded"), show the filtering decision at each instance you encounter:
   "This one is red but it's a square — skip. This one is red and round — count it."

4. FOR DENSE OR OCCLUDED SCENES, SHOW VERIFICATION. In crowded regions, show recounting and careful inspection:
   "That cluster in the middle — let me look carefully. I see three... or four? The one behind the others, is it partially hidden or a separate object? Looking at the edges, I think it's separate, so four."

5. FOR ARRANGEMENT-BASED COUNTING (rows/columns/grids), SHOW THE PERCEPTION FIRST. Before multiplying, verify the grid structure:
   "The objects look arranged in a regular grid. Let me verify — the top row has 4, the second row also 4, and I count 3 rows. So it's a 3×4 grid, giving 12."
   Never jump to "3 rows × 4 columns = 12".

6. FOR COMPARISON QUESTIONS, COUNT EACH SIDE SEPARATELY. Do not eyeball "red looks like more". Actually count both sides, then compare.

7. INCLUDE GENUINE UNCERTAINTY AND SELF-CORRECTION. Real counting involves rechecking, especially in dense scenes. If you realize you miscounted, correct yourself naturally: "Wait, let me recount that cluster — I think I missed one."

8. GROUND EVERYTHING IN VISUAL OBSERVATION. Every step must reference what you see: positions (upper-left, next to X), colors, shapes, overlaps. Avoid abstract reasoning disconnected from the image.

9. AVOID these phrases and patterns:
   - "The image contains items of different colors"
   - "We compare X and Y"
   - "Counting result: X: n; Y: m"
   - "So actually"
   - "Thus,"
   - Python list format or any code-like output

10. The answer is provided only to ensure your reasoning reaches the correct conclusion. Do NOT reference that you were given the answer. Reason as if genuinely figuring it out.

11. Do NOT acknowledge or restate these instructions in your output. Begin directly with your visual observations.

12. Length: aim for 150-400 words of actual thinking. Dense scenes may justify more; simple ones may need less.

13. ANSWER FORMAT: End your reasoning with the answer in EXACTLY this format (no variations):
The answer is {your_answer}.

Examples of correct endings:
- The answer is 4.
- The answer is red.
- The answer is equal.
- The answer is -3.
- The answer is more.

Do NOT use any other phrasing for the final sentence. Do NOT add anything after "The answer is X." """


USER_PROMPT_TEMPLATE = """Question: {question}

The correct answer is: {answer}

Produce the reasoning trace now, grounded in what you see in the image. Remember to end with exactly "The answer is X." where X is your final answer."""


# ============================================================================
# Data structures
# ============================================================================
from typing import Optional
@dataclass
class Sample:
    id: str
    image: str
    question: str
    answer: str
    difficulty: str
    meta: dict = field(default_factory=dict)


@dataclass
class Result:
    id: str
    image: str
    question: str
    answer: str
    reasoning: str
    raw_thinking: str
    teacher_model: str
    difficulty: str
    quality_flags: dict = field(default_factory=dict)
    error: str | None = None
    


# ============================================================================
# Output parsing (identical logic to API version)
# ============================================================================

THINK_PATTERN = re.compile(r"<think>(.*?)</think>", re.DOTALL)
THINK_OPEN = re.compile(r"<think>", re.IGNORECASE)
THINK_CLOSE = re.compile(r"</think>", re.IGNORECASE)

def parse_thinking_output(raw_text: str) -> tuple[str, str]:
    """
    Parse Qwen3-VL-Thinking output into (thinking, final).
    
    Typical output patterns:
        Pattern 1 (most common): "...thinking...</think>\n\n...final..."
            The chat template pre-injects <think>, so model output starts
            directly with thinking content and ends with </think> before
            the polished final answer.
        Pattern 2: "<think>...thinking...</think>\n\n...final..."
            Both tags present.
        Pattern 3: "...all text..." (no tags)
            Fallback, treat all as final.
    """
    close_match = THINK_CLOSE.search(raw_text)
    if close_match:
        thinking_part = raw_text[:close_match.start()]
        final_part = raw_text[close_match.end():]
        open_match = THINK_OPEN.search(thinking_part)
        if open_match:
            thinking_part = thinking_part[open_match.end():]
        return thinking_part.strip(), final_part.strip()
    
    cleaned = THINK_OPEN.sub("", raw_text).strip()
    return "", cleaned



# def build_reasoning(thinking: str, final: str) -> str:
#     """Build the training-ready reasoning string."""
#     if thinking and len(thinking) >= 50:
#         if _ends_with_answer(thinking):
#             return thinking
#         if final:
#             sentences = [s.strip() for s in re.split(r'[.!?]\s+', final) if s.strip()]
#             answer_keywords = [
#                 "answer is", "final answer", "total is", "count is",
#                 "there are", "there is", "are in total", "in total,",
#             ]
#             for sent in reversed(sentences):
#                 if any(kw in sent.lower() for kw in answer_keywords):
#                     return thinking + " " + sent
#             if sentences and len(sentences[-1]) < 150:
#                 return thinking + " " + sentences[-1]
#         return thinking
#     return final
def build_reasoning(thinking: str, final: str) -> str:
    """
    Build the training-ready reasoning string.
    
    NEVER injects ground_truth — the reasoning must end with whatever
    answer the teacher actually gave. If the teacher's answer is wrong,
    verify_answers.py will catch it downstream.
    """
    
    ANSWER_TAIL = re.compile(r"[Tt]he answer is\s+.+\.\s*$")
    
    if thinking and len(thinking) >= 50:
        # Case 1: thinking already ends with "The answer is X."
        if ANSWER_TAIL.search(thinking):
            return thinking
        
        # Case 2: pull "The answer is X." from final
        if final:
            sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', final) if s.strip()]
            for sent in reversed(sentences):
                if "answer is" in sent.lower():
                    return thinking.rstrip() + " " + sent
        
        # Case 3: no standard ending found — return thinking as-is
        # verify_answers.py will handle extraction with its own rules
        return thinking
    
    # No usable thinking — use final as-is
    return final if final else ""

def _ends_with_answer(text: str) -> bool:
    tail = text[-120:].lower()
    patterns = [
        "the answer is", "the final answer", "so the answer",
        "so there are", "so there is", "in total", "= ",
    ]
    return any(p in tail for p in patterns)


# ============================================================================
# Quality assessment (identical to API version)
# ============================================================================

BAD_PHRASES = [
    "the image contains items of different colors",
    "counting result:",
    "so actually, there are",
    # "thus the answer is",
    "we compare the",
]

GOOD_PHRASES = [
    "let me", "wait", "actually", "looking at", "i see", "i notice",
    "upper", "lower", "left", "right", "top", "bottom",
    "so far", "recount", "check",
]


def assess_quality(reasoning: str, answer: str) -> dict:
    text_lower = reasoning.lower()
    word_count = len(reasoning.split())

    bad_hits = [p for p in BAD_PHRASES if p in text_lower]
    good_hits = sum(1 for p in GOOD_PHRASES if p in text_lower)

    answer_str = str(answer).strip().lower()
    tail = text_lower[-200:]
    answer_mentioned = answer_str in tail if answer_str else False

    spatial_references = sum(
        1 for kw in ["left", "right", "top", "bottom", "upper", "lower",
                     "middle", "center", "corner", "next to", "above", "below"]
        if kw in text_lower
    )

    self_correction = any(
        kw in text_lower for kw in
        ["wait", "let me recount", "actually", "i miscounted",
         "let me check", "recheck", "looking again"]
    )

    flags = {
        "word_count": word_count,
        "too_short": word_count < 60,
        "too_long": word_count > 600,
        "bad_phrase_hits": bad_hits,
        "good_phrase_count": good_hits,
        "spatial_reference_count": spatial_references,
        "has_self_correction": self_correction,
        "answer_mentioned_at_end": answer_mentioned,
        "looks_template": len(bad_hits) >= 2,
    }
    flags["quality"] = _verdict(flags)
        # 检测严重的 GT leakage
    gt_leak_phrases = [
        "the correct answer is",
        "the correct answer should be",
        "but the correct answer",
        "the answer is given",
        "the problem says the answer",
    ]
    text_lower = reasoning.lower()
    leakage_count = sum(text_lower.count(p) for p in gt_leak_phrases)
    flags["has_gt_leakage"] = leakage_count >= 2  # 出现 2 次或以上就算严重
    flags["gt_leakage_count"] = leakage_count
    
    return flags


def _verdict(flags: dict) -> str:
    if flags.get("too_long"):
        return "low"
    if flags.get("has_gt_leakage"):
        return "low"
    if flags["too_short"] or flags["looks_template"]:
        return "low"
    if not flags["answer_mentioned_at_end"]:
        return "suspect"
    if flags["spatial_reference_count"] >= 3 and flags["good_phrase_count"] >= 3:
        return "high"
    return "medium"


# ============================================================================
# Teacher model wrapper
# ============================================================================

class TeacherModel:
    """Qwen3-VL-Thinking running locally via Hugging Face Transformers."""

    def __init__(
        self,
        model_path: str,
        device_map: str = "auto",
        torch_dtype: torch.dtype = torch.bfloat16,
        max_new_tokens: int = 4096,
        temperature: float = 0.7,
        top_p: float = 0.9,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
    ):
        logging.info("Loading model from %s ...", model_path)
        t0 = time.time()

        # Processor handles text tokenization + image preprocessing.
        # min_pixels/max_pixels control image resolution (memory vs detail tradeoff).
        processor_kwargs = {}
        if min_pixels is not None:
            processor_kwargs["min_pixels"] = min_pixels
        if max_pixels is not None:
            processor_kwargs["max_pixels"] = max_pixels

        self.processor = AutoProcessor.from_pretrained(
            model_path, trust_remote_code=True, **processor_kwargs,
        )

        # Use AutoModelForImageTextToText for modern Qwen-VL variants.
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            dtype=torch_dtype,
            device_map=device_map,
            trust_remote_code=True,
            attn_implementation="sdpa",  # or "flash_attention_2" if installed
        )
        self.model.eval()

        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.model_name = Path(model_path).name

        logging.info("Model loaded in %.1fs", time.time() - t0)
        if torch.cuda.is_available():
            mem = torch.cuda.memory_allocated() / 1e9
            logging.info("GPU memory allocated: %.1f GB", mem)

    def _build_messages(self, sample: Sample) -> list[dict]:
        """Build the chat messages structure for a single sample."""
        user_text = USER_PROMPT_TEMPLATE.format(
            question=sample.question, answer=sample.answer,
        )
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": sample.image},
                    {"type": "text", "text": user_text},
                ],
            },
        ]

    def _prepare_image(self, image_path: str) -> Image.Image:
        """Load a single image with error handling."""
        return Image.open(image_path).convert("RGB")

    @torch.inference_mode()
    def generate_batch(self, samples: list[Sample]) -> list[tuple[str, str | None]]:
        """
        Generate reasoning for a batch of samples.
        Returns list of (raw_text, error) tuples, one per input sample.
        """
        # Build messages for each sample
        all_messages = []
        valid_indices = []
        errors = {}  # idx -> error string

        for i, s in enumerate(samples):
            try:
                # Verify image exists and is loadable early
                _ = self._prepare_image(s.image)
                all_messages.append(self._build_messages(s))
                valid_indices.append(i)
            except Exception as e:
                errors[i] = f"image_load_error: {e}"

        if not valid_indices:
            return [("", errors.get(i, "unknown")) for i in range(len(samples))]
        self.processor.tokenizer.padding_side = "left"
        # Render chat templates. For Qwen3-VL-Thinking, the template
        # naturally produces <think>...</think> blocks in the output.
        texts = [
            self.processor.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True,
            )
            for msgs in all_messages
        ]

        # Extract images. Prefer qwen_vl_utils if available (handles edge cases
        # like URL images, multi-image messages, etc.); otherwise load manually.
        if HAS_QWEN_UTILS:
            image_inputs_list = []
            for msgs in all_messages:
                imgs, _ = process_vision_info(msgs)
                image_inputs_list.append(imgs)
        else:
            image_inputs_list = [
                [self._prepare_image(samples[valid_indices[j]].image)]
                for j in range(len(all_messages))
            ]

        # Tokenize and pad. The processor handles both text and image tensors.
        # Note: flattened images list across the batch, matching texts order.
        inputs = self.processor(
            text=texts,
            images=[img for imgs in image_inputs_list for img in imgs],
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self.model.device)

        # Generate. For Thinking models, we want long max_new_tokens because
        # the <think> block can be several hundred to a couple thousand tokens.
        gen_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.temperature > 0,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "pad_token_id": self.processor.tokenizer.pad_token_id
                            or self.processor.tokenizer.eos_token_id,
        }

        try:
            output_ids = self.model.generate(**inputs, **gen_kwargs)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            # Degrade to one-by-one for this batch
            logging.warning("OOM on batch of %d — falling back to size 1",
                            len(valid_indices))
            results = [("", "unknown") for _ in range(len(samples))]
            for idx_in_batch, orig_idx in enumerate(valid_indices):
                single = [samples[orig_idx]]
                r = self.generate_batch(single)[0]
                results[orig_idx] = r
            for idx, err in errors.items():
                results[idx] = ("", err)
            return results

        # Trim off the prompt tokens so we only decode the new output
        # input_lengths = [len(ids) for ids in inputs["input_ids"]]
        # trimmed = [
        #     output_ids[i, input_lengths[i]:]
        #     for i in range(len(valid_indices))
        # ]
        prompt_len = inputs["input_ids"].shape[1]
        trimmed = output_ids[:, prompt_len:]
        decoded = self.processor.batch_decode(
            trimmed, skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )

        # Remove any trailing special tokens (eos, im_end, etc.)
        decoded = [_strip_special_tokens(t) for t in decoded]

        # Assemble results in original order
        results: list[tuple[str, str | None]] = [("", None)] * len(samples)
        for j, orig_idx in enumerate(valid_indices):
            results[orig_idx] = (decoded[j], None)
        for idx, err in errors.items():
            results[idx] = ("", err)

        return results


def _strip_special_tokens(text: str) -> str:
    """Remove common Qwen special tokens that may leak into decoded output."""
    for tok in ["<|im_end|>", "<|endoftext|>", "<|im_start|>"]:
        text = text.replace(tok, "")
    return text.strip()


# ============================================================================
# I/O and resumability
# ============================================================================

def load_samples(input_path: Path, condition = False) -> list[Sample]:
    samples = []
    if input_path.suffix == ".jsonl":
        with open(input_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                
                
                try:
                    obj = json.loads(line)
                    if obj['answer_check']['method'] == 'llm_judge' and not obj['answer_check']['match']:
                        samples.append(Sample(
                            id=str(obj["id"]),
                            image=obj["image"],
                            question=obj["question"],
                            answer=str(obj["answer"]),
                            difficulty=str(obj["difficulty"]),
                            # meta=obj.get("meta", {}),
                        ))
                except (json.JSONDecodeError, KeyError) as e:
                    logging.warning("Skipping malformed line %d: %s", i, e)
    elif input_path.suffix == ".json":
        data = json.load(open(input_path))
        path = str(input_path)
        if "text" in path.lower():
            dataset_name = "text"
        elif "graph_diagram" in path.lower():
            dataset_name = "graph"
        elif "real" in path.lower():
            dataset_name = "countreal"
        elif "geometric_multiply" in path.lower():
            dataset_name = "countgm"
        else:
            dataset_name = "countgeometric"
        print(f"dataset_name:{dataset_name}")
        for idx, each in enumerate(data):
            difficulty = each[0]["difficulty"]
            image = each[1]["content"][0]["image"]
            question = each[1]["content"][1]["text"]
            answer = each[-1]["concise_answer"]
            idn = f"{dataset_name}_{idx}"
            samples.append(Sample(
                        id=idn,
                        image=image,
                        question=question,
                        answer=answer,
                        difficulty = difficulty
                    ))
    return samples


def load_done_ids(output_path: Path) -> set[str]:
    done = set()
    if not output_path.exists():
        return done
    with open(output_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
                if obj.get("error") is None and obj.get("reasoning"):
                    done.add(str(obj["id"]))
            except json.JSONDecodeError:
                continue
    return done


def write_result(fout, result: Result):
    fout.write(json.dumps(asdict(result), ensure_ascii=False) + "\n")
    fout.flush()


# ============================================================================
# Main processing loop
# ============================================================================

def process_all(
    samples: list[Sample],
    teacher: TeacherModel,
    output_path: Path,
    batch_size: int,
    already_done: set[str],
):
    samples_todo = [s for s in samples if s.id not in already_done]
    logging.info(
        "Total: %d | Already done: %d | To process: %d",
        len(samples), len(already_done), len(samples_todo),
    )
    if not samples_todo:
        logging.info("Nothing to do.")
        return

    n_ok, n_low, n_err = 0, 0, 0

    with open(output_path, "a", encoding="utf-8") as fout:
        pbar = tqdm(total=len(samples_todo), desc="Generating")

        for i in range(0, len(samples_todo), batch_size):
            batch = samples_todo[i:i + batch_size]
            try:
                outputs = teacher.generate_batch(batch)
            except Exception as e:
                # Catastrophic batch failure — record errors for all
                logging.error("Batch failed: %s", e)
                outputs = [("", f"batch_error: {e}") for _ in batch]

            for sample, (raw_text, error) in zip(batch, outputs):
                if error:
                    result = Result(
                        id=sample.id, image=sample.image,
                        question=sample.question, answer=sample.answer,
                        reasoning="", raw_thinking="",
                        teacher_model=teacher.model_name,
                        error=error,
                        difficulty=sample.difficulty
                    )
                    n_err += 1
                else:
                    thinking, final = parse_thinking_output(raw_text)
                    reasoning = build_reasoning(thinking, final)
                    flags = assess_quality(reasoning, sample.answer)
                    result = Result(
                        id=sample.id, image=sample.image,
                        question=sample.question, answer=sample.answer,
                        reasoning=reasoning, raw_thinking=raw_text,
                        teacher_model=teacher.model_name,
                        quality_flags=flags,
                        difficulty=sample.difficulty
                    )
                    if flags.get("quality") == "low":
                        n_low += 1
                    else:
                        n_ok += 1
                write_result(fout, result)

            pbar.update(len(batch))
            pbar.set_postfix(ok=n_ok, low=n_low, err=n_err)

        pbar.close()

    logging.info("Done. OK=%d  Low=%d  Err=%d", n_ok, n_low, n_err)


# ============================================================================
# CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Rewrite counting reasoning with Qwen3-VL-Thinking (HF Transformers).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-path", type=str, default="Qwen/Qwen3-VL-32B-Thinking")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="Batch size for generation. Drop if OOM.")
    parser.add_argument("--max-new-tokens", type=int, default=2048,
                        help="Max tokens for the <think>+answer output.")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--device-map", type=str, default="auto",
                        help="HF device_map: 'auto', 'cuda:0', 'balanced', etc.")
    parser.add_argument("--dtype", type=str, default="bfloat16",
                        choices=["bfloat16", "float16"])
    parser.add_argument("--min-pixels", type=int, default=None,
                        help="Min image pixels for processor (e.g., 256*28*28).")
    parser.add_argument("--max-pixels", type=int, default=None,
                        help="Max image pixels. Lower = less memory. "
                             "Try 1280*28*28 for ~1M pixel cap.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Process only first N samples (testing).")
    parser.add_argument("--log-level", type=str, default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args()

    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    if not args.input.exists():
        logging.error("Input not found: %s", args.input)
        sys.exit(1)

    samples = load_samples(args.input)
    if args.limit:
        samples = samples[:args.limit]
        
    logging.info("Loaded %d samples", len(samples))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    already_done = load_done_ids(args.output)

    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    teacher = TeacherModel(
        model_path=args.model_path,
        device_map=args.device_map,
        torch_dtype=dtype,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )

    t0 = time.time()
    process_all(
        samples=samples,
        teacher=teacher,
        output_path=args.output,
        batch_size=args.batch_size,
        already_done=already_done,
    )
    logging.info("Elapsed: %.1f min", (time.time() - t0) / 60)

if __name__ == "__main__":
    main()
