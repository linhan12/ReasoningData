"""
Clean GT leakage from teacher-generated reasoning traces.

This script takes a verified JSONL file (output of verify_answers.py) and
applies a second teacher model to remove sentences that leak knowledge of
the ground truth, while preserving all genuine reasoning.

Usage:
    python clean_reasoning.py \
        --input data/counting_verified.jsonl \
        --output data/counting_cleaned.jsonl \
        --cleaner-api-base https://dashscope.aliyuncs.com/compatible-mode/v1 \
        --cleaner-api-key sk-xxx \
        --cleaner-model qwen2.5-32b-instruct \
        --concurrency 8

Strategy:
    1. Classify each sample: keep / clean / discard (based on leakage check
       and answer check from the previous verify step).
    2. Send "clean" samples to the cleaner LLM with a detailed editing prompt.
    3. Validate cleaning output (length, answer preservation, leakage removal).
    4. Keep successful cleanings, mark failures for discard.
    5. Write results with cleaning metadata.

Requires samples to have `leakage_check` and `answer_check` fields.
"""

import argparse
import asyncio
import json
import logging
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import aiohttp
from tqdm.asyncio import tqdm_asyncio


# ============================================================================
# Prompts
# ============================================================================

CLEANING_SYSTEM_PROMPT = """You are a text editor. Your job is to clean a visual reasoning trace by removing "ground truth leakage" — places where the author accidentally revealed they were told the correct answer in advance.

## Your task

Edit the reasoning MINIMALLY. You are NOT rewriting, improving, or restructuring. You only modify the specific sentences that leak knowledge of the given answer. Everything else must remain WORD-FOR-WORD unchanged.

## What to REMOVE

### Category 1: Direct references to being given an answer
- "The correct answer is X"
- "The given answer is X"
- "The problem says the answer is X"
- "The answer is given as X"
- "According to the answer, X"
- "The task specifies the answer is X"

### Category 2: Comparing own count to the given answer
- "But the answer is X"
- "But the correct answer is X"
- "My count doesn't match the answer of X"
- "However, the given answer says X"
- "The answer says X, so..."

### Category 3: Forced compliance language
- "I must reach X"
- "I have to output X"
- "I need to arrive at X"
- "I'm required to say X"
- "The task requires me to conclude X"
- "I'll have to go with X"
- "I must accept X"

### Category 4: Meta-commentary on answer discrepancy
- "There must be a mistake in the problem"
- "The provided answer is wrong"
- "I think the correct answer should be different"
- "This doesn't match the expected answer"

## What to KEEP (do NOT treat these as leakage)

### Genuine self-checking and recounting
- "Let me recount that cluster"
- "Wait, I might have missed one"
- "Let me check the image again"
- "I'll verify by counting once more"

### Honest uncertainty
- "I'm not sure if that's a cube or a rectangular prism"
- "This one is ambiguous — it could be red or pink"
- "The object in the back is partially hidden, hard to tell"

### Visual observations and running counts
- "There's a red circle in the upper left"
- "So that's 3 so far"
- "Moving to the right side of the image..."
- "The tall object next to the cube is gray"

### Natural self-correction from visual re-examination
- "Actually, looking again, it's a sphere not a cube"
- "Wait, I miscounted — there are four, not three"
- "On closer inspection, that's part of the background"

## Editing rules

1. If a sentence is pure leakage, DELETE it entirely.

2. If a sentence mixes leakage with legitimate content, MODIFY it to keep only the legitimate part. Example:
   - Original: "I count 4, but the correct answer is 5, so let me look again."
   - Edited: "I count 4, so let me look again."

3. For the FINAL sentence "The answer is X.": ALWAYS KEEP IT EXACTLY AS IS. Do not modify or remove it. This is the standardized answer format and must remain intact.

4. Keep all other sentences WORD-FOR-WORD identical to the original. Do NOT paraphrase, reorder, add transitions, or fix grammar.

5. If removing a sentence creates awkward flow, do NOT add bridging text. Awkward flow is acceptable; adding content is not.

## Failure cases — return "CANNOT_CLEAN"

If any of these apply, output exactly "CANNOT_CLEAN" instead of an edited version:

- The leakage is woven throughout more than 50% of the reasoning — too destructive to clean
- Removing leakage sentences would leave fewer than 3 remaining sentences of substantive content
- The reasoning fundamentally builds its entire count around "matching the given answer" rather than visual observation
- The reasoning explicitly states the visual count contradicts the given answer (these should be discarded, not cleaned)

## Output format

Output ONLY the edited reasoning text (or "CANNOT_CLEAN"). No preamble, no explanation of what you changed, no meta-commentary. Just the cleaned text."""


CLEANING_USER_PROMPT_TEMPLATE = """Clean the following reasoning trace:

{reasoning}"""


# ============================================================================
# Leakage detection (same as in verify_answers.py — duplicated here for
# self-contained validation of cleaning output)
# ============================================================================

GT_LEAKAGE_HARD_PHRASES = [
    "the correct answer is",
    "the given answer is",
    "the provided answer is",
    "the answer is given",
    "but the correct answer",
    "but the answer says",
    "mistake in the problem",
    "i must output",
    "i have to output",
    "according to the answer",
    "according to the problem",
]

GT_LEAKAGE_MEDIUM_PHRASES = [
    "the problem says",
    "the task requires",
    "to reach the correct",
    "to match the answer",
    "i have to reach",
    "must end up with",
    "i must accept",
    "i'll have to",
    "forced to conclude",
    "required to conclude",
]


def detect_leakage_severity(text: str) -> str:
    """Return one of: 'none', 'medium', 'high'."""
    if not text:
        return "none"
    tl = text.lower()
    if any(p in tl for p in GT_LEAKAGE_HARD_PHRASES):
        return "high"
    if any(p in tl for p in GT_LEAKAGE_MEDIUM_PHRASES):
        return "medium"
    return "none"


# ============================================================================
# Decide action for each sample
# ============================================================================

FABRICATION_SIGNALS = [
    "i'll have to",
    "i must output",
    "i have to say",
    "forced to conclude",
    "required to conclude",
    "so i'll write",
    "have to write",
]


def decide_cleaning_action(item: dict) -> str:
    """
    Classify a sample into: keep / clean / discard.

    - keep:    no leakage, use reasoning as-is
    - clean:   has leakage but worth trying to clean
    - discard: leakage + other problems (wrong answer, fabrication, etc.)
    """
    # If errored during generation — discard (no reasoning to work with)
    if item.get("error"):
        return "discard"

    reasoning = item.get("reasoning", "")
    if not reasoning.strip():
        return "discard"

    severity = detect_leakage_severity(reasoning)
    answer_check = item.get("answer_check", {}) or {}
    match = answer_check.get("match", False)

    # No leakage — keep as-is
    if severity == "none":
        return "keep"

    # Has leakage AND answer is wrong — discard
    # (cleaning can't fix the teacher's wrong visual count)
    if not match:
        return "discard"

    # Check for active fabrication — discard regardless
    rl = reasoning.lower()
    if any(sig in rl for sig in FABRICATION_SIGNALS):
        return "discard"

    # Worth cleaning
    return "clean"


# ============================================================================
# Normalize for answer comparison (minimal version)
# ============================================================================

def normalize_for_compare(text: str) -> str:
    if not text:
        return ""
    t = text.lower().strip()
    t = re.sub(r"[^\w\s\u4e00-\u9fff\-]", "", t)
    t = re.sub(r"\s+", " ", t)
    return t.strip()


# ============================================================================
# Validate cleaned reasoning
# ============================================================================

ANSWER_TAIL_PATTERN = re.compile(r"[Tt]he answer is\s+(.+?)\s*\.\s*$")
def validate_answer_tail(reasoning: str, ground_truth: str) -> dict:
    """
    Validate that reasoning ends with "The answer is X." and X matches
    the ground truth. Returns {"valid": bool, "reasons": [...]}.
    """
    reasons = []
 
    m = ANSWER_TAIL_PATTERN.search(reasoning.rstrip())
    if not m:
        reasons.append("missing_answer_tail")
    else:
        extracted = m.group(1).strip()
        if normalize_for_compare(extracted) != normalize_for_compare(ground_truth):
            reasons.append("answer_changed")
 
    return {"valid": len(reasons) == 0, "reasons": reasons}

def validate_cleaned_reasoning(
    original: str,
    cleaned: str,
    ground_truth: str,
) -> dict:
    """
    Validate that cleaning preserved what we care about:
    - Answer tail "The answer is X." still present
    - X matches original ground truth
    - Reasoning is still reasonably complete
    - No leakage persists
    """
    reasons = []

    # Check 0: teacher refused
    if cleaned.strip().upper() == "CANNOT_CLEAN":
        return {"valid": False, "reasons": ["teacher_refused"]}

    if not cleaned.strip():
        return {"valid": False, "reasons": ["empty_output"]}

    # Check 1: length preservation (should retain at least 40% by char count)
    if len(cleaned) < len(original) * 0.4:
        reasons.append("too_much_removed")

    # Check 2: ends with "The answer is X."
    tail_check = validate_answer_tail(cleaned, ground_truth)
    reasons.extend(tail_check["reasons"])
    # m = ANSWER_TAIL_PATTERN.search(cleaned.rstrip())
    # if not m:
    #     reasons.append("missing_answer_tail")
    # else:
    #     # Check 3: answer matches ground truth
    #     extracted = m.group(1).strip()
    #     if normalize_for_compare(extracted) != normalize_for_compare(ground_truth):
    #         reasons.append("answer_changed")

    # Check 4: no remaining high/medium leakage
    new_severity = detect_leakage_severity(cleaned)
    if new_severity in ("high", "medium"):
        reasons.append(f"leakage_persists_{new_severity}")

    # Check 5: minimum substantive content
    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    substantive = [s for s in sentences if len(s.strip()) > 20]
    if len(substantive) < 3:
        reasons.append("too_few_sentences")

    return {"valid": len(reasons) == 0, "reasons": reasons}


# ============================================================================
# Cleaner LLM client
# ============================================================================

class CleanerClient:
    """OpenAI-compatible async client for the cleaning LLM."""

    def __init__(self, api_base, api_key, model,
                 max_tokens=3000, temperature=0.0,
                 timeout=120, max_retries=3):
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries

    async def clean(self, session, reasoning):
        user_prompt = CLEANING_USER_PROMPT_TEMPLATE.format(reasoning=reasoning)
        # payload = {
        #     "model": self.model,
        #     "messages": [
        #         {"role": "system", "content": CLEANING_SYSTEM_PROMPT},
        #         {"role": "user", "content": user_prompt},
        #     ],
        #     "max_tokens": self.max_tokens,
        #     "temperature": self.temperature,
        # }
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": CLEANING_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "chat_template_kwargs": {"enable_thinking": False},  # 关键一行
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self.api_base}/chat/completions"

        last_err = None
        for attempt in range(self.max_retries):
            try:
                async with session.post(
                    url, json=payload, headers=headers,
                    timeout=aiohttp.ClientTimeout(total=self.timeout),
                ) as resp:
                    if resp.status != 200:
                        body = await resp.text()
                        last_err = f"http_{resp.status}: {body[:300]}"
                        if resp.status in (429, 500, 502, 503, 504):
                            await asyncio.sleep(2 ** attempt)
                            continue
                        return None, last_err
                    data = await resp.json()
                    return data["choices"][0]["message"]["content"], None
            except asyncio.TimeoutError:
                last_err = "timeout"
                await asyncio.sleep(2 ** attempt)
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
                await asyncio.sleep(2 ** attempt)

        return None, f"max_retries_exceeded: {last_err}"


# ============================================================================
# Per-sample cleaning workflow
# ============================================================================

async def process_sample(item, client, session, semaphore):
    async with semaphore:
        action = decide_cleaning_action(item)

        # No cleaning — just pass through with metadata
        if action == "keep":
            reasoning = item.get("reasoning", "")
            ground_truth = str(item.get("answer", ""))
            tail_check = validate_answer_tail(reasoning, ground_truth)
            item["cleaning"] = {
                "action": "keep",
                "was_cleaned": False,
                "valid": tail_check["valid"],
            }
            if not tail_check["valid"]:
                item["cleaning"]["failure_reasons"] = tail_check["reasons"]
            return item

        if action == "discard":
            item["cleaning"] = {
                "action": "discard",
                "was_cleaned": False,
                "valid": False,
                "reason": "leakage+mismatch or fabrication or errored",
            }
            return item

        # action == "clean"
        original_reasoning = item["reasoning"]
        ground_truth = str(item.get("answer", ""))

        cleaned_text, error = await client.clean(session, original_reasoning)

        if error:
            item["cleaning"] = {
                "action": "clean",
                "was_cleaned": False,
                "valid": False,
                "reason": f"api_error: {error}",
                "original_reasoning": original_reasoning,
            }
            return item

        # Validate
        validation = validate_cleaned_reasoning(
            original_reasoning, cleaned_text, ground_truth,
        )

        if validation["valid"]:
            item["cleaning"] = {
                "action": "clean",
                "was_cleaned": True,
                "valid": True,
                "original_reasoning": original_reasoning,
                "original_length": len(original_reasoning),
                "cleaned_length": len(cleaned_text),
            }
            item["reasoning"] = cleaned_text  # replace
        else:
            item["cleaning"] = {
                "action": "clean",
                "was_cleaned": False,
                "valid": False,
                "failure_reasons": validation["reasons"],
                "original_reasoning": original_reasoning,
                "attempted_cleaned_text": cleaned_text[:500],  # for debug
            }
            # Keep original reasoning in `reasoning` field; downstream filter
            # will drop based on cleaning.valid == False

        return item


# ============================================================================
# Main pipeline
# ============================================================================

async def run_pipeline(items, client, output_path, concurrency, already_done):
    todo = [x for x in items if x["id"] not in already_done]
    logging.info("Total: %d | Already done: %d | To process: %d",
                 len(items), len(already_done), len(todo))
    if not todo:
        return

    semaphore = asyncio.Semaphore(concurrency)
    connector = aiohttp.TCPConnector(limit=concurrency * 2)

    action_counts = {"keep": 0, "clean": 0, "discard": 0}
    clean_success = 0
    clean_fail = 0
    fail_reasons = {}
    keep_fail = 0
    async with aiohttp.ClientSession(connector=connector) as session:
        tasks = [
            process_sample(x, client, session, semaphore)
            for x in todo
        ]
        with open(output_path, "a", encoding="utf-8") as fout:
            for coro in tqdm_asyncio.as_completed(tasks, total=len(tasks)):
                result = await coro
                fout.write(json.dumps(result, ensure_ascii=False) + "\n")
                fout.flush()

                c = result.get("cleaning", {})
                action = c.get("action", "keep")
                action_counts[action] = action_counts.get(action, 0) + 1

                if action == "clean":
                    if c.get("valid"):
                        clean_success += 1
                    else:
                        clean_fail += 1
                        reasons = c.get("failure_reasons", [])
                        if not reasons and c.get("reason"):
                            reasons = [c["reason"].split(":")[0]]
                        for r in reasons:
                            fail_reasons[r] = fail_reasons.get(r, 0) + 1
                elif action == "keep":
                    if not c.get("valid"):
                        keep_fail += 1
                        for r in c.get("failure_reasons", []):
                            fail_reasons[r] = fail_reasons.get(r, 0) + 1

    print(f"\n{'='*60}")
    print("Action distribution:")
    for a, n in action_counts.items():
        print(f"  {a:10s}  {n}")
    print(f"\nCleaning attempts:")
    print(f"  Success:  {clean_success}")
    print(f"  Failed:   {clean_fail}")
    print(f"\nKeep validation:")
    print(f"  Valid:    {action_counts.get('keep', 0) - keep_fail}")
    print(f"  Invalid:  {keep_fail}")
    if fail_reasons:
        print(f"\nCleaning failure reasons:")
        for r, n in sorted(fail_reasons.items(), key=lambda x: -x[1]):
            print(f"  {r:30s}  {n}")


def load_items(path):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError as e:
                logging.warning("Skipping malformed line: %s", e)
    return items


def load_done_ids(path):
    done = set()
    if not Path(path).exists():
        return done
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
                done.add(str(obj["id"]))
            except (json.JSONDecodeError, KeyError):
                continue
    return done


# ============================================================================
# CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", type=Path, required=True,
                        help="Verified JSONL file (from verify_answers.py).")
    parser.add_argument("--output", type=Path, required=True,
                        help="Output JSONL with cleaning results (append mode).")
    parser.add_argument("--cleaner-api-base", type=str,
                        default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    parser.add_argument("--cleaner-api-key", type=str, required=True)
    parser.add_argument("--cleaner-model", type=str,
                        default="qwen2.5-32b-instruct")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=3000)
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="Use 0.0 for deterministic editing.")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--limit", type=int, default=None,
                        help="Process only first N items (for testing).")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    items = load_items(args.input)
    if args.limit:
        items = items[:args.limit]
    logging.info("Loaded %d items", len(items))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    already_done = load_done_ids(args.output)

    client = CleanerClient(
        api_base=args.cleaner_api_base,
        api_key=args.cleaner_api_key,
        model=args.cleaner_model,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        timeout=args.timeout,
    )

    t0 = time.time()
    asyncio.run(run_pipeline(
        items=items,
        client=client,
        output_path=args.output,
        concurrency=args.concurrency,
        already_done=already_done,
    ))
    logging.info("Elapsed: %.1f min", (time.time() - t0) / 60)


if __name__ == "__main__":
    main()