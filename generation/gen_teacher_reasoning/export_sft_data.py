"""
Export final SFT-ready dataset from cleaned reasoning results.

Reads the cleaned JSONL (output of clean_reasoning.py) and produces:
    1. A filtered JSONL with only usable samples (keep + successful clean)
    2. Optionally converted to SFT conversation format

Usage:
    # Basic: filter and keep original schema
    python export_sft_data.py \
        --input data/counting_cleaned.jsonl \
        --output data/counting_final.jsonl

    # Convert to SFT messages format (for LLaMA-Factory / ms-swift / etc.)
    python export_sft_data.py \
        --input data/counting_cleaned.jsonl \
        --output data/counting_sft.jsonl \
        --format sft

    # Also filter by quality
    python export_sft_data.py \
        --input data/counting_cleaned.jsonl \
        --output data/counting_sft_high_quality.jsonl \
        --format sft \
        --min-quality medium
"""

import argparse
import json
from collections import Counter
from pathlib import Path


QUALITY_RANK = {"low": 0, "suspect": 1, "medium": 2, "high": 3}


def is_usable(item: dict, min_quality_rank: int = 0) -> tuple[bool, str]:
    """
    Determine if a sample should be included in the final dataset.
    Returns (is_usable, reason_if_not).
    """
    # Must have reasoning content
    if not item.get("reasoning"):
        return False, "empty_reasoning"

    # Must not be an errored sample
    if item.get("error"):
        return False, "errored"

    # Check cleaning result
    cleaning = item.get("cleaning", {}) or {}
    action = cleaning.get("action", "keep")

    if action == "discard":
        return False, "discarded_by_cleaner"

    if action == "clean":
        # For cleaned samples, require successful cleaning
        if not cleaning.get("valid", False):
            return False, "cleaning_failed"
        # else: keep (reasoning already replaced with cleaned version)

    
    if action == "keep":
        # For kept samples, require answer tail validation passed
        if not cleaning.get("valid", True):
            reasons = cleaning.get("failure_reasons", [])
            reason_str = reasons[0] if reasons else "keep_validation_failed"
            return False, reason_str

    # Check answer verification passed
    answer_check = item.get("answer_check", {}) or {}
    if not answer_check.get("match", False):
        return False, "answer_mismatch"

    # Check quality threshold
    quality_flags = item.get("quality_flags", {}) or {}
    quality = quality_flags.get("quality", "unknown")
    if QUALITY_RANK.get(quality, -1) < min_quality_rank:
        return False, f"quality_below_{quality}"

    # Check for too_long flag (reasoning loops)
    if quality_flags.get("too_long", False):
        return False, "too_long"

    # Check for too_short flag
    if quality_flags.get("too_short", False):
        return False, "too_short"

    return True, "ok"


def to_sft_format(item: dict) -> dict:
    """
    Convert to SFT conversation format compatible with
    LLaMA-Factory / ms-swift / Qwen training frameworks.
    """
    return {
        "id": item["id"],
        "messages": [
            {
                "difficulty": item["difficulty"]
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": item["image"]},
                    {"type": "text", "text": item["question"]},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": item["reasoning"]},
                ],
            },
            {
                "concise_answer": item["answer"]
            }
        ],
    }


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", type=Path, required=True,
                        help="Cleaned JSONL file (from clean_reasoning.py)")
    parser.add_argument("--output", type=Path, required=True,
                        help="Output path for final dataset")
    parser.add_argument("--format", type=str, default="raw",
                        choices=["raw", "sft"],
                        help="'raw' keeps original schema; 'sft' converts to conversation format")
    parser.add_argument("--min-quality", type=str, default="medium",
                        choices=list(QUALITY_RANK.keys()),
                        help="Minimum quality threshold")
    parser.add_argument("--stats-only", action="store_true",
                        help="Print stats without writing output file")
    args = parser.parse_args()

    min_quality_rank = QUALITY_RANK[args.min_quality]

    # Load
    items = []
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))

    # Filter
    kept = []
    discard_reasons = Counter()
    cleaning_action_counts = Counter()

    for item in items:
        usable, reason = is_usable(item, min_quality_rank)
        cleaning_action_counts[item.get("cleaning", {}).get("action", "keep")] += 1

        if usable:
            kept.append(item)
        else:
            discard_reasons[reason] += 1

    # Print statistics
    print(f"\n{'='*60}")
    print(f"Total input samples:     {len(items)}")
    print(f"Samples kept:            {len(kept)}  ({100*len(kept)/len(items):.1f}%)")
    print(f"Samples discarded:       {len(items) - len(kept)}  ({100*(len(items) - len(kept))/len(items):.1f}%)")
    print()
    print("Cleaning action distribution:")
    for action, n in sorted(cleaning_action_counts.items()):
        print(f"  {action:12s}  {n:6d}")
    print()
    print("Discard reasons:")
    for reason, n in sorted(discard_reasons.items(), key=lambda x: -x[1]):
        print(f"  {reason:30s}  {n:6d}")

    # Cleaned vs original reasoning stats (for samples with cleaning)
    cleaned_samples = [x for x in kept
                       if x.get("cleaning", {}).get("action") == "clean"
                       and x.get("cleaning", {}).get("valid")]
    if cleaned_samples:
        print()
        print(f"Samples where cleaning was applied: {len(cleaned_samples)}")
        for s in cleaned_samples[:3]:
            orig_len = len(s.get("cleaning", {}).get("original_reasoning", ""))
            curr_len = len(s.get("reasoning", ""))
            print(f"  {s['id']}: {orig_len} -> {curr_len} chars "
                  f"({100*curr_len/max(orig_len,1):.0f}%)")

    if args.stats_only:
        return

    # Write output
    args.output.parent.mkdir(parents=True, exist_ok=True)
    outs = []
    with open(args.output, "w", encoding="utf-8") as f:
        for item in kept:
            if args.format == "sft":
                out = to_sft_format(item)
                outs.append(out)
            else:
                # Keep original schema but remove internal debug fields
                out = {k: v for k, v in item.items()
                       if k not in ("raw_thinking", "cleaning", "answer_check",
                                    "quality_flags", "error")}
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
        if args.format == "sft":
            json.dump(outs, f, indent = 4)

    print()
    print(f"Wrote {len(kept)} samples to {args.output}")
    print(f"Format: {args.format}")


if __name__ == "__main__":
    main()