"""
Inspect rewritten reasoning and filter to a high-quality subset for SFT.

Usage:
    # Print statistics over the rewritten file
    python filter_reasoning.py --input data/counting_rewritten.jsonl --stats

    # Write a filtered training file (drop low-quality and errored samples)
    python filter_reasoning.py \
        --input data/counting_rewritten.jsonl \
        --output data/counting_sft_ready.jsonl \
        --min-quality medium

    # Sample some examples for manual review
    python filter_reasoning.py --input data/counting_rewritten.jsonl --sample 20
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path


QUALITY_RANK = {"low": 0, "suspect": 1, "medium": 2, "high": 3}


def load(path: Path):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items


def print_stats(items):
    total = len(items)
    errors = sum(1 for x in items if x.get("error"))
    successes = total - errors

    quality_dist = Counter()
    word_counts = []
    bad_phrase_counter = Counter()
    spatial_refs = []
    with_self_correction = 0
    answer_mentioned = 0

    for x in items:
        if x.get("error"):
            continue
        flags = x.get("quality_flags", {}) or {}
        quality_dist[flags.get("quality", "unknown")] += 1
        word_counts.append(flags.get("word_count", 0))
        spatial_refs.append(flags.get("spatial_reference_count", 0))
        if flags.get("has_self_correction"):
            with_self_correction += 1
        if flags.get("answer_mentioned_at_end"):
            answer_mentioned += 1
        for p in flags.get("bad_phrase_hits", []):
            bad_phrase_counter[p] += 1

    print(f"Total samples:           {total}")
    print(f"  Successfully generated: {successes}")
    print(f"  Errored:                {errors}")
    print()
    print("Quality distribution (successes only):")
    for q in ("high", "medium", "suspect", "low", "unknown"):
        n = quality_dist.get(q, 0)
        pct = 100 * n / successes if successes else 0
        print(f"  {q:10s}  {n:6d}  ({pct:5.1f}%)")
    print()
    if word_counts:
        word_counts.sort()
        print(f"Word count: min={word_counts[0]}  "
              f"median={word_counts[len(word_counts)//2]}  "
              f"max={word_counts[-1]}  "
              f"mean={sum(word_counts)/len(word_counts):.0f}")
    print(f"Has self-correction:     {with_self_correction} ({100*with_self_correction/max(successes,1):.1f}%)")
    print(f"Answer mentioned at end: {answer_mentioned} ({100*answer_mentioned/max(successes,1):.1f}%)")
    if spatial_refs:
        print(f"Spatial refs per sample: mean={sum(spatial_refs)/len(spatial_refs):.1f}")
    print()
    if bad_phrase_counter:
        print("Template-leak phrases found:")
        for phrase, n in bad_phrase_counter.most_common():
            print(f"  [{n:4d}]  {phrase}")
    else:
        print("No template-leak phrases detected.")


def filter_items(items, min_quality: str, require_answer_mentioned: bool):
    threshold = QUALITY_RANK[min_quality]
    kept = []
    for x in items:
        if x.get("error"):
            continue
        flags = x.get("quality_flags", {}) or {}
        q = flags.get("quality", "unknown")
        if QUALITY_RANK.get(q, -1) < threshold:
            continue
        if require_answer_mentioned and not flags.get("answer_mentioned_at_end"):
            continue
        kept.append(x)
    return kept


def to_sft_format(item):
    """
    Convert to a common SFT conversation format. Adjust fields to match
    whatever training framework you use (Qwen-SFT / LLaMA-Factory / etc).
    """
    return {
        "id": item["id"],
        "messages": [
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
        ],
    }


def sample_for_review(items, n: int, seed: int = 42):
    random.seed(seed)
    successes = [x for x in items if not x.get("error")]
    sampled = random.sample(successes, min(n, len(successes)))

    for i, x in enumerate(sampled, 1):
        print("=" * 80)
        print(f"[{i}/{len(sampled)}]  id={x['id']}  "
              f"quality={x.get('quality_flags', {}).get('quality', '?')}")
        print(f"Image:    {x['image']}")
        print(f"Question: {x['question']}")
        print(f"Answer:   {x['answer']}")
        print("-" * 80)
        print(x["reasoning"])
        print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None,
                        help="If set, write filtered samples in SFT format.")
    parser.add_argument("--stats", action="store_true",
                        help="Print quality statistics and exit.")
    parser.add_argument("--sample", type=int, default=0,
                        help="Print N random samples for manual review.")
    parser.add_argument("--min-quality", type=str, default="medium",
                        choices=list(QUALITY_RANK.keys()))
    parser.add_argument("--require-answer-mentioned", action="store_true",
                        default=True,
                        help="Only keep samples where the answer appears near the end.")
    args = parser.parse_args()

    items = load(args.input)

    if args.stats or (not args.output and not args.sample):
        print_stats(items)
        return

    if args.sample:
        sample_for_review(items, args.sample)
        return

    if args.output:
        kept = filter_items(items, args.min_quality, args.require_answer_mentioned)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            for x in kept:
                f.write(json.dumps(to_sft_format(x), ensure_ascii=False) + "\n")
        print(f"Wrote {len(kept)} samples to {args.output}")
        print(f"(Filtered out {len(items) - len(kept)} low-quality / errored samples)")


if __name__ == "__main__":
    main()