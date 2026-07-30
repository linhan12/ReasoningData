import json
import random
from collections import defaultdict, Counter
 
 
# ---------------------------------------------------------------------------
# Paraphrase table
# ---------------------------------------------------------------------------
# For each original question (key), provide exactly 4 variants (incl. original
# as variant[0]). Semantics MUST be identical across variants; key technical
# terms (e.g. "pure Chinese", "red bounding box", "pure numeric", "mixed words
# containing numbers") are preserved in every variant.
PARAPHRASES = {
    # 1. Word in red bounding box (single word)
    "What's the word written in the red bounding box?": [
        "What's the word written in the red bounding box?",
        "Please read the word inside the red bounding box.",
        "What word appears inside the red bounding box?",
        "Identify the text enclosed by the red bounding box.",
    ],
 
    # 2. Single word in image
    "What's the word in the image?": [
        "What's the word in the image?",
        "Please read the word shown in the image.",
        "What text is displayed in this image?",
        "Transcribe the word visible in the image.",
    ],
 
    # 3. Three-way classification (pure Chinese / pure English / others)
    "Is the word in the red bounding box pure Chinese, pure English or others?": [
        "Is the word in the red bounding box pure Chinese, pure English or others?",
        "Classify the word in the red bounding box as pure Chinese, pure English, or others.",
        "For the word inside the red bounding box, is it pure Chinese, pure English, or others?",
        "Determine whether the word in the red bounding box is pure Chinese, pure English, or others.",
    ],
 
    # 4. List all words
    "What texts can be seen in the image? List all words.": [
        "What texts can be seen in the image? List all words.",
        "List all the words visible in the image.",
        "What words are shown in the image? Please list them all.",
        "Identify and list every word you can see in the image.",
    ],
 
    # 5. Pure numeric words
    "What are the pure numeric words in the image? List all words.": [
        "What are the pure numeric words in the image? List all words.",
        "List all the purely numeric words shown in the image.",
        "Which words in the image consist entirely of digits? List them all.",
        "Find and list every word in the image that is made up of digits only.",
    ],
 
    # 6. Mixed words containing numbers
    "What are the mixed words containing numbers in the image? List all words.": [
        "What are the mixed words containing numbers in the image? List all words.",
        "List all the words in the image that mix letters and numbers together.",
        "Which words in the image contain both letters and digits? Please list them.",
        "Find every alphanumeric word in the image (containing both letters and digits) and list them all.",
    ],
 
    # 7. Chinese words
    "What are the Chinese words in the image? List all words.": [
        "What are the Chinese words in the image? List all words.",
        "List all the Chinese words shown in the image.",
        "Which words in the image are written in Chinese? List them all.",
        "Identify every Chinese word visible in the image and list them.",
    ],
 
    # 8. English words
    "What are the English words in the image? List all words.": [
        "What are the English words in the image? List all words.",
        "List all the English words shown in the image.",
        "Which words in the image are written in English? List them all.",
        "Identify every English word visible in the image and list them.",
    ],
 
    # 9. Total word count
    "How many words are shown in the image?": [
        "How many words are shown in the image?",
        "Count the total number of words in the image.",
        "What is the total word count in this image?",
        "How many words in total can you see in the image?",
    ],
 
    # 10. Chinese word count
    "How many Chinese words are shown in the image?": [
        "How many Chinese words are shown in the image?",
        "Count the number of Chinese words in the image.",
        "How many words in the image are written in Chinese?",
        "What is the count of Chinese words visible in the image?",
    ],
 
    # 11. English word count
    "How many English words are shown in the image?": [
        "How many English words are shown in the image?",
        "Count the number of English words in the image.",
        "How many words in the image are written in English?",
        "What is the count of English words visible in the image?",
    ],
 
    # 12. Comparison (yes/no)
    "Are there more Chinese words than English words in the image?": [
        "Are there more Chinese words than English words in the image?",
        "Does the image contain more Chinese words than English words?",
        "Is the number of Chinese words greater than the number of English words in this image?",
        "In the image, do Chinese words outnumber English words?",
    ],
 
    # 13. Longest word
    "What is the longest word shown in the image?": [
        "What is the longest word shown in the image?",
        "Which word in the image has the greatest length?",
        "Find the longest word visible in the image.",
        "Among all the words shown in the image, which one is the longest?",
    ],
}

def assign_variants(num_samples: int, num_variants: int, seed: int) -> list:
    """
    Return a list of length `num_samples` where each element is an int in
    [0, num_variants). Counts are as balanced as possible (each variant gets
    either floor(n/k) or ceil(n/k) samples), order is shuffled deterministically.
    """
    base = num_samples // num_variants
    extra = num_samples % num_variants
    assignments = []
    for v in range(num_variants):
        count = base + (1 if v < extra else 0)
        assignments.extend([v] * count)
    rng = random.Random(seed)
    rng.shuffle(assignments)
    return assignments

if __name__ == "__main__":
    path = "/mnt/petrelfs/linhan/datasets/NativeAble_TextRec/text_plus_bg/train_text_new_filtered_4300_cot_0325_conciseans_0422.json"
    data = json.load(open(path, 'r', encoding="utf-8"))
    
    # Group sample indices by their original question text
    by_question = defaultdict(list)
    for i, sample in enumerate(data):
        q = sample[1]["content"][1]["text"]
        by_question[q].append(i)
        
    # Group sample indices by their original question text
    by_question = defaultdict(list)
    for i, sample in enumerate(data):
        q = sample[1]["content"][1]["text"]
        by_question[q].append(i)
    unused = set(PARAPHRASES.keys()) - set(by_question.keys())
    if unused:
        print("WARNING: paraphrases defined but no data matched:")
        for q in unused:
            print(f"  {q!r}")
    
    # For each question, assign each sample to one of its 4 variants
    change_log = []   # (idx, original_q, new_q)
    assign_stats = defaultdict(Counter)
    seed=42
    
    for q, idxs in by_question.items():
        variants = PARAPHRASES[q]
        assert len(variants) == 4, f"expected 4 variants for {q!r}"
 
        # Use question-specific seed derived from the base seed so that
        # changing the sample set of one question doesn't reshuffle others
        q_seed = seed + (hash(q) & 0xFFFF)
        assignments = assign_variants(len(idxs), len(variants), q_seed)
 
        for local_i, variant_idx in zip(idxs, assignments):
            new_q = variants[variant_idx]
            old_q = data[local_i][1]["content"][1]["text"]
            if new_q != old_q:
                data[local_i][1]["content"][1]["text"] = new_q
                change_log.append((local_i, old_q, new_q))
            assign_stats[q][variant_idx] += 1
    
     # Report
    print(f"\nAssignment distribution per question (variant_idx: count):")
    for q in sorted(by_question.keys(), key=lambda x: -len(by_question[x])):
        total = sum(assign_stats[q].values())
        dist = dict(sorted(assign_stats[q].items()))
        dist_str = ", ".join(f"v{k}={v}" for k, v in dist.items())
        print(f"  [{total:4d}] {q[:60]}")
        print(f"         {dist_str}")
 
    print(f"\nTotal sample text changed: {len(change_log)} / {len(data)}")
    output_path = path = "/mnt/petrelfs/linhan/datasets/NativeAble_TextRec/text_plus_bg/train_text_new_filtered_4300_cot_0325_conciseans_0422_para.json"
    
    # Write output
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"Written: {output_path}")
    # for each in data:
    #     question = each[1]["content"][1]["text"]
        