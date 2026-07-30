# cot_builder.py
import random


class CoTBuilder:
    """
    支持 L1 (A1/A2/A3) 和 L2 (A5/A5_type1/A5_type2/A6/A6_type1/A6_type2) 的 CoT 构造。
    """

    # ============================================================
    # L1: 单一计数模板
    # ============================================================
    
    L1_OPENERS = [
        "The question asks me to count the {target} in the image. Let me examine the image carefully and identify each one.",
        "I need to determine how many {target} are present in this image. Let me look at it systematically.",
        "To count the {target} in the image, I'll go through the visual content step by step.",
        "Let me carefully examine the image to find all the {target} and count them one by one.",
    ]
    
    L1_TRANSITIONS = [
        "Looking at the image systematically, here is what I observe:",
        "Going through the image carefully, I can identify the following:",
        "Let me describe each one I can find:",
        "Examining the image region by region, I notice:",
    ]
    
    L1_VERIFIERS = [
        "Let me verify this by reviewing my observations once more. Each item I described above corresponds to a distinct {target}, and I made sure not to double-count any of them.",
        "To make sure I didn't miss any or count any twice, let me cross-check: every {target} I noted is in a different location and has its own distinguishing features.",
        "Double-checking my count: I went through the image carefully, and each {target} I identified is separate from the others.",
    ]
    
    L1_CONCLUSIONS = [
        "After this careful examination, the total number of {target} in the image is {n}.",
        "Based on my systematic count, there are {n} {target} in the image.",
        "Combining all my observations, the final count is {n} {target}.",
    ]

    # ============================================================
    # L2: 比较类模板(双方各自计数 + 比较)
    # ============================================================
    
    L2_OPENERS_COMPARE = [
        "The question asks me to compare the number of {a} and {b} in the image. To answer this, I need to count each group separately and then compare them.",
        "To compare {a} and {b}, I'll first count each group independently, then determine the relationship between the two counts.",
        "This question requires me to count two different groups — {a} and {b} — and then compare their quantities.",
    ]
    
    L2_GROUP_INTRO = [
        "Let me start by counting the {target}.",
        "First, I'll focus on the {target}.",
        "I'll begin with the {target}.",
    ]
    
    L2_NEXT_GROUP = [
        "Now let me count the {target}.",
        "Next, I'll turn my attention to the {target}.",
        "Moving on to the {target}.",
    ]
    
    L2_COMPARISON_INTROS = [
        "Now that I have both counts, let me compare them.",
        "With both groups counted, I can now make the comparison.",
        "Having counted both groups, the comparison becomes clear.",
    ]

    # ============================================================
    # 公共工具方法
    # ============================================================
    
    def _format_target(self, color=None, category=None):
        """生成 'blue boxes' / 'boxes' / 'blue items' 这样的描述"""
        if color and category:
            return f"{color} {category}"
        elif color:
            return f"{color} items"
        elif category:
            return category
        return "items"
    
    def _enumerate_fallback(self, target, n):
        """没有 VLM 描述时的逐个枚举(用序数,不依赖位置)"""
        if n == 0:
            return f"After carefully scanning the image, I cannot find any {target}. There appear to be none present."
        
        ordinals = ["first", "second", "third", "fourth", "fifth",
                    "sixth", "seventh", "eighth", "ninth", "tenth"]
        
        if n <= 10:
            singular = target.rstrip("s") if target.endswith("s") else target
            lines = []
            for i in range(n):
                lines.append(
                    f"- The {ordinals[i]} {singular} I notice is clearly visible "
                    f"in the image — that brings my count to {i+1}."
                )
            return "\n".join(lines)
        else:
            # 大数字用分组描述
            return (
                f"There are many {target} in this image, more than I can describe "
                f"individually. I'll count them by mentally grouping them: scanning "
                f"each region of the image and tallying up every {target} I can find, "
                f"making sure to include even the smaller or partially visible ones."
            )

    # ============================================================
    # L1 构造方法
    # ============================================================
    
    def build_L1(self, target_category, target_color, ground_truth_n, vlm_description=None):
        """
        覆盖 A1, A2, A3:
          A1: target_color=None, target_category=具体类别
          A2: target_color=具体颜色, target_category=具体类别
          A3: target_color=具体颜色, target_category=None  -> "colored items"
        """
        target = self._format_target(target_color, target_category)
        
        opener = random.choice(self.L1_OPENERS).format(target=target)
        verifier = random.choice(self.L1_VERIFIERS).format(target=target)
        conclusion = random.choice(self.L1_CONCLUSIONS).format(target=target, n=ground_truth_n)
        
        # 选择观察段落:优先 VLM 描述,fallback 用序数枚举
        if vlm_description and len(vlm_description) >= 80:
            transition = random.choice(self.L1_TRANSITIONS)
            observation_block = f"{transition}\n\n{vlm_description}"
        else:
            observation_block = (
                f"Let me go through them one by one:\n\n"
                f"{self._enumerate_fallback(target, ground_truth_n)}"
            )
        
        cot = (
            f"{opener}\n\n"
            f"{observation_block}\n\n"
            f"{verifier}\n\n"
            f"{conclusion}\n\n"
            f"{{{ground_truth_n}}}"
        )
        return cot

    # ============================================================
    # L2 构造方法 - 共享:双方计数段落
    # ============================================================
    
    def _build_two_group_counting(self, group_a_target, group_a_count, group_a_desc,
                                   group_b_target, group_b_count, group_b_desc):
        """生成"先数 A,再数 B"的两个段落"""
        
        # Group A
        intro_a = random.choice(self.L2_GROUP_INTRO).format(target=group_a_target)
        if group_a_desc and len(group_a_desc) >= 60:
            block_a = f"{intro_a} Looking at the image:\n\n{group_a_desc}\n\nCounting these up, I find {group_a_count} {group_a_target}."
        else:
            block_a = (
                f"{intro_a} Going through the image carefully:\n\n"
                f"{self._enumerate_fallback(group_a_target, group_a_count)}\n\n"
                f"This gives me {group_a_count} {group_a_target} in total."
            )
        
        # Group B
        intro_b = random.choice(self.L2_NEXT_GROUP).format(target=group_b_target)
        if group_b_desc and len(group_b_desc) >= 60:
            block_b = f"{intro_b} Examining the image again:\n\n{group_b_desc}\n\nCounting these, I get {group_b_count} {group_b_target}."
        else:
            block_b = (
                f"{intro_b} Looking through the image:\n\n"
                f"{self._enumerate_fallback(group_b_target, group_b_count)}\n\n"
                f"That gives me {group_b_count} {group_b_target} in total."
            )
        
        return block_a, block_b
    
    # ============================================================
    # L2 子类型 1: A5 / A6 -- "more, less, or equal"
    # ============================================================
    
    def build_L2_compare_relation(self, group_a_target, group_a_count,
                                   group_b_target, group_b_count,
                                   group_a_desc=None, group_b_desc=None):
        """
        覆盖 A5 ("Are there more {Color1} items than {Color2} items, or are they equal?")
        和 A6 ("Are there more {Category1} than {Category2}, or are they equal?")
        
        Answer 形式: "more" / "fewer" / "equal" 或类似
        """
        opener = random.choice(self.L2_OPENERS_COMPARE).format(
            a=group_a_target, b=group_b_target
        )
        
        block_a, block_b = self._build_two_group_counting(
            group_a_target, group_a_count, group_a_desc,
            group_b_target, group_b_count, group_b_desc
        )
        
        comp_intro = random.choice(self.L2_COMPARISON_INTROS)
        
        # 比较推理
        if group_a_count > group_b_count:
            diff = group_a_count - group_b_count
            comparison = (
                f"I have {group_a_count} {group_a_target} and {group_b_count} {group_b_target}. "
                f"Since {group_a_count} > {group_b_count}, there are more {group_a_target} than {group_b_target} "
                f"(specifically, {diff} more)."
            )
            final_answer = f"more {group_a_target}"
        elif group_a_count < group_b_count:
            diff = group_b_count - group_a_count
            comparison = (
                f"I have {group_a_count} {group_a_target} and {group_b_count} {group_b_target}. "
                f"Since {group_a_count} < {group_b_count}, there are fewer {group_a_target} than {group_b_target} "
                f"(specifically, {diff} fewer)."
            )
            final_answer = f"more {group_b_target}"
        else:
            comparison = (
                f"I have {group_a_count} {group_a_target} and {group_b_count} {group_b_target}. "
                f"Since {group_a_count} = {group_b_count}, the two groups are equal in number."
            )
            final_answer = "equal"
        
        cot = (
            f"{opener}\n\n"
            f"{block_a}\n\n"
            f"{block_b}\n\n"
            f"{comp_intro}\n\n"
            f"{comparison}\n\n"
            f"{{{final_answer}}}"
        )
        return cot
    
    # ============================================================
    # L2 子类型 2: A5_type1 / A6_type1 -- "Which is more"
    # ============================================================
    
    def build_L2_which_more(self, group_a_target, group_a_count,
                             group_b_target, group_b_count,
                             group_a_desc=None, group_b_desc=None):
        """
        覆盖 A5_type1 ("Which is more in the image, {Color1} items or {Color2} items?")
        和 A6_type1 ("Which is more in the image, {Category1} items or {Category2} items?")
        
        Answer 形式: 颜色名/类别名 或 "equal"
        """
        opener = (
            f"The question asks me which group has more in the image: "
            f"{group_a_target} or {group_b_target}. To answer, I need to count each group "
            f"and compare."
        )
        
        block_a, block_b = self._build_two_group_counting(
            group_a_target, group_a_count, group_a_desc,
            group_b_target, group_b_count, group_b_desc
        )
        
        comp_intro = random.choice(self.L2_COMPARISON_INTROS)
        
        if group_a_count > group_b_count:
            comparison = (
                f"Comparing the two counts: {group_a_count} {group_a_target} vs "
                f"{group_b_count} {group_b_target}. Since {group_a_count} is greater than "
                f"{group_b_count}, the {group_a_target} are more numerous."
            )
            final_answer = group_a_target
        elif group_a_count < group_b_count:
            comparison = (
                f"Comparing the two counts: {group_a_count} {group_a_target} vs "
                f"{group_b_count} {group_b_target}. Since {group_b_count} is greater than "
                f"{group_a_count}, the {group_b_target} are more numerous."
            )
            final_answer = group_b_target
        else:
            comparison = (
                f"Comparing the two counts: both groups have {group_a_count}. "
                f"They are equal in number."
            )
            final_answer = "equal"
        
        cot = (
            f"{opener}\n\n"
            f"{block_a}\n\n"
            f"{block_b}\n\n"
            f"{comp_intro}\n\n"
            f"{comparison}\n\n"
            f"{{{final_answer}}}"
        )
        return cot
    
    # ============================================================
    # L2 子类型 3: A5_type2 / A6_type2 -- "How many more"
    # ============================================================
    
    def build_L2_how_many_more(self, group_a_target, group_a_count,
                                group_b_target, group_b_count,
                                group_a_desc=None, group_b_desc=None):
        """
        覆盖 A5_type2 ("How many more {Color1} items than {Color2} items are there?")
        和 A6_type2 ("How many more {Category1} than {Category2} are there?")
        
        Answer 形式: 数字(差值,可能是负数或 0)
        """
        opener = (
            f"The question asks me how many more {group_a_target} there are than "
            f"{group_b_target}. To answer this, I need to count both groups and "
            f"compute the difference."
        )
        
        block_a, block_b = self._build_two_group_counting(
            group_a_target, group_a_count, group_a_desc,
            group_b_target, group_b_count, group_b_desc
        )
        
        comp_intro = random.choice(self.L2_COMPARISON_INTROS)
        
        diff = group_a_count - group_b_count
        if diff > 0:
            comparison = (
                f"Now I compute the difference: {group_a_count} - {group_b_count} = {diff}. "
                f"There are {diff} more {group_a_target} than {group_b_target}."
            )
        elif diff == 0:
            comparison = (
                f"Now I compute the difference: {group_a_count} - {group_b_count} = 0. "
                f"The two groups have the same count, so there are 0 more {group_a_target} than {group_b_target}."
            )
        else:
            # 差值为负:有 |diff| 个更少
            comparison = (
                f"Now I compute the difference: {group_a_count} - {group_b_count} = {diff}. "
                f"This means there are actually {abs(diff)} fewer {group_a_target} than "
                f"{group_b_target} (i.e., {diff} more, which is negative)."
            )
        
        cot = (
            f"{opener}\n\n"
            f"{block_a}\n\n"
            f"{block_b}\n\n"
            f"{comp_intro}\n\n"
            f"{comparison}\n\n"
            f"{{{diff}}}"
        )
        return cot
    
    # ============================================================
    # 统一入口
    # ============================================================
    
    def build(self, sample, vlm_descriptions=None):
        """
        sample: 原始 metadata,包含 qa_type 和相关字段
        vlm_descriptions: dict,可能包含 'main' (L1 用) 或 'group_a'/'group_b' (L2 用)
        """
        qa_type = sample["qa_type"]
        vlm_descriptions = vlm_descriptions or {}
        
        # ===== L1 =====
        if qa_type == "A1":
            return self.build_L1(
                target_category=sample["target_category"],
                target_color=None,
                ground_truth_n=sample["answer"],
                vlm_description=vlm_descriptions.get("main"),
            )
        elif qa_type == "A2":
            return self.build_L1(
                target_category=sample["target_category"],
                target_color=sample["target_color"],
                ground_truth_n=sample["answer"],
                vlm_description=vlm_descriptions.get("main"),
            )
        elif qa_type == "A3":
            return self.build_L1(
                target_category=None,
                target_color=sample["target_color"],
                ground_truth_n=sample["answer"],
                vlm_description=vlm_descriptions.get("main"),
            )
        
        # ===== L2: 颜色比较 (A5 系列) =====
        elif qa_type in ("A5", "A5_type1", "A5_type2"):
            group_a = self._format_target(color=sample["color1"])
            group_b = self._format_target(color=sample["color2"])
            count_a = sample["color1_count"]
            count_b = sample["color2_count"]
            desc_a = vlm_descriptions.get("group_a")
            desc_b = vlm_descriptions.get("group_b")
            
            if qa_type == "A5":
                return self.build_L2_compare_relation(group_a, count_a, group_b, count_b, desc_a, desc_b)
            elif qa_type == "A5_type1":
                return self.build_L2_which_more(group_a, count_a, group_b, count_b, desc_a, desc_b)
            else:  # A5_type2
                return self.build_L2_how_many_more(group_a, count_a, group_b, count_b, desc_a, desc_b)
        
        # ===== L2: 类别比较 (A6 系列) =====
        elif qa_type in ("A6", "A6_type1", "A6_type2"):
            group_a = sample["category1"]
            group_b = sample["category2"]
            count_a = sample["category1_count"]
            count_b = sample["category2_count"]
            desc_a = vlm_descriptions.get("group_a")
            desc_b = vlm_descriptions.get("group_b")
            
            if qa_type == "A6":
                return self.build_L2_compare_relation(group_a, count_a, group_b, count_b, desc_a, desc_b)
            elif qa_type == "A6_type1":
                return self.build_L2_which_more(group_a, count_a, group_b, count_b, desc_a, desc_b)
            else:  # A6_type2
                return self.build_L2_how_many_more(group_a, count_a, group_b, count_b, desc_a, desc_b)
        
        else:
            raise ValueError(f"Unknown qa_type: {qa_type}")