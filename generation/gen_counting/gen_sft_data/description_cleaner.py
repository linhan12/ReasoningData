# description_cleaner.py
import re

class DescriptionCleaner:
    """
    清洗 VLM 描述,移除可能泄漏总数的句子。
    """
    
    # 需要过滤的句子模式(包含明确数字总结的)
    BAN_PATTERNS = [
        r"there\s+(?:are|is)\s+\d+",
        r"i\s+(?:can\s+)?(?:see|count|spot|identify)\s+\d+",
        r"a\s+total\s+of\s+\d+",
        r"in\s+total[,\s]+\d+",
        r"total(?:ly)?[,\s]*[:\-]?\s*\d+",
        r"^\s*\d+\s+\w+\s*\.?\s*$",  # 比如孤零零的 "3 boxes."
        r"counting\s+(?:gives|yields)\s+\d+",
        r"the\s+(?:final\s+)?(?:count|answer|number)\s+is\s+\d+",
    ]
    
    def __init__(self):
        self.ban_regex = [re.compile(p, re.IGNORECASE) for p in self.BAN_PATTERNS]
    
    def clean(self, description):
        """
        逐句过滤,移除包含数字总结的句子。
        保留:位置描述、外观描述、单独物体的提及。
        """
        # 按句子或换行分割
        lines = re.split(r'(?<=[.!?])\s+|\n', description)
        
        cleaned_lines = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # 检查是否匹配任何禁用模式
            if any(rx.search(line) for rx in self.ban_regex):
                continue
            
            # 额外检查:句子里如果包含独立的阿拉伯数字 ≥ 2,且不是位置/序号,过滤
            # (允许 "1st", "first", "one of", 但过滤 "5 boxes")
            if re.search(r'\b\d{1,3}\s+\w+(?:s|es)\b', line):
                # 进一步判断:如果数字 ≥ 2 且后面跟复数名词,大概率是计数
                continue
            
            cleaned_lines.append(line)
        
        cleaned = " ".join(cleaned_lines).strip()
        return cleaned
    
    def is_valid(self, cleaned_description, min_length=80):
        """
        判断清洗后的描述是否还可用。
        如果过滤后内容太少,说明 VLM 没给出有用描述,需要走兜底逻辑。
        """
        return len(cleaned_description) >= min_length