import numpy as np
import random
import string
import cv2
from PIL import Image, ImageDraw, ImageFont
from dataclasses import dataclass
from typing import Tuple, Dict, List
import os
import math
import random
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import json

DIFFICULTY_CONFIG = {
    "L1": {
        "rotation": 3,
        "perspective": 0,
        "blur": 0,
        "downscale": 1.0,
        "occlusion": 0.0,
    },
    "L2": {
        "rotation": 10,
        "perspective": 0.01,
        "blur": 1,
        "downscale": 0.8,
        "occlusion": 0.1,
    },
    "L3": {
        "rotation": 30,
        "perspective": 0.02,
        "blur": 2,
        "downscale": 0.8,
        "occlusion": 0.2,
    },
    "L4": {
        "rotation": [35, 180, 90, -90],
        "perspective": 0.02,
        "blur": 2,
        "downscale": 0.8,
        "occlusion": 0.2,
    },
}

# 真实场景常见文字颜色池
REAL_TEXT_COLORS = [
    (0, 0, 0),        # 黑
    (255, 255, 255),  # 白
    (128, 128, 128),  # 灰
    (255, 0, 0),      # 红
    (0, 0, 255),      # 蓝
    (0, 128, 0),      # 绿
    (255, 165, 100),    # 橙
    (255, 165, 135),    # 橙
    (255, 255, 120),    # 黄
]
# 随机字体颜色，但是这个可能不够真实，因为真实场景中文字颜色不是完全随机的
def _random_text_color(self):
    return tuple(np.random.randint(0, 256, size=3).tolist())

class MultilingualTextSampler:
    def __init__(self, wordbank):
        self.wb = json.load(open(wordbank, 'r', encoding="utf-8"))

        
    def is_valid(self, text):
        return 1 <= len(text) <= 30 and text.strip() != ""
        
    def augment_random_case(self, text):
        aug_idx = random.randint(0, len(text)-1)
        if text[aug_idx].isupper():
            aug_text = text[:aug_idx] + text[aug_idx].lower() + text[aug_idx+1:]
        elif text[aug_idx].islower():
            aug_text = text[:aug_idx] + text[aug_idx].upper() + text[aug_idx+1:]
        else:
            aug_text = text
        return aug_text.strip()
        

    def augment_spacing(self, text):
        if random.random() > 0.5:
             return text
        if random.random() < 0.3:
            text = text.replace(" ", "  ")
        if random.random() < 0.2:
            text = " " + text
        return text
        
    def augment_case(self, text):
        p = random.random()
        if p < 0.3:
            return text.upper()
        elif p > 0.8:
            return text.lower()
        else:
            return text.title()
        
    def sample(self, difficulty = "L2"):
        p = random.random()
        diff_level = int(difficulty[-1])
        # diff_level = 3， 4 才进行augment
        if p < 0.3:
            # 英文
            text = random.choice(self.wb["en_high"])
            if diff_level > 2:
                aug_text = self.augment_case(text)
                toss = random.random()
                if toss > 0.7:
                    aug_text = self.augment_random_case(aug_text)
            else:
                aug_text = text
        elif p < 0.4:
            # 中文
            text = random.choice(self.wb["en_mid"])
            if diff_level > 2:
                aug_text = self.augment_case(text)
                toss = random.random()
                if toss > 0.7:
                    aug_text = self.augment_random_case(aug_text)
            else:
                aug_text = text
        elif p < 0.5:
            text = random.choice(self.wb["en_low"])
            if diff_level > 2:
                aug_text = self.augment_case(text)
                toss = random.random()
                if toss > 0.7:
                    aug_text = self.augment_random_case(aug_text)
            else:
                aug_text = text
        elif p < 0.65:
            text = random.choice(self.wb["zh_word"])
            aug_text = text
        elif p < 0.75:
            text = random.choice(self.wb["zh_word_extend"])
            aug_text = text
        elif p < 0.85:
            text = random.choice(self.wb["numbers"])
            aug_text = text
        else:
            text = random.choice(self.wb["numbers_mix"])
            aug_text = text
        print(f"sample text:{text}")

        if diff_level > 2:
            aug_text = self.augment_spacing(aug_text)
        
        if not self.is_valid(aug_text):
            return self.sample()
        return text, aug_text

class SimpleBackgroundSampler:
    def sample(self, size=(256, 256)) -> Image.Image:
        bg = np.random.randint(180, 255, size + (3,), dtype=np.uint8)
        return Image.fromarray(bg)

class ExistBackgroundSampler:
    def __init__(self, bg_dir: str):
        self.bg_paths = [
            os.path.join(bg_dir, p)
            for p in os.listdir(bg_dir)
            if p.lower().endswith((".jpg", ".png"))
        ]
        
        
        assert len(self.bg_paths) > 0, "No background images found!"

    def sample(self, size=(256, 256)) -> Image.Image:
        path = random.choice(self.bg_paths)
        print(f"choose bg path:{path}")
        img = cv2.imread(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        h, w = img.shape[:2]
        th, tw = size

        # 随机裁剪
        if h > th and w > tw:
            y = random.randint(0, h - th)
            x = random.randint(0, w - tw)
            img = img[y:y+th, x:x+tw]
        else:
            img = cv2.resize(img, (tw, th))
        if random.random() < 0.1 :
            k = 2 * 2 + 1
            img = cv2.GaussianBlur(img, (k, k), 0)
        return Image.fromarray(img), path
   
class Composer:
    def compose(self, bg, text_img, polygons):
        try:
            if not isinstance(text_img, Image.Image): 
                text_img = Image.fromarray(text_img, "RGBA")
        except Exception as e:
            print(f"exception:{e}")
            pass
            
        # text_img 已经是 PIL.Image(RGBA)
        assert isinstance(text_img, Image.Image)
        assert text_img.mode == "RGBA"
        
        bw, bh = bg.size
        tw, th = text_img.size
        if tw > bw or th > bh:
            text_img = text_img.resize((min(tw, bw), min(th, bh)), resample=Image.Resampling.LANCZOS)
            tw, th = text_img.size
            
        
        x = random.randint(0, bw - tw)
        y = random.randint(0, bh - th)

        bg.alpha_composite(text_img, dest=(x, y))
        for i in range(len(polygons)):
            
            polygons[i]["polygon"] = polygons[i]["polygon"] + np.array([x, y])
            polygons[i]["polygon"] = polygons[i]["polygon"].tolist()
        return bg, polygons

def is_english_only(text):
    """判断字符串是否只包含英文字母、数字和基本标点"""
    # 允许：英文字母、数字、空格、基本标点
    pattern = re.compile(r'^[A-Za-z0-9\s.,!?;:\'"-]+$')
    return bool(pattern.match(text))

def contains_chinese(text):
    """检查字符串是否包含中文字符"""
    import re
    pattern = re.compile(r'[\u4e00-\u9fff]+')  # 基本汉字范围
    return bool(pattern.search(text))

FONT_GAUSSIAN_RULES = {
    1:  dict(mu=68, sigma=10, min=40, max=90),
    2:  dict(mu=65, sigma=9,  min=40, max=90),
    3:  dict(mu=62, sigma=8,  min=40, max=90),
    4:  dict(mu=60, sigma=7,  min=40, max=90),
    # 5:  dict(mu=32, sigma=6,  min=22, max=52),
    "6+": dict(mu=50, sigma=5, min=40, max=90),
}


def gaussian_font_size(mu, sigma, min_size, max_size):
    size = int(np.random.normal(mu, sigma))
    return int(np.clip(size, min_size, max_size))

def font_size_gaussian_advanced(text):
    words = text.split()
    n = len(words)
    avg_len = sum(len(w) for w in words) / max(1, n)

    rule = FONT_GAUSSIAN_RULES.get(n, FONT_GAUSSIAN_RULES["6+"])
    mu, sigma = rule["mu"], rule["sigma"]

    # 长单词整体缩小
    if avg_len > 8:
        mu *= 0.85
    elif avg_len < 4:
        mu *= 1.05

    return gaussian_font_size(mu, sigma, rule["min"], rule["max"])

class TextLayerGenerator:
    def __init__(self, fonts_path_en, fonts_path_ch, image_size, min_font=40, max_font=90, 
                 max_rotate=45, max_attempts=50, perspective=True, max_perspective=0.3, blur = 0):
        self.fonts_en = [os.path.join(fonts_path_en,item) for item in os.listdir(fonts_path_en) if os.path.isfile(os.path.join(fonts_path_en,item))]
        self.fonts_ch = [os.path.join(fonts_path_ch,item) for item in os.listdir(fonts_path_ch) if os.path.isfile(os.path.join(fonts_path_ch,item))]
        # self.fonts_en, self.fonts_ch = fonts_path_en, fonts_path_ch
        self.image_size = image_size
        self.min_font = min_font
        self.max_font = max_font
        self.max_rotate = max_rotate
        self.max_attempts = max_attempts
        self.perspective = perspective
        self.max_perspective = max_perspective
        self.blur = blur

    def random_color(self):
        # return tuple(random.randint(0, 255) for _ in range(3))
        return random.choice(REAL_TEXT_COLORS)
    def generate_layer(self, texts, alpha=255):
        W, H = self.image_size
        text_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        placed_polygons = []
        max_overlap = math.ceil(len(texts)*0.5)
        success_text = []
        success_text_idx = []
        for idx, text in enumerate(texts):
            print(f"----------- drawing text:{text} -----------")
            if contains_chinese(text):
                
                font_type = random.choice(self.fonts_ch)
                print(f"ch_text:{font_type} for {text}")
            else:
                font_type = random.choice(self.fonts_en)
                print(f"en_text:{font_type} for {text}")
            font_size = font_size_gaussian_advanced(text)
            
            # font_size = random.randint(self.min_font, self.max_font)
            # if num_words == 1:
            #     base = random.randint(60, self.max_font)
            # elif num_words <= 4:
            #     base = random.randint(45, 70)
            # else:
            #     base = random.randint(self.min_font, 70)
            # if avg_len > 8:
            #     base = int(base *0.85)
                
            
            print(f"font_size:{font_size}")
            font = ImageFont.truetype(font_type, font_size)

            dummy = Image.new("RGB", (W, H))
            draw = ImageDraw.Draw(dummy)
            text_bbox = draw.textbbox((0, 0), text, font=font)
            w, h = text_bbox[2] - text_bbox[0], text_bbox[3] - text_bbox[1]
            if w == 0 or h == 0:
                print(f"drop out this text: {text} due to zero w or h")
                continue
            scale = min(1.0, (W-20) / w, (H-20) / h)
            font_size = max(self.min_font, int(font_size * scale))
            font = ImageFont.truetype(font_type, font_size)
            text_bbox = draw.textbbox((0, 0), text, font=font)
            x0, y0, x1, y1 = text_bbox
            w, h = text_bbox[2] - text_bbox[0], text_bbox[3] - text_bbox[1]

            PAD = int(font_size * 0.4)
            txt_img = Image.new("RGBA", (w + 2*PAD, h + 2*PAD), (0, 0, 0, 0))
            draw_txt = ImageDraw.Draw(txt_img)
            color = self.random_color()
            alpha = random.randint(150, 255)
            draw_txt.text((PAD-x0, PAD-y0), text, font=font, fill=(*color, alpha))

            # 原始 polygon 顶点
            src_pts = np.array([[PAD-x0,PAD-y0],[w+PAD-x0,PAD-y0],[w+PAD-x0,h+PAD-y0],[PAD-x0,h+PAD-y0]], dtype=np.float32)

            # draw_txt.text((PAD, PAD), text, font=font, fill=(*color, alpha))

            # # 原始 polygon 顶点
            # src_pts = np.array([[PAD,PAD],[w+PAD,PAD],[w+PAD,h+PAD],[PAD,h+PAD]], dtype=np.float32)

            # 随机旋转
            if isinstance(self.max_rotate, list):
                toss = random.random()
                print(f"toss:{toss}")
                if toss > 0.95:
                    angle = random.choice(self.max_rotate[1:])
                else:
                    angle = random.uniform(-self.max_rotate[0], self.max_rotate[0])
            else:
                angle = random.uniform(-self.max_rotate, self.max_rotate)
            print(f"angle:{angle}")
            if angle != 0:
                
                # center = np.array([txt_img.width/2, txt_img.height/2])
                # M_rot = cv2.getRotationMatrix2D(tuple(center), angle, 1.0)
                # # 更新 polygon 顶点
                # ones = np.ones((4,1))
                # pts_hom = np.hstack([src_pts, ones])
                # src_pts = (M_rot @ pts_hom.T).T
                txt_img_cv = cv2.cvtColor(np.array(txt_img), cv2.COLOR_RGBA2BGRA)

                M_rot = cv2.getRotationMatrix2D(
                    (txt_img.width / 2, txt_img.height / 2),
                    angle,
                    1.0
                )
                
                txt_img_cv = cv2.warpAffine(
                    txt_img_cv,
                    M_rot,
                    (txt_img.width, txt_img.height),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(0,0,0,0)
                )
                
                txt_img = Image.fromarray(cv2.cvtColor(txt_img_cv, cv2.COLOR_BGRA2RGBA))
                
                # polygon 同步
                pts_hom = np.hstack([src_pts, np.ones((4,1))])
                src_pts = (M_rot @ pts_hom.T).T

            # 旋转后的文字图
            # txt_img = txt_img.rotate(angle, expand=True)
            tw, th = txt_img.size

            # 随机透视
            if self.perspective:
                max_offset_x = tw * self.max_perspective
                max_offset_y = th * self.max_perspective
                dst_pts = np.float32([
                    [random.uniform(0, max_offset_x), random.uniform(0, max_offset_y)],
                    [tw - random.uniform(0, max_offset_x), random.uniform(0, max_offset_y)],
                    [tw - random.uniform(0, max_offset_x), th - random.uniform(0, max_offset_y)],
                    [random.uniform(0, max_offset_x), th - random.uniform(0, max_offset_y)]
                ])
                M_persp = cv2.getPerspectiveTransform(np.float32([[0,0],[txt_img.width,0],[txt_img.width,txt_img.height],[0,txt_img.height]]), dst_pts)
                txt_img_cv = cv2.cvtColor(np.array(txt_img), cv2.COLOR_RGBA2BGRA)
                txt_img_cv = cv2.warpPerspective(txt_img_cv, M_persp, (tw, th), borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0,0))
                txt_img = Image.fromarray(cv2.cvtColor(txt_img_cv, cv2.COLOR_BGRA2RGBA))
                # 更新 polygon
                pts_hom = np.hstack([src_pts, np.ones((4,1))])
                src_pts = (M_persp @ pts_hom.T).T
                src_pts = src_pts[:, :2] / src_pts[:, 2:3]  # 齐次坐标归一化
            # 模糊处理
            if self.blur:
                k = self.blur * 2 + 1
                txt_img = cv2.GaussianBlur(np.array(txt_img), (k, k), 0)
                txt_img = Image.fromarray(txt_img)


            # 尝试找到不重叠位置
            max_x = max(0, W - tw)
            max_y = max(0, H - th)
            
            for attempt in range(self.max_attempts):
                x = random.randint(0, max_x)
                y = random.randint(0, max_y)
                overlap_flag = False
                overlap_count = 0
                for poly in placed_polygons:
                    px, py, pw, ph = poly['bbox']
                    if not (x + tw < px or x > px + pw or y + th < py or y > py + ph):
                        overlap_flag = True
                        overlap_count += 1
                        if overlap_count > max_overlap:
                            break
                if not overlap_flag:
                    break
            if overlap_count > max_overlap:
                print(f"drop out this text: {text}. overlap_count {overlap_count}, max_overlap:{max_overlap},")
                continue
            # 粘贴文字
            text_layer.alpha_composite(txt_img, dest=(x, y))

            # polygon 加上偏移
            polygon = src_pts + np.array([x, y], dtype=np.float32)

            placed_polygons.append({
                "text": text, # aug_text
                "bbox": (x, y, tw, th),
                "polygon": polygon,
                "font_size": font_size,
                "color": color,
                "angle": angle,
            })
            success_text.append(text)
            success_text_idx.append(idx)

        return text_layer, placed_polygons, success_text, success_text_idx

class SceneTextImageGenerator:
    def __init__(self, fonts, image_size, wordbank_path, difficulty="L2"):
        self.difficulty = difficulty
        cfg = DIFFICULTY_CONFIG[difficulty]
        fonts_en, fonts_ch = fonts["en"], fonts["ch"]
        self.image_size = image_size
        self.text_gen = TextLayerGenerator(fonts_en, fonts_ch, image_size, 
                                           max_rotate=cfg["rotation"], 
                                           max_perspective=cfg["perspective"], 
                                           blur = cfg["blur"])
     
        self.composer = Composer()
        # self.bg_sampler = bg_sampler
        # self.text_sampler = text_sampler
        self.text_sampler = MultilingualTextSampler(wordbank_path)
        # self.bg_sampler = SimpleBackgroundSampler()
        self.bg_sampler = ExistBackgroundSampler("/mnt/petrelfs/linhan/datasets/SelfGen_TextRec/landscape_dataset_filtered/")
       
        diff_num = {
            "L1": [1, 6],
            "L2": [2, 8],
            "L3": [3, 9],
            "L4": [3, 9]
        }
        self.text_num = diff_num[self.difficulty]
        
    def generate(self):
        text_num = random.randint(self.text_num[0], self.text_num[1])
        texts = []
        aug_texts = []
        for i in range(text_num):
            text, aug_text = self.text_sampler.sample(self.difficulty)
            texts.append(text)
            aug_texts.append(aug_text)
        print(f"texts:{texts}")
        # num_words = len(texts)
        # avg_len = sum(len(w) for w in texts) / max(1, num_words)

        text_img, placed_polygons, success_aug_text, success_text_idx = self.text_gen.generate_layer(aug_texts)
        # font_size = random.randint(25, 72)
        success_text = [texts[i] for i in success_text_idx]
        
        
        
        # Image.fromarray(text_img, "RGBA")
        bg, bg_path = self.bg_sampler.sample(self.image_size)
        bg = bg.convert("RGBA")
        # plt.imshow(bg)
        # bg0, polygon0 = self.composer.compose(bg, text_img, polygon)
        # bg1, polygon1 = self.composer.compose(bg, text_img1, polygon)
        # bg2, polygon2 = self.composer.compose(bg, text_img2, polygon)
        bg4, polygons4 = self.composer.compose(bg, text_img, placed_polygons)
        bbox_text = None
        # bbox_aug_text = None
        if self.difficulty == "L1":
            # 随机选择一个word画boundingbox
            if len(success_text) > 1:
                # 只对>1个单词进行画框操作
                random_idx = random.randint(0, len(success_text)-1)
                bbox_text = success_text[random_idx]
                # bbox_aug_text = success_aug_text[random_idx]
                rand_polygon_bbox = polygons4[random_idx]['bbox']
                bbox = (rand_polygon_bbox[0], rand_polygon_bbox[1], rand_polygon_bbox[0] + rand_polygon_bbox[2], rand_polygon_bbox[1] + rand_polygon_bbox[3])
                draw = ImageDraw.Draw(bg4)
                draw.rectangle(bbox, outline=(0, 0, 255), width = 3)
                
        return {
            # "image_before": text_img_before,
            # "image2": text_img2[:, :, :3],
            # "image1": np.array(bg1)[:, :, :3],
            # "image2": np.array(bg2)[:, :, :3],
            "image": np.array(bg4)[:, :, :3],
            # "text": texts,
            "polygon": polygons4,
            "difficulty": self.difficulty,
            "success_text": success_text,
            "success_aug_text": success_aug_text,
            "bbox_text": bbox_text,
            # "bbox_aug_text": bbox_aug_text,
            "bg_path": bg_path
        }
     
    
if __name__ == "__main__":
    all_fonts = {
    "en": "/mnt/petrelfs/linhan/code/ReasoningData/generation/text_fonts_en/",
    "ch": "/mnt/petrelfs/linhan/code/ReasoningData/generation/text_fonts_ch/"
    }
    target_num = 5000
    level_num = int(target_num/4)
    image_dir = "/mnt/petrelfs/linhan/datasets/SelfGen_TextRec/text_plus_bg"
    if not os.path.exists(image_dir):
        os.makedirs(image_dir, exist_ok=True)
    graph_map = []
    for i in [3]:
        gen = SceneTextImageGenerator(all_fonts, image_size=(640,640), wordbank_path = "/mnt/petrelfs/linhan/code/ReasoningData/generation/wordbank/wordbank_v1.json",difficulty=f"L{i+1}")
        for j in tqdm(range(level_num)):
            print("========Drawing Image Begin========")
            sample = gen.generate()
            print(f"successfully generate {len(sample['success_text'])} text")
            print("========Drawing Image End========")
            image_id = f"l{i+1}_{j}_new"
            image_path = os.path.join(image_dir, "images", f"{image_id}.jpg")
            cv2.imwrite(image_path, sample["image"])
            image_info = {
                "image_id": image_id,
                "difficulty": sample['difficulty'],
                "success_text": sample['success_text'],
                "success_aug_text": sample['success_aug_text'],
                "bbox_text": sample['bbox_text'],
                # "bbox_aug_text": sample['bbox_aug_text'],
                "detail_info": sample['polygon'],
                "image_path": image_path,
                "bg_path": sample['bg_path']
            }
            graph_map.append(image_info)

    with open(os.path.join(image_dir, "graph_map_L4.json"), 'w') as f:
        json.dump(graph_map, f, ensure_ascii=False, indent=4)
    print(f"done!")
            
