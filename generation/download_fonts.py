# 下载或确保字体文件存在
import urllib.request
import os

def ensure_fonts():
    """确保字体文件存在，如果不存在则下载"""
    fonts_dir = "/mnt/petrelfs/linhan/code/ReasoningData/generation/text_fonts"
    if not os.path.exists(fonts_dir):
        os.makedirs(fonts_dir)
    
    # 字体文件URL（示例）
    font_urls = {
        "Arial.ttf": "https://github.com/google/fonts/raw/main/apache/roboto/Roboto-Regular.ttf",
        "DIN.ttf": "https://github.com/google/fonts/raw/main/ofl/daysone/DaysOne-Regular.ttf"
    }
    
    downloaded_fonts = []
    for font_name, url in font_urls.items():
        font_path = os.path.join(fonts_dir, font_name)
        if not os.path.exists(font_path):
            print(f"下载字体: {font_name}")
            try:
                urllib.request.urlretrieve(url, font_path)
                print(f"下载完成: {font_path}")
            except Exception as e:
                print(f"下载失败: {e}")
                continue
        
        if os.path.exists(font_path):
            downloaded_fonts.append(font_path)
    
    return downloaded_fonts

# 在主程序前调用
fonts = ensure_fonts()
# if fonts:
#     gen = SceneTextImageGenerator(fonts)
#     sample = gen.generate(difficulty="L3")
# else:
#     print("没有可用的字体文件，使用默认设置")
#     gen = SceneTextImageGenerator()
#     sample = gen.generate(difficulty="L3")