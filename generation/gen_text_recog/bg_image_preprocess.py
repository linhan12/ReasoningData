import os
import cv2

def BackgroundPreprocess(path_list):
    # path_list = [os.path.join(image_dir, path) for path in os.listdir(image_dir)]
    quality_path = []
    for path in path_list:
        img = cv2.imread(path)
        # 去除“极端模糊 or 纯色”背景（必做）
        gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
        blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
        if blur_score < 100:
            continue
        # 过滤本身含文字的图片 用 Tesseract
        # if detected_text_area > 0.01 * image_area:
        #     continue
        # 对比度&亮度筛选。 
        mean = gray.mean()
        if mean < 50 or mean > 220:
             # 过滤过亮/过暗
            continue
        if gray.std() < 30:
            # 对比度过低
            continue
        # 去除纹理过密的背景
        edges = cv2.Canny(gray, 100, 200)
        edge_density = edges.mean()/255
        if edge_density > 0.15:
            continue
        quality_path.append(path)

    return quality_path


image_dir = "/mnt/petrelfs/linhan/datasets/SelfGen_TextRec/landscape_dataset"
path_list = [os.path.join(image_dir, path) for path in os.listdir(image_dir)]
quality_path = BackgroundPreprocess(path_list)
os.makedirs(image_dir+"_filtered", exist_ok=True)
for each in quality_path:
    img = cv2.imread(each)
    new_path = each.replace("landscape_dataset", "landscape_dataset_filtered") 
    cv2.imwrite(new_path, img)
# save_new_paths = [each.replace("landscape_dataset", "landscape_dataset_filtered") for each in quality_path]

