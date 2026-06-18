import os
import cv2

# 配置路径
MASK_DIR = "output_masks"       # 刚才保存 mask 的文件夹
OUTPUT_TXT_DIR = "yolo_labels"  # 生成的 txt 存放文件夹

os.makedirs(OUTPUT_TXT_DIR, exist_ok=True)

print("🔄 开始将 Mask 转换为 YOLO 多边形格式...")

for mask_name in os.listdir(MASK_DIR):
    if not mask_name.endswith("_mask.png"):
        continue
        
    mask_path = os.path.join(MASK_DIR, mask_name)
    # 读取灰度图
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None: continue
    
    h, w = mask.shape
    
    # 提取轮廓 (Contours)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    txt_name = mask_name.replace("_mask.png", ".txt")
    txt_path = os.path.join(OUTPUT_TXT_DIR, txt_name)
    
    with open(txt_path, "w") as f:
        for contour in contours:
            # 过滤掉太小的噪点 (比如只有几个像素的误判)
            if cv2.contourArea(contour) < 50:
                continue
                
            # YOLO 格式: class_id x1 y1 x2 y2 ... (归一化到 0-1)
            # 这里的 class_id 是 0，代表我们的唯一类别：板栗树枝条
            line = "0 "
            for point in contour:
                x = point[0][0] / w
                y = point[0][1] / h
                line += f"{x:.6f} {y:.6f} "
            f.write(line.strip() + "\n")

print(f"✅ 转换完成！所有的 TXT 标签都存放在 {OUTPUT_TXT_DIR} 文件夹中了。")