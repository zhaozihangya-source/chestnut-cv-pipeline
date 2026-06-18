import cv2
import torch
import numpy as np
from ultralytics import YOLO
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

# ====== 配置区 ======
IMG_PATH = "input_images/IMG_2186.jpeg"  # 困难图测试
YOLO_MODEL_PATH = "Chestnut_Dataset/runs/segment/train3/weights/best.pt"
SAM_CFG = "configs/sam2.1/sam2.1_hiera_s.yaml"
SAM_CKPT = "checkpoints/sam2.1_hiera_small.pt"
# ====================

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

print("🧠 1. 加载 YOLO V2.0 (寻找大体轮廓)...")
yolo_model = YOLO(YOLO_MODEL_PATH)

print("🦾 2. 加载 SAM 2 (进行像素级雕花)...")
sam_model = build_sam2(SAM_CFG, SAM_CKPT, device=device)
predictor = SAM2ImagePredictor(sam_model)

# 💡 修复1：直接读取原图，不提前缩小，保留100%细节给模型！
original_image = cv2.imread(IMG_PATH)
if original_image is None:
    print(f"❌ 找不到图片: {IMG_PATH}，请检查路径！")
    exit()

image_rgb = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)

print("🔍 YOLO 正在高清原图上寻找边界框...")
# 💡 修复2：放宽门槛 (conf=0.1)，宁可错杀一千，不可放过一个
results = yolo_model(original_image, conf=0.1, verbose=False)

boxes = []
for r in results:
    if r.boxes:
        for box in r.boxes.xyxy.cpu().numpy():
            boxes.append(box) # [x1, y1, x2, y2]

if not boxes:
    print("⚠️ YOLO 依然没有找到任何目标！可能这张图完全没有树的特征。")
else:
    print(f"🎯 YOLO 找到了 {len(boxes)} 个可疑区域，移交 SAM 2 进行精细抠图...")
    predictor.set_image(image_rgb)
    
    # 将 YOLO 的框直接作为 Prompt 喂给 SAM
    input_boxes = np.array(boxes)
    masks, _, _ = predictor.predict(
        point_coords=None,
        point_labels=None,
        box=input_boxes,
        multimask_output=False
    )
    
    # 在原图上渲染结果
    overlay = original_image.copy()
    for mask in masks:
        mask = np.squeeze(mask)
        overlay[mask > 0.0] = [0, 255, 0]  # 涂成绿色
        
    display_img = cv2.addWeighted(overlay, 0.6, original_image, 0.4, 0)
    
    # 把 YOLO 找的蓝色框画出来
    for box in boxes:
        cv2.rectangle(display_img, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (255, 0, 0), 3)
        
    # 💡 修复3：只在最后输出显示时缩小图片，防止屏幕装不下
    h, w = display_img.shape[:2]
    display_img_resized = cv2.resize(display_img, (w//3, h//3))
    
    print("✅ 渲染完成！请查看弹出的窗口。")
    cv2.imshow("YOLO Box + SAM Mask (高清处理版)", display_img_resized)
    cv2.waitKey(0)
    cv2.destroyAllWindows()