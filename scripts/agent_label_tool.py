import os
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

# ================= 核心配置區 =================
# 1. 專門讀取「需要人工審核」的圖片
INPUT_DIR = "Chestnut_Dataset/to_review"
# 2. 審核完成的 Mask 存放在這裡（與自動通過的區分開）
OUTPUT_DIR = "Chestnut_Dataset/reviewed_masks"
# 3. 使用你最強的 V2.0 腦袋！
YOLO_MODEL_PATH = "Chestnut_Dataset/runs/segment/train3/weights/best.pt" 

SAM_CFG = "configs/sam2.1/sam2.1_hiera_s.yaml"
SAM_CKPT = "checkpoints/sam2.1_hiera_small.pt"
# ===============================================

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"🤖 智能標註助手啟動！正在載入最強權重: {YOLO_MODEL_PATH}")

yolo_model = YOLO(YOLO_MODEL_PATH)
sam_model = build_sam2(SAM_CFG, SAM_CKPT, device=device)
predictor = SAM2ImagePredictor(sam_model)

os.makedirs(OUTPUT_DIR, exist_ok=True)
image_files = sorted([f for f in os.listdir(INPUT_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])

if not image_files:
    print(f"🎉 太棒了！{INPUT_DIR} 裡面沒有圖片，任務已經全部完成！")
    exit()

input_points, input_labels = [], []
current_image, display_image, current_mask = None, None, None

def auto_agent_detect(image):
    """💡 Agent：結合 OpenCV 與 YOLO V2.0 的預判"""
    auto_pts, auto_lbls = [], []
    
    # 1. OpenCV 尋找天空（給予負樣本/右鍵點）
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    sky_mask = cv2.inRange(hsv, np.array([100, 30, 30]), np.array([150, 255, 255]))
    coords = np.column_stack(np.where(sky_mask > 0))
    if len(coords) > 1000:
        for _ in range(3):  # 打 3 個藍點壓制背景
            idx = np.random.randint(0, len(coords))
            auto_pts.append([coords[idx][1], coords[idx][0]]); auto_lbls.append(0)

    # 2. YOLO 尋找樹枝（給予正樣本/左鍵點）
    results = yolo_model(image, conf=0.15, verbose=False) # 閾值調低，讓 AI 盡可能多猜
    for r in results:
        if r.boxes:
            for box in r.boxes.xywh.cpu().numpy():
                auto_pts.append([int(box[0]), int(box[1])]); auto_lbls.append(1)
                
    return auto_pts, auto_lbls

def update_mask():
    global display_image, current_mask
    if not input_points: return
    masks, _, _ = predictor.predict(np.array(input_points), np.array(input_labels), multimask_output=False)
    mask = np.squeeze(masks[0])
    if isinstance(mask, torch.Tensor): mask = mask.cpu().numpy()
    mask_uint8 = (mask > 0.0).astype(np.uint8) * 255
    current_mask = mask_uint8
    
    overlay = current_image.copy()
    overlay[mask_uint8 == 255] = [0, 0, 255] # 預判區域標紅
    display_image = cv2.addWeighted(overlay, 0.4, current_image, 0.6, 0)
    
    for i, pt in enumerate(input_points):
        cv2.circle(display_image, tuple(pt), 4, (0, 255, 0) if input_labels[i] == 1 else (255, 0, 0), -1)
    cv2.imshow("Agent Label Tool (To Review)", display_image)

def mouse_callback(event, x, y, flags, param):
    global input_points, input_labels
    if event == cv2.EVENT_LBUTTONDOWN:
        input_points.append([x, y]); input_labels.append(1); update_mask()
    elif event == cv2.EVENT_RBUTTONDOWN:
        input_points.append([x, y]); input_labels.append(0); update_mask()

print("\n🚀 操作說明：")
print("  [Y] 鍵：保存當前 Mask 並進入下一張")
print("  [N] 鍵：清除所有點，重新自己點")
print("  [Q] 鍵：退出工具")
print("  [左鍵]：增加遺漏的樹枝 (綠點)")
print("  [右鍵]：剔除誤判的背景 (藍點)\n")

count = 0
for img_name in image_files:
    mask_filename = img_name.rsplit('.', 1)[0] + "_mask.png"
    if os.path.exists(os.path.join(OUTPUT_DIR, mask_filename)): continue

    img_path = os.path.join(INPUT_DIR, img_name)
    current_image = cv2.imread(img_path)
    if current_image is None: continue
    
    h, w = current_image.shape[:2]
    # Resize 避免過大圖片卡頓
    current_image = cv2.resize(current_image, (w//2, h//2))
    predictor.set_image(cv2.cvtColor(current_image, cv2.COLOR_BGR2RGB))
    
    # 載入 AI 初稿
    input_points, input_labels = auto_agent_detect(current_image)
    update_mask()
    
    cv2.namedWindow("Agent Label Tool (To Review)")
    cv2.setMouseCallback("Agent Label Tool (To Review)", mouse_callback)
    
    while True:
        cv2.imshow("Agent Label Tool (To Review)", display_image)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('y'):
            if current_mask is not None:
                cv2.imwrite(os.path.join(OUTPUT_DIR, mask_filename), current_mask)
                count += 1
                print(f"✅ 已保存 {img_name} (今日已修復: {count} 張)")
            break
        elif key == ord('n'):
            input_points, input_labels = [], []; update_mask()
        elif key == ord('q'): 
            print("🛑 退出工具，隨時可以回來繼續！")
            exit()

cv2.destroyAllWindows()