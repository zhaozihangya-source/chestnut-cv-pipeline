import os
import shutil
from ultralytics import YOLO

# ================= 配置區 =================
# 確保路徑指向你最新的 V2.0 模型
MODEL_PATH = "Chestnut_Dataset/runs/segment/train3/weights/best.pt"
IMG_DIR = "input_images"
AUTO_PASS_DIR = "Chestnut_Dataset/auto_pass" 
TO_REVIEW_DIR = "Chestnut_Dataset/to_review" 
CONF_THRESHOLD = 0.85  # 高於 0.85 分，我們就相信 AI，不用手點
# ==========================================

os.makedirs(os.path.join(AUTO_PASS_DIR, "images"), exist_ok=True)
os.makedirs(os.path.join(AUTO_PASS_DIR, "labels"), exist_ok=True)
os.makedirs(TO_REVIEW_DIR, exist_ok=True)

print(f"🧠 正在喚醒板栗樹專家 V2.0...")
model = YOLO(MODEL_PATH)

print(f"🚀 開始全自動掃描圖片...")
# 使用 mps 加速，這會讓你的 M4 晶片飛起來
results = model.predict(source=IMG_DIR, conf=0.2, device='mps', stream=True)

auto_count = 0
review_count = 0

for r in results:
    img_name = os.path.basename(r.path)
    
    # 如果 AI 很有把握（最高置信度大於閾值）
    if len(r.boxes) > 0 and r.boxes.conf.max().item() >= CONF_THRESHOLD:
        # 直接把這張圖視為「正確答案」，保存標籤和圖片
        label_name = img_name.rsplit('.', 1)[0] + ".txt"
        r.save_txt(os.path.join(AUTO_PASS_DIR, "labels", label_name))
        shutil.copy(r.path, os.path.join(AUTO_PASS_DIR, "images", img_name))
        auto_count += 1
        print(f"✅ [自動通過] {img_name} (信心值: {r.boxes.conf.max().item():.2f})")
    else:
        # AI 沒把握，交給老闆（你）親自審核
        shutil.copy(r.path, os.path.join(TO_REVIEW_DIR, img_name))
        review_count += 1
        print(f"⚠️ [需要審核] {img_name}")

print("\n" + "="*40)
print(f"🏁 全自動標註結束！")
print(f"💪 AI 幫你搞定了 {auto_count} 張圖，你一眼都不用看！")
print(f"🧐 剩下的 {review_count} 張太難，請去 {TO_REVIEW_DIR} 檔案夾人工修正。")
print("="*40)
