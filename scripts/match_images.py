import os
import shutil

# ================= 路径配置 =================
ORIGINAL_IMG_DIR = "input_images"               # 你存放 500 张原图的文件夹
MASK_DIR = "output_masks"                       # 你截图里存放 _mask.png 的文件夹
YOLO_IMG_DIR = "Chestnut_Dataset/images/train"  # YOLO 训练需要的原图存放地
# ============================================

# 确保 YOLO 的图片目录存在
os.makedirs(YOLO_IMG_DIR, exist_ok=True)

print("🔍 开始从 500 张原图中精准提取已标注的图片...")

copied_count = 0
missing_count = 0

# 遍历你辛辛苦苦抠出来的 mask
for mask_filename in os.listdir(MASK_DIR):
    if mask_filename.endswith("_mask.png"):
        # 剥离后缀，提取纯净的基础文件名 (例如: "IMG_2209_mask.png" -> "IMG_2209")
        base_name = mask_filename.replace("_mask.png", "")
        
        # 考虑到原图可能是 .jpg, .jpeg, 或 .png，我们依次去原图库里找
        found = False
        for ext in [".jpg", ".jpeg", ".png", ".JPG"]:
            original_img_path = os.path.join(ORIGINAL_IMG_DIR, base_name + ext)
            
            if os.path.exists(original_img_path):
                # 找到了！把它复制到 YOLO 的大本营
                target_path = os.path.join(YOLO_IMG_DIR, base_name + ext)
                shutil.copy2(original_img_path, target_path)
                print(f"➡️ 成功提取: {base_name}{ext}")
                copied_count += 1
                found = True
                break # 找到了就跳出扩展名寻找循环
                
        if not found:
            print(f"⚠️ 警告: 找不到 {base_name} 对应的原图！请检查 input_images 文件夹。")
            missing_count += 1

print("\n================ 统计报告 ================")
print(f"✅ 成功提取并复制原图: {copied_count} 张")
if missing_count > 0:
    print(f"❌ 丢失匹配的原图: {missing_count} 张")
print(f"📁 请前往 {YOLO_IMG_DIR} 查看你的 YOLO 训练图片！")
print("==========================================")