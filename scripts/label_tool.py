import os
import cv2
import numpy as np
import torch
import json
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

# ================= 核心配置区 =================
INPUT_DIR = "input_images"   # 原图所在文件夹
OUTPUT_DIR = "output_masks"  # 结果输出文件夹（Mask图片和JSON记录）
MODEL_CFG = "configs/sam2.1/sam2.1_hiera_s.yaml" 
MODEL_CKPT = "checkpoints/sam2.1_hiera_small.pt" 
# ============================================

# 1. 初始化 M4 芯片的底层加速引擎 (MPS)
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"🚀 正在使用加速设备: {device}")

sam2_model = build_sam2(MODEL_CFG, MODEL_CKPT, device=device)
predictor = SAM2ImagePredictor(sam2_model)

# 确保输出目录存在
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 获取所有支持的图片文件
image_files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

if not image_files:
    print("❌ input_images 文件夹里没有找到图片，请先放几张进去！")
    exit()

# 全局状态变量
input_points = []
input_labels = []
current_image = None
display_image = None
current_mask = None

def update_mask():
    """核心推理与渲染引擎"""
    global display_image, current_mask
    if not input_points:
        return
        
    pts = np.array(input_points)
    lbls = np.array(input_labels)
    
    try:
        # 让 SAM 2 进行像素级推理
        masks, scores, _ = predictor.predict(
            point_coords=pts,
            point_labels=lbls,
            multimask_output=False
        )
        
        # 维度安全降维与布尔转换
        mask = masks[0]
        if isinstance(mask, torch.Tensor): 
            mask = mask.cpu().numpy()
        mask = np.squeeze(mask)
        mask_uint8 = (mask > 0.0).astype(np.uint8) * 255
        current_mask = mask_uint8 
        
        # 创建纯红色的遮罩层
        color_overlay = np.zeros_like(current_image)
        color_overlay[:] = (0, 0, 255) # BGR 中的红色
        
        alpha = 0.5 # 遮罩透明度
        display_image = current_image.copy()
        roi = display_image[mask_uint8 == 255]
        
        # 安全混色叠加
        if len(roi) > 0:
            temp_img = current_image.copy()
            cv2.addWeighted(color_overlay, alpha, temp_img, 1 - alpha, 0, temp_img)
            display_image[mask_uint8 == 255] = temp_img[mask_uint8 == 255]

        # 绘制交互记忆点
        for i, pt in enumerate(input_points):
            if input_labels[i] == 1:
                cv2.circle(display_image, tuple(pt), 4, (0, 255, 0), -1) # 🟢 左键正样本：绿点
            else:
                cv2.circle(display_image, tuple(pt), 4, (255, 0, 0), -1) # 🔴 右键负样本：蓝点
                
        cv2.imshow("Chestnut Label Tool", display_image)
        
    except Exception as e:
        print(f"❌ 推理渲染报错: {e}")

def mouse_callback(event, x, y, flags, param):
    """捕捉鼠标点击事件"""
    global input_points, input_labels

    if event == cv2.EVENT_LBUTTONDOWN:
        print(f"🟢 添加【正样本】: ({x}, {y}) -> 要保留的树干/枝条")
        input_points.append([x, y])
        input_labels.append(1) 
        update_mask()
        
    elif event == cv2.EVENT_RBUTTONDOWN:
        print(f"🔴 添加【负样本】: ({x}, {y}) -> 要剔除的天空/背景")
        input_points.append([x, y])
        input_labels.append(0)
        update_mask()

# 主程序循环
print("\n================ 开始标注 ================")
print("💡 操作指南：")
print("  - [鼠标左键]：点树枝 (保留)")
print("  - [鼠标右键]：点天空/背景 (剔除)")
print("  - [按键 Y]：保存当前结果并进入下一张")
print("  - [按键 N]：清空当前点，重新标注")
print("  - [按键 Q]：安全退出")
print("========================================\n")

for img_name in image_files:
    img_path = os.path.join(INPUT_DIR, img_name)
    current_image = cv2.imread(img_path)
    
    if current_image is None:
        print(f"⚠️ 无法读取图片 {img_name}，已跳过。")
        continue
    
    # 缩小图片以适应屏幕，保证你可以看到全貌
    h, w = current_image.shape[:2]
    current_image = cv2.resize(current_image, (w//2, h//2)) 
    display_image = current_image.copy()
    
    # 将 BGR 转为 RGB，喂给大模型
    image_rgb = cv2.cvtColor(current_image, cv2.COLOR_BGR2RGB)
    print(f"\n📸 正在加载图片特征: {img_name}...")
    predictor.set_image(image_rgb)
    
    input_points = []
    input_labels = []
    current_mask = None
    
    cv2.namedWindow("Chestnut Label Tool")
    cv2.setMouseCallback("Chestnut Label Tool", mouse_callback)
    
    while True:
        cv2.imshow("Chestnut Label Tool", display_image)
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('y'): 
            if current_mask is not None:
                base_name = os.path.splitext(img_name)[0]
                
                # 1. 导出供模型学习的黑白 Mask 图像
                mask_path = os.path.join(OUTPUT_DIR, f"{base_name}_mask.png")
                cv2.imwrite(mask_path, current_mask)
                
                # 2. 导出交互坐标 JSON (论文和微调的核心资产)
                json_path = os.path.join(OUTPUT_DIR, f"{base_name}_points.json")
                memory_data = {
                    "image_name": img_name,
                    "image_size": {"width": w//2, "height": h//2},
                    "interactions": {
                        "points": input_points,
                        "labels": input_labels
                    }
                }
                with open(json_path, 'w', encoding='utf-8') as f:
                    json.dump(memory_data, f, ensure_ascii=False, indent=4)
                    
                print(f"✅ 完美！图片和交互记录均已保存: {base_name}")
            else:
                print("⚠️ 你还没点击任何点呢，暂无内容可保存。")
            break
            
        elif key == ord('n'): 
            input_points = []
            input_labels = []
            display_image = current_image.copy()
            current_mask = None
            print("🔄 重新开始标注当前图片...")
            
        elif key == ord('q'): 
            print("🚪 保存进度，退出程序。")
            cv2.destroyAllWindows()
            exit()

cv2.destroyAllWindows()
print("🎉 所有图片已处理完毕！去写论文吧！")