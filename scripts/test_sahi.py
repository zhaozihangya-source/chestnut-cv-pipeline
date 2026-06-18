from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

print("🧠 正在加载你的 V2.0 板栗树专家...")
# 注意：SAHI 官方接口中，YOLO11 的底层架构代号依然叫 'yolov8'，这是完全兼容的。
detection_model = AutoDetectionModel.from_pretrained(
    model_type='yolov8',
    model_path='Chestnut_Dataset/runs/segment/train3/weights/best.pt',
    confidence_threshold=0.25,
    device='mps'  # 启用 M4 芯片加速
)

print("🔪 正在启动 SAHI 切片辅助推理 (Slicing Aided Hyper Inference)...")
# 读取那张 AI 觉得很困难的图
image_path = "input_images/IMG_2186.jpeg"

# 核心魔法：把图切成 320x320 的小块，每块让模型看一遍，最后拼起来
result = get_sliced_prediction(
    image_path,
    detection_model,
    slice_height=320,
    slice_width=320,
    overlap_height_ratio=0.2,
    overlap_width_ratio=0.2
)

# 导出画好 Mask 的结果图
result.export_visuals(export_dir="sahi_test_result")
print("✅ SAHI 推理完成！")
print("👉 请去 segment-anything-2/sahi_test_result 文件夹查看结果！")
