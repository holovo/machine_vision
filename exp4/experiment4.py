import torch
import torchvision
import cv2
import numpy as np
import os
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights

def get_coco_names():
    """
    COCO 数据集的类别名称
    """
    return [
        '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
        'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'N/A', 'stop sign',
        'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
        'elephant', 'bear', 'zebra', 'giraffe', 'N/A', 'backpack', 'umbrella', 'N/A', 'N/A',
        'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
        'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
        'bottle', 'N/A', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl',
        'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza',
        'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'N/A', 'dining table',
        'N/A', 'N/A', 'toilet', 'N/A', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
        'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'N/A', 'book',
        'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
    ]

def load_model():
    """
    加载预训练的 Faster R-CNN 模型
    """
    print("Loading Faster R-CNN model...")
    # 使用最新的权重枚举方式
    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    model = fasterrcnn_resnet50_fpn(weights=weights)
    model.eval()
    return model, weights.transforms()

def detect_bicycles(image_path, output_path, threshold=0.8):
    """
    检测图像中的共享单车
    """
    # 1. 读取图像
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Unable to load image at {image_path}")
        return

    # 转换颜色空间 BGR -> RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # 2. 加载模型和预处理
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    print(f"Using device: {device}")
    
    model, preprocess = load_model()
    model.to(device)

    # 预处理图像
    # preprocess 需要 PIL Image 或 Tensor (0-1, CHW)
    # 这里我们将 numpy array 转换为 tensor 并归一化
    input_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
    input_tensor = input_tensor.to(device).unsqueeze(0) # 添加 batch 维度

    # 3. 推理
    print("Detecting objects...")
    with torch.no_grad():
        prediction = model(input_tensor)

    # 4. 解析结果
    # 保留张量用于非极大值抑制 (NMS)
    boxes = prediction[0]['boxes']
    labels = prediction[0]['labels']
    scores = prediction[0]['scores']

    coco_names = get_coco_names()
    bicycle_class_id = coco_names.index('bicycle')

    print(f"Found {len(boxes)} objects total.")
    
    # 筛选自行车类别和置信度阈值
    mask = (labels == bicycle_class_id) & (scores > threshold)
    bicycle_boxes = boxes[mask]
    bicycle_scores = scores[mask]

    # 应用非极大值抑制 (NMS)
    # iou_threshold 控制重叠度，值越小去除的重叠框越多
    keep_indices = torchvision.ops.nms(bicycle_boxes, bicycle_scores, iou_threshold=0.4)
    
    final_boxes = bicycle_boxes[keep_indices].cpu().numpy()
    final_scores = bicycle_scores[keep_indices].cpu().numpy()

    print(f"Detected {len(final_boxes)} bicycles.")
    
    for box, score in zip(final_boxes, final_scores):
        box = box.astype(int)
        x1, y1, x2, y2 = box
        
        # 绘制边界框
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # 绘制标签
        label_text = f"Bicycle: {score:.2f}"
        cv2.putText(img, label_text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # 5. 保存结果
    cv2.imwrite(output_path, img)
    print(f"Result saved to {output_path}")

if __name__ == "__main__":
    # 使用绝对路径
    script_dir = os.path.dirname(os.path.abspath(__file__))
    image_path = os.path.join(script_dir, 'photo.jpg')
    output_path = os.path.join(script_dir, 'bicycle_detection_result.jpg')
    
    detect_bicycles(image_path, output_path, threshold=0.5)
