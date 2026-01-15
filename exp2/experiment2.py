import cv2
import numpy as np
import matplotlib.pyplot as plt

def process_image(image_path):
    """
    车道线检测主函数 - 融合了CLAHE增强、HLS颜色提取、形态学优化和最大连通域筛选
    """
    # 1. 图像读取
    image = cv2.imread(image_path)
    if image is None:
        print(f"错误：无法加载路径为 {image_path} 的图像。")
        return

    height, width = image.shape[:2]
    
    # 2. 预处理：CLAHE 光照均衡化 (增强对比度)
    # 将图像转换为 LAB 颜色空间，对 L 通道进行 CLAHE
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    cl = clahe.apply(l_channel)
    limg = cv2.merge((cl, a, b))
    enhanced_image = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    
    # 3. 颜色与亮度提取
    # 3.1 HLS 颜色空间提取黄色和白色
    hls = cv2.cvtColor(enhanced_image, cv2.COLOR_BGR2HLS)
    
    # 白色掩膜 (放宽阈值，因为CLAHE已经增强了对比度)
    lower_white = np.array([0, 200, 0])
    upper_white = np.array([180, 255, 255])
    white_mask = cv2.inRange(hls, lower_white, upper_white)
    
    # 黄色掩膜
    lower_yellow = np.array([15, 30, 100])
    upper_yellow = np.array([35, 204, 255])
    yellow_mask = cv2.inRange(hls, lower_yellow, upper_yellow)
    
    # 3.2 灰度高亮提取 (作为补充)
    gray = cv2.cvtColor(enhanced_image, cv2.COLOR_BGR2GRAY)
    # 中值滤波去噪
    blurred = cv2.medianBlur(gray, 5)
    # 二值化，提取高亮部分
    ret, bright_mask = cv2.threshold(blurred, 200, 255, cv2.THRESH_BINARY)
    
    # 合并所有掩膜
    combined_binary = cv2.bitwise_or(white_mask, yellow_mask)
    combined_binary = cv2.bitwise_or(combined_binary, bright_mask)
    
    # 4. ROI 感兴趣区域掩膜
    
    # 六边形 ROI 参数配置
    # 顶部 (地平线附近)
    top_y = 0.17          # 顶部高度 (越小越远，根据图片地平线调整)
    top_left_x = 0.46     # 顶部左侧 x 比例 (控制远处路口宽度)
    top_right_x = 0.54    # 顶部右侧 x 比例
    
    # 中间折点 (控制视野何时延伸到图像边缘)
    # 这个值决定了红色框从哪里开始离开图像左右边缘向中间收缩
    mid_y = 0.35           # 折点高度 (0.0顶 - 1.0底)
    
    mask = np.zeros_like(combined_binary)
    
    # 定义六边形顶点：左下 -> 左中 -> 左上 -> 右上 -> 右中 -> 右下
    polygons = np.array([
        [
            (0, height),                                     # 1. 左下角 (全宽)
            (0, int(height * mid_y)),                        # 2. 左侧边缘折点
            (int(width * top_left_x), int(height * top_y)),  # 3. 顶部左侧
            (int(width * top_right_x), int(height * top_y)), # 4. 顶部右侧
            (width, int(height * mid_y)),                    # 5. 右侧边缘折点
            (width, height)                                  # 6. 右下角 (全宽)
        ]
    ], dtype=np.int32)
    
    cv2.fillPoly(mask, polygons, 255)
    roi_binary = cv2.bitwise_and(combined_binary, mask)
    
    # 可视化 ROI (画在原图副本上用于调试)
    roi_check_img = image.copy()
    cv2.polylines(roi_check_img, polygons, True, (0, 0, 255), 5)
    
    # 5. 形态学处理
    # 开运算：去除细小噪点
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    opened = cv2.morphologyEx(roi_binary, cv2.MORPH_OPEN, kernel_open)
    
    # 垂直方向膨胀：连接虚线段 (关键步骤)
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 50))
    dilated = cv2.dilate(opened, kernel_dilate, iterations=1)
    
    # 6. 连通域筛选 (去噪核心)
    # 过滤掉面积过小的区域
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    clean_mask = np.zeros_like(dilated)
    min_area_threshold = 500 # 面积阈值
    
    if len(contours) > 0:
        for contour in contours:
            if cv2.contourArea(contour) > min_area_threshold:
                cv2.drawContours(clean_mask, [contour], -1, 255, -1)
    
    # 7. 边缘检测 (在纯净掩膜上进行)
    edges = cv2.Canny(clean_mask, 50, 150)
    
    # 8. 霍夫直线检测
    lines = cv2.HoughLinesP(
        edges, 
        rho=1, 
        theta=np.pi/180, 
        threshold=20, 
        minLineLength=20, 
        maxLineGap=200 # 允许较大的断裂，连接虚线
    )
    
    # 9. 绘制结果
    result_img = image.copy()
    line_image = np.zeros_like(image)
    
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            # 斜率过滤：去除过于水平的线
            if x2 != x1:
                slope = (y2 - y1) / (x2 - x1)
                if abs(slope) > 0.2: 
                    cv2.line(line_image, (x1, y1), (x2, y2), (0, 255, 0), 5)
            else:
                cv2.line(line_image, (x1, y1), (x2, y2), (0, 255, 0), 5)
            
    result_img = cv2.addWeighted(result_img, 0.8, line_image, 1, 0)

    # 可视化展示
    plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 2, 1)
    plt.title("1. ROI Check (Red Polygon)")
    plt.imshow(cv2.cvtColor(roi_check_img, cv2.COLOR_BGR2RGB))
    plt.axis('off')
    
    plt.subplot(2, 2, 2)
    plt.title("2. Dilated (Connect Dashed)")
    plt.imshow(dilated, cmap='gray')
    plt.axis('off')
    
    plt.subplot(2, 2, 3)
    plt.title("3. Clean Mask (Largest Contours)")
    plt.imshow(clean_mask, cmap='gray')
    plt.axis('off')
    
    plt.subplot(2, 2, 4)
    plt.title("4. Final Result")
    plt.imshow(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB))
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # 请确保路径正确
    image_path = 'C:\\Users\\28566\\Desktop\\code\\machinevision\\exp2\\photo.jpg' 
    process_image(image_path)
