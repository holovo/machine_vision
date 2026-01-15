import numpy as np
import matplotlib.pyplot as plt
import cv2
import os

def manual_rgb2gray(img):
    """
    手动把RGB转成灰度图，用的标准公式。
    Gray = 0.299*R + 0.587*G + 0.114*B
    """
    # cv2读进来是BGR格式，所以要注意顺序
    # 假设输入就是cv2.imread读出来的BGR
    B, G, R = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    gray = 0.299 * R + 0.587 * G + 0.114 * B
    return gray.astype(np.uint8)

def manual_convolve2d(image, kernel):
    """
    手动实现二维卷积，不直接调cv2.filter2D包。
    """
    h_k, w_k = kernel.shape
    h_i, w_i = image.shape
    
    # 填充边界 (Padding)
    pad_h = h_k // 2
    pad_w = w_k // 2
    
    padded_image = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='edge').astype(np.float32)
    output = np.zeros_like(image, dtype=np.float32)
    
    
    # 滑动窗口操作
    for i in range(h_i):
        for j in range(w_i):
            region = padded_image[i:i+h_k, j:j+w_k]
            output[i, j] = np.sum(region * kernel)
            
    return output

def normalize_to_uint8(img):
    """把浮点数图像归一化到0-255的uint8类型。"""
    img_min = img.min()
    img_max = img.max()
    if img_max - img_min == 0:
        return np.zeros_like(img, dtype=np.uint8)
    normalized = 255 * (img - img_min) / (img_max - img_min)
    return normalized.astype(np.uint8)

def sobel_filter_manual(gray_img):
    """
    手动实现Sobel算子。
    """
    # Sobel 卷积核
    Gx_kernel = np.array([[-1, 0, 1], 
                          [-2, 0, 2], 
                          [-1, 0, 1]], dtype=np.float32)
    
    Gy_kernel = np.array([[-1, -2, -1], 
                          [0, 0, 0], 
                          [1, 2, 1]], dtype=np.float32)
    
    gx = manual_convolve2d(gray_img, Gx_kernel)
    gy = manual_convolve2d(gray_img, Gy_kernel)
    
    magnitude = np.sqrt(gx**2 + gy**2)
    return normalize_to_uint8(magnitude)

def given_kernel_filter(gray_img):
    """
    应用题目里给的那个特定卷积核。
    Kernel:
    1  0 -1
    2  0 -2
    1  0 -1
    """
    kernel = np.array([[1, 0, -1], 
                       [2, 0, -2], 
                       [1, 0, -1]], dtype=np.float32)
    
    filtered = manual_convolve2d(gray_img, kernel)
    # 这里取绝对值来让边缘更明显
    return normalize_to_uint8(np.abs(filtered))

def manual_color_histogram(img):
    """
    手动计算颜色直方图。
    """
    # 初始化 B, G, R 的直方图数组
    hist_b = np.zeros(256, dtype=int)
    hist_g = np.zeros(256, dtype=int)
    hist_r = np.zeros(256, dtype=int)
    
    h, w, c = img.shape
    
    # 遍历所有像素
    
    flat_b = img[:, :, 0].flatten()
    flat_g = img[:, :, 1].flatten()
    flat_r = img[:, :, 2].flatten()
    
    for val in flat_b:
        hist_b[val] += 1
    for val in flat_g:
        hist_g[val] += 1
    for val in flat_r:
        hist_r[val] += 1
        
    return hist_b, hist_g, hist_r

def manual_glcm_features(gray_img):
    """
    手动提取GLCM纹理特征。
    特征包括：对比度 (Contrast), 同质性 (Homogeneity), 能量 (Energy), 相关性 (Correlation)。
    """
    # 1. 降低灰度级数（比如降到16级）
    levels = 16
    quantized = (gray_img / (256 / levels)).astype(np.int32)
    
    # 2. 初始化 GLCM 矩阵
    glcm = np.zeros((levels, levels), dtype=np.float32)
    h, w = quantized.shape
    
    # 3. 计算 GLCM (这里取距离=1, 角度=0度，也就是水平向右)
    # P(i, j) 统计的是数值 i 的右边是数值 j 的次数
    for i in range(h):
        for j in range(w - 1):
            row_val = quantized[i, j]
            col_val = quantized[i, j+1]
            glcm[row_val, col_val] += 1
            
    # 4. 归一化 GLCM (变成概率矩阵)
    glcm_sum = np.sum(glcm)
    if glcm_sum > 0:
        glcm /= glcm_sum
        
    # 5. 计算特征
    contrast = 0.0
    homogeneity = 0.0
    energy = 0.0
    correlation = 0.0
    
    # 预先计算均值和标准差，为了算相关性
    i_indices = np.arange(levels).reshape(-1, 1)
    j_indices = np.arange(levels).reshape(1, -1)
    
    mu_i = np.sum(i_indices * glcm)
    mu_j = np.sum(j_indices * glcm)
    sigma_i = np.sqrt(np.sum((i_indices - mu_i)**2 * glcm))
    sigma_j = np.sqrt(np.sum((j_indices - mu_j)**2 * glcm))
    
    for i in range(levels):
        for j in range(levels):
            val = glcm[i, j]
            if val > 0:
                contrast += ((i - j) ** 2) * val
                homogeneity += val / (1 + abs(i - j))
                energy += val ** 2
                if sigma_i * sigma_j != 0:
                    correlation += ((i - mu_i) * (j - mu_j) * val) / (sigma_i * sigma_j)
                    
    features = {
        "Contrast": contrast,
        "Homogeneity": homogeneity,
        "Energy": energy,
        "Correlation": correlation
    }
    return features

def main():
    # 1. 读取图像
    img_path = 'photo.png'
    if not os.path.exists(img_path):
        print(f"Error: {img_path} not found.")
        return

    img = cv2.imread(img_path) # 读进来是 BGR
    if img is None:
        print("Error: Failed to load image.")
        return
    
    print("Image loaded. Processing...")

    # 转成 RGB 方便后面显示和画直方图
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # 转成灰度图，做滤波和纹理提取用
    gray = manual_rgb2gray(img)
    
    # 2. Sobel 滤波
    print("Applying Sobel Filter...")
    sobel_out = sobel_filter_manual(gray)
    cv2.imwrite('output_sobel.png', sobel_out)
    
    # 3. 指定核滤波
    print("Applying Given Kernel Filter...")
    given_kernel_out = given_kernel_filter(gray)
    cv2.imwrite('output_given_kernel.png', given_kernel_out)
    
    # 4. 颜色直方图
    print("Computing Color Histogram...")
    hist_b, hist_g, hist_r = manual_color_histogram(img)
    
    # 画直方图
    plt.figure(figsize=(10, 5))
    plt.title("Color Histogram")
    plt.xlabel("Bins")
    plt.ylabel("Pixel Count")
    plt.plot(hist_r, color='red', label='Red')
    plt.plot(hist_g, color='green', label='Green')
    plt.plot(hist_b, color='blue', label='Blue')
    plt.legend()
    plt.savefig('output_histogram.png')
    plt.close()
    
    # 5. 纹理特征提取
    print("Extracting Texture Features...")
    features = manual_glcm_features(gray)
    print("Texture Features:", features)
    
    # 保存特征到 npy 文件
    np.save('output_texture_features.npy', features)
    
    print("All tasks completed successfully.")

if __name__ == "__main__":
    main()
