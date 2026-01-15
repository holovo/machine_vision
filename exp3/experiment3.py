import cv2
import numpy as np
import tensorflow as tf
# 使用 tf.keras 访问层和模型
layers = tf.keras.layers
models = tf.keras.models
import matplotlib.pyplot as plt
import os

# 设置随机种子以确保结果可复现
tf.random.set_seed(42)
np.random.seed(42)

def create_model():
    """
    构建用于MNIST数字识别的简单CNN模型。
    """
    model = models.Sequential([
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(10, activation='softmax')
    ])
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def train_model():
    """
    在MNIST数据集上训练模型。
    """
    print("正在加载MNIST数据集...")
    
    # 尝试先从本地文件加载
    local_mnist_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mnist.npz')
    
    try:
        if os.path.exists(local_mnist_path):
            print(f"在 {local_mnist_path} 发现本地数据集")
            with np.load(local_mnist_path, allow_pickle=True) as f:
                train_images, train_labels = f['x_train'], f['y_train']
                test_images, test_labels = f['x_test'], f['y_test']
        else:
            # 尝试自动下载
            (train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.mnist.load_data()
            
    except Exception as e:
        print(f"加载MNIST数据出错: {e}")
        print("\n" + "="*50)
        print("严重错误：无法下载MNIST数据集。")
        print("解决方法：")
        print("1. 手动下载 'mnist.npz'，下载地址：https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz")
        print(f"2. 将文件放入此文件夹：{os.path.dirname(os.path.abspath(__file__))}")
        print("="*50 + "\n")
        print("使用未训练的模型进行演示（结果将不正确）。")
        
        model = create_model()
        # 模型保存将在 main() 函数中处理
        return model

    train_images = train_images.reshape((60000, 28, 28, 1)).astype('float32') / 255
    test_images = test_images.reshape((10000, 28, 28, 1)).astype('float32') / 255

    model = create_model()
    print("正在训练模型...")
    
    # 添加数据增强以提高泛化能力
    datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rotation_range=10,
        zoom_range=0.1,
        width_shift_range=0.1,
        height_shift_range=0.1
    )
    datagen.fit(train_images)
    
    # 增加训练轮次至15轮以提高准确率
    history = model.fit(datagen.flow(train_images, train_labels, batch_size=64),
                        epochs=15, 
                        validation_data=(test_images, test_labels))
    
    test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=2)
    print(f'\n测试准确率: {test_acc}')
    
    # 模型保存将在 main() 函数中处理
    return model

def preprocess_digit(img_roi):
    """
    预处理单个数字ROI以匹配MNIST格式。
    MNIST格式：28x28像素，居中，黑底白字，灰度图。
    """
    # 1. 保持长宽比进行缩放
    h, w = img_roi.shape
    if h > w:
        factor = 20.0 / h
        h_new = 20
        w_new = int(w * factor)
    else:
        factor = 20.0 / w
        w_new = 20
        h_new = int(h * factor)
        
    if w_new <= 0: w_new = 1
    if h_new <= 0: h_new = 1
        
    img_resized = cv2.resize(img_roi, (w_new, h_new), interpolation=cv2.INTER_AREA)
    
    # 2. 填充至 28x28
    padded = np.zeros((28, 28), dtype=np.uint8)
    
    # 图像居中
    x_offset = (28 - w_new) // 2
    y_offset = (28 - h_new) // 2
    
    padded[y_offset:y_offset+h_new, x_offset:x_offset+w_new] = img_resized
    
    # 3. 归一化
    padded = padded.astype('float32') / 255.0
    padded = padded.reshape(1, 28, 28, 1)
    return padded

def process_image(image_path, model):
    """
    加载图像，分割数字并进行预测。
    """
    if not os.path.exists(image_path):
        print(f"错误：未找到 {image_path}。")
        return

    # 1. 读取图像
    img = cv2.imread(image_path)
    if img is None:
        print("错误：读取图像失败。")
        return
    
    # 2. 预处理
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 高斯模糊去噪
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # 自适应阈值处理（更适合光照不均的情况）
    # 反转颜色，因为我们需要黑底白字来查找轮廓
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY_INV, 11, 2)
    
    # 形态学操作闭合断裂处
    kernel = np.ones((3,3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    
    # 3. 查找轮廓
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    digit_rects = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        
        # 根据大小过滤噪声
        # 根据图像分辨率调整这些阈值
        if h > 15 and w > 5 and h < img.shape[0]*0.8: 
            digit_rects.append((x, y, w, h))
            
    # 从左到右对轮廓进行排序
    digit_rects.sort(key=lambda x: x[0])
    
    # 4. 提取并预测
    predicted_digits = []
    output_img = img.copy()
    
    print(f"发现 {len(digit_rects)} 个潜在数字。")
    
    for (x, y, w, h) in digit_rects:
        # 提取感兴趣区域 (ROI)
        roi = thresh[y:y+h, x:x+w]
        
        # 模型预处理
        processed_roi = preprocess_digit(roi)
        
        # 预测
        prediction = model.predict(processed_roi, verbose=0)
        digit = np.argmax(prediction)
        predicted_digits.append(str(digit))
        
        # 绘制矩形和标签
        cv2.rectangle(output_img, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(output_img, str(digit), (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
    result_string = "".join(predicted_digits)
    print(f"识别出的学号: {result_string}")
    
    # 保存结果
    output_path = os.path.join(os.path.dirname(image_path), 'result_prediction.png')
    cv2.imwrite(output_path, output_img)
    print(f"结果图像已保存至 '{output_path}'")
    
    return result_string

def main():
    # 获取脚本所在的目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # 使用新的模型文件名以强制使用更多轮次重新训练
    model_path = os.path.join(script_dir, 'mnist_cnn_model_v2.h5')
    image_path = os.path.join(script_dir, 'photo.jpg')

    # 检查模型是否存在，否则进行训练
    if os.path.exists(model_path):
        print(f"正在从 {model_path} 加载现有模型...")
        model = models.load_model(model_path)
    else:
        print("未找到模型（或需要更新版本）。正在训练新模型...")
        model = train_model()
        if model:
            model.save(model_path)
            print(f"模型已保存至 {model_path}")
        
    if model is None:
        print("初始化模型失败。")
        return

    # 处理学号照片
    process_image(image_path, model)

if __name__ == "__main__":
    main()
