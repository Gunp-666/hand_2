import cv2
import mediapipe as mp
import numpy as np
import subprocess
import threading
import time
import math
from random_forest import RandomForest, DecisionTree, DecisionTreeNode


# MediaPipe 初始化
mpHands = mp.solutions.hands
hands = mpHands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)
mpDraw = mp.solutions.drawing_utils

# 全局变量
current_image = None
image_ready = False
running = True
model = None

# 手势类别映射
GESTURE_NAMES = {
    0: "0:Five fingers open",
    1: "1:One", 
    2: "2:Two",
    3: "3:OK",
    4: "4:Five fingers clenched"
}

# 特征归一化的参考范围
FEATURE_RANGES = {
    'angles': {'min': 0, 'max': 180},
    'distances': {'min': 0, 'max': 0.3},
    'palm_base': {'min': 0, 'max': 0.2}
}

def capture_thread():
    """摄像头捕获线程"""
    global current_image, image_ready, running
    
    # 创建管道进程
    pipe = subprocess.Popen([
        'rpicam-vid',
        '--width', '640',
        '--height', '480',
        '--framerate', '15',
        '--timeout', '0',
        '--vflip',
        '--hflip',
        '--codec', 'yuv420',
        '--output', '-'
    ], stdout=subprocess.PIPE)
    
    # 读取视频流
    frame_size = 640 * 480 * 3 // 2  # YUV420格式
    
    try:
        while running:
            # 读取一帧的原始数据
            raw_frame = pipe.stdout.read(frame_size)
            if not raw_frame:
                continue
            
            # 转换图像格式
            yuv = np.frombuffer(raw_frame, dtype=np.uint8).reshape((480 * 3 // 2, 640))
            bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
            
            current_image = bgr.copy()
            image_ready = True
    except Exception as e:
        print(f"捕获线程错误: {e}")
    finally:
        pipe.terminate()

def calculate_angle(p1, p2, p3):
    """计算三个点形成的角度"""
    v1 = np.array([p1.x - p2.x, p1.y - p2.y])
    v2 = np.array([p3.x - p2.x, p3.y - p2.y])
    
    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    angle = np.arccos(cos_angle)
    return math.degrees(angle)

def calculate_distance(p1, p2):
    """计算两点之间的欧几里得距离"""
    return math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)

def normalize_feature(value, feature_type):
    """将特征值归一化到0-100范围"""
    if feature_type == 'angle':
        min_val = FEATURE_RANGES['angles']['min']
        max_val = FEATURE_RANGES['angles']['max']
    elif feature_type == 'distance':
        min_val = FEATURE_RANGES['distances']['min']
        max_val = FEATURE_RANGES['distances']['max']
    elif feature_type == 'palm_base':
        min_val = FEATURE_RANGES['palm_base']['min']
        max_val = FEATURE_RANGES['palm_base']['max']
    
    normalized = ((value - min_val) / (max_val - min_val)) * 100
    normalized = max(0, min(100, normalized))
    return int(round(normalized))

def extract_hand_features(landmarks):
    """提取16个手势特征并归一化"""
    features = []
    
    # 第一组：手指弯曲角度 (10个特征)
    # 拇指 (特征1-2)
    angle1 = calculate_angle(landmarks.landmark[1], landmarks.landmark[2], landmarks.landmark[3])
    angle2 = calculate_angle(landmarks.landmark[2], landmarks.landmark[3], landmarks.landmark[4])
    features.extend([normalize_feature(angle1, 'angle'), normalize_feature(angle2, 'angle')])
    
    # 食指 (特征3-4)
    angle3 = calculate_angle(landmarks.landmark[5], landmarks.landmark[6], landmarks.landmark[7])
    angle4 = calculate_angle(landmarks.landmark[6], landmarks.landmark[7], landmarks.landmark[8])
    features.extend([normalize_feature(angle3, 'angle'), normalize_feature(angle4, 'angle')])
    
    # 中指 (特征5-6)
    angle5 = calculate_angle(landmarks.landmark[9], landmarks.landmark[10], landmarks.landmark[11])
    angle6 = calculate_angle(landmarks.landmark[10], landmarks.landmark[11], landmarks.landmark[12])
    features.extend([normalize_feature(angle5, 'angle'), normalize_feature(angle6, 'angle')])
    
    # 无名指 (特征7-8)
    angle7 = calculate_angle(landmarks.landmark[13], landmarks.landmark[14], landmarks.landmark[15])
    angle8 = calculate_angle(landmarks.landmark[14], landmarks.landmark[15], landmarks.landmark[16])
    features.extend([normalize_feature(angle7, 'angle'), normalize_feature(angle8, 'angle')])
    
    # 小指 (特征9-10)
    angle9 = calculate_angle(landmarks.landmark[17], landmarks.landmark[18], landmarks.landmark[19])
    angle10 = calculate_angle(landmarks.landmark[18], landmarks.landmark[19], landmarks.landmark[20])
    features.extend([normalize_feature(angle9, 'angle'), normalize_feature(angle10, 'angle')])
    
    # 第二组：指尖相对距离 (5个特征)
    dist1 = calculate_distance(landmarks.landmark[4], landmarks.landmark[8])   # 拇指-食指
    dist2 = calculate_distance(landmarks.landmark[8], landmarks.landmark[12])  # 食指-中指
    dist3 = calculate_distance(landmarks.landmark[12], landmarks.landmark[16]) # 中指-无名指
    dist4 = calculate_distance(landmarks.landmark[16], landmarks.landmark[20]) # 无名指-小指
    dist5 = calculate_distance(landmarks.landmark[4], landmarks.landmark[20])  # 拇指-小指
    
    features.extend([
        normalize_feature(dist1, 'distance'),
        normalize_feature(dist2, 'distance'),
        normalize_feature(dist3, 'distance'),
        normalize_feature(dist4, 'distance'),
        normalize_feature(dist5, 'distance')
    ])
    
    # 第三组：手掌基准 (1个特征)
    palm_dist = calculate_distance(landmarks.landmark[0], landmarks.landmark[9])
    features.append(normalize_feature(palm_dist, 'palm_base'))
    
    return features

def load_trained_model():
    """加载训练好的模型"""
    global model
    try:
        model = RandomForest()
        model.load_model('hand_gesture_model.pkl')
        print("模型加载成功!")
        return True
    except Exception as e:
        print(f"模型加载失败: {e}")
        return False

def main():
    """主程序"""
    global current_image, image_ready, running
    
    print("正在启动手势识别系统...")
    
    # 加载训练好的模型
    if not load_trained_model():
        print("请先运行 random_forest.py 训练模型!")
        return
    
    # 启动摄像头捕获线程
    capture_thread_obj = threading.Thread(target=capture_thread)
    capture_thread_obj.daemon = True
    capture_thread_obj.start()
    
    print("系统启动完成!")
    print("按 'q' 键退出")
    
    # 用于平滑预测结果
    prediction_history = []
    history_size = 5
    
    try:
        while True:
            if image_ready:
                # 复制图像以避免线程冲突
                frame = current_image.copy()
                image_ready = False
                
                # 手势识别处理
                imgRGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = hands.process(imgRGB)
                
                # 显示状态信息
                cv2.putText(frame, "Hand Gesture Recognition", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                if result.multi_hand_landmarks:
                    for handLms in result.multi_hand_landmarks:
                        # 绘制手部关键点
                        mpDraw.draw_landmarks(frame, handLms, mpHands.HAND_CONNECTIONS)
                        
                        # 提取特征
                        features = extract_hand_features(handLms)
                        
                        # 预测手势
                        try:
                            prediction = model.predict_single(features)
                            
                            # 添加到历史记录用于平滑
                            prediction_history.append(prediction)
                            if len(prediction_history) > history_size:
                                prediction_history.pop(0)
                            
                            # 使用最频繁的预测作为最终结果
                            from collections import Counter
                            final_prediction = Counter(prediction_history).most_common(1)[0][0]
                            
                            # 显示预测结果
                            gesture_name = GESTURE_NAMES.get(final_prediction, f"未知手势{final_prediction}")
                            cv2.putText(frame, f"Gesture: {gesture_name}", (10, 70), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                            
                            # 显示置信度信息
                            confidence = prediction_history.count(final_prediction) / len(prediction_history)
                            cv2.putText(frame, f"Confidence: {confidence:.2f}", (10, 110), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                            
                            # 显示特征值（调试用）
                            cv2.putText(frame, f"Features: {features[:5]}...", (10, 150), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 128, 128), 1)
                            
                        except Exception as e:
                            cv2.putText(frame, f"Prediction Error: {str(e)}", (10, 70), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                else:
                    cv2.putText(frame, "No hand detected", (10, 70), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                    prediction_history.clear()  # 清空历史记录
                
                # 显示结果
                cv2.imshow("Hand Gesture Recognition", frame)
            
            # 按 'q' 退出
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except KeyboardInterrupt:
        print("程序被用户中断")
    finally:
        # 停止捕获线程
        running = False
        capture_thread_obj.join(timeout=1.0)
        
        # 释放资源
        cv2.destroyAllWindows()
        print("程序已关闭")

if __name__ == "__main__":
    main()