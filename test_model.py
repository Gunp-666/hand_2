#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
from random_forest import RandomForest, load_hand_data

def test_model():
    """测试训练好的模型"""
    print("测试手势识别模型...")
    
    try:
        # 加载模型
        model = RandomForest()
        model.load_model('hand_gesture_model.pkl')
        
        # 加载测试数据
        X, y = load_hand_data('hand.txt')
        
        # 随机选择一些样本进行测试
        n_test = min(20, len(X))
        test_indices = np.random.choice(len(X), n_test, replace=False)
        
        print(f"\n随机测试 {n_test} 个样本:")
        print("-" * 60)
        
        correct = 0
        for i, idx in enumerate(test_indices):
            features = X[idx]
            true_label = y[idx]
            predicted_label = model.predict_single(features)
            
            is_correct = predicted_label == true_label
            if is_correct:
                correct += 1
            
            print(f"样本 {i+1:2d}: 真实={true_label}, 预测={predicted_label}, "
                  f"{'✓' if is_correct else '✗'}")
        
        accuracy = correct / n_test
        print("-" * 60)
        print(f"测试准确率: {accuracy:.2%} ({correct}/{n_test})")
        
        # 测试单个特征向量
        print(f"\n测试单个特征向量:")
        test_features = X[0]  # 使用第一个样本
        prediction = model.predict_single(test_features)
        print(f"特征向量: {test_features}")
        print(f"预测结果: {prediction}")
        
    except FileNotFoundError as e:
        print(f"文件未找到: {e}")
        print("请先运行 train_model.py 训练模型")
    except Exception as e:
        print(f"测试过程中出现错误: {e}")

if __name__ == "__main__":
    test_model()