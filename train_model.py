#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from random_forest import train_and_save_model
import sys

def main():
    """训练模型的主函数"""
    print("=" * 50)
    print("手势识别随机森林模型训练")
    print("=" * 50)
    
    try:
        # 训练并保存模型
        model = train_and_save_model()
        
        print("\n" + "=" * 50)
        print("模型训练完成!")
        print("模型已保存为: hand_gesture_model.pkl")
        print("现在可以运行 gesture_recognition.py 进行实时识别")
        print("=" * 50)
        
    except FileNotFoundError:
        print("错误: 找不到 hand.txt 数据文件!")
        print("请确保 hand.txt 文件在当前目录中")
        sys.exit(1)
    except Exception as e:
        print(f"训练过程中出现错误: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()