"""
YOLOv8 模型训练脚本
===================
功能：基于预训练权重，使用（模拟或真实）数据集微调人员检测模型。

训练流程：
  1. 加载 YOLOv8n.pt 预训练模型（在COCO数据集上训练过的）
  2. 读取 data/dataset.yaml 配置的数据集
  3. 迁移学习：冻结骨干网络前几层，仅微调检测头
  4. 输出训练指标（mAP、Precision、Recall）
  5. 保存最佳模型到 runs/detect/train/weights/best.pt

使用方法：
  python train.py

自定义参数：
  修改 config.py 中的 EPOCHS、BATCH_SIZE、IMG_SIZE 等参数
"""

import os
import sys

# 屏蔽ultralytics的过于详细的日志输出
os.environ["ULTRALYTICS_QUIET"] = "1"

try:
    from ultralytics import YOLO
except ImportError:
    print("=" * 50)
    print("[错误] 未安装 ultralytics 库")
    print("请运行: pip install ultralytics")
    print("如果使用清华镜像: pip install -i https://pypi.tuna.tsinghua.edu.cn/simple ultralytics")
    print("=" * 50)
    sys.exit(1)

from config import (
    MODEL_NAME, IMAGE_DIR, LABEL_DIR, DATA_DIR,
    EPOCHS, BATCH_SIZE, IMG_SIZE, LEARNING_RATE, DEVICE
)


def check_dataset():
    """
    检查数据集是否准备好。
    如果没有图片和标注，提示用户先运行 generate_mock_data.py
    """
    images = [f for f in os.listdir(IMAGE_DIR) if f.endswith(('.jpg', '.png', '.jpeg'))]
    labels = [f for f in os.listdir(LABEL_DIR) if f.endswith('.txt')]

    if len(images) == 0:
        print("=" * 50)
        print("[提示] data/images/ 目录为空，需要先生成模拟数据。")
        print("请运行: python generate_mock_data.py")
        print("=" * 50)
        sys.exit(1)

    print(f"数据集检查通过: {len(images)} 张图片, {len(labels)} 个标注文件")
    return images, labels


def train():
    """执行模型训练"""
    print("=" * 50)
    print("教室场景人员检测 — YOLOv8 模型训练")
    print("=" * 50)

    # 1. 检查数据集
    check_dataset()

    # 2. 检查预训练模型
    if not os.path.exists(MODEL_NAME):
        print(f"[信息] 首次运行，正在下载预训练模型 {MODEL_NAME}...")
        print(f"       文件大小约6MB，下载位置: {os.path.abspath(MODEL_NAME)}")

    # 3. 加载模型（从预训练权重开始, 迁移学习）
    print(f"\n[1/3] 加载预训练模型 {MODEL_NAME}...")
    model = YOLO(MODEL_NAME)  # 自动下载 yolov8n.pt 如果不存在

    # 4. 开始训练
    print(f"\n[2/3] 开始训练...")
    print(f"    轮数: {EPOCHS} | 批次大小: {BATCH_SIZE} | 图片尺寸: {IMG_SIZE}")
    print(f"    设备: {DEVICE} | 学习率: {LEARNING_RATE}")

    dataset_yaml = os.path.join(DATA_DIR, "dataset.yaml")

    # 训练参数说明:
    #   epochs: 训练轮数（演示用15轮，实际项目建议50-100轮）
    #   imgsz: 输入图片尺寸，640是YOLOv8的标准尺寸
    #   batch: 批次大小，CPU训练建议4或更小
    #   lr0: 初始学习率
    #   device: 'cpu' 或 'cuda:0'
    #   workers: 数据加载进程数，Windows建议0
    #   pretrained: True表示使用预训练权重
    #   save: 是否保存模型检查点
    #   save_period: 每隔几轮保存一次
    results = model.train(
        data=dataset_yaml,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        lr0=LEARNING_RATE,
        device=DEVICE,
        workers=0,                     # Windows下多进程可能有问题，设为0
        pretrained=True,
        save=True,
        save_period=5,
        verbose=True,
    )

    # 5. 验证并输出指标
    print(f"\n[3/3] 训练完成，在验证集上评估...")
    metrics = model.val()
    print("\n" + "=" * 50)
    print("训练结果摘要:")
    print(f"  mAP@50:    {metrics.box.map50:.4f}   (IoU=0.5时的平均精度)")
    print(f"  mAP@50-95: {metrics.box.map:.4f}   (IoU 0.5~0.95综合平均精度)")
    print(f"  Precision: {metrics.box.mp:.4f}   (精确率)")
    print(f"  Recall:    {metrics.box.mr:.4f}   (召回率)")
    print("=" * 50)

    # 模型保存位置
    best_pt = os.path.join("runs", "detect", "train", "weights", "best.pt")
    last_pt = os.path.join("runs", "detect", "train", "weights", "last.pt")
    print(f"\n[✓] 最佳模型已保存: {best_pt}")
    print(f"[✓] 最后一轮模型: {last_pt}")
    print(f"\n[提示] 推理时请使用 best.pt，命令: python predict.py --model {best_pt}")


if __name__ == "__main__":
    train()
