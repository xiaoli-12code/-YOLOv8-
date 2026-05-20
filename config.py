"""
教室场景目标检测系统 — 全局配置文件
所有可调参数集中管理，方便修改实验
"""

import os

# ========== 路径配置 ==========
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")                # 数据集根目录
IMAGE_DIR = os.path.join(DATA_DIR, "images")             # 图片目录
LABEL_DIR = os.path.join(DATA_DIR, "labels")             # YOLO标注目录
TRAIN_OUTPUT_DIR = os.path.join(BASE_DIR, "runs")        # 训练输出目录

# ========== 模型配置 ==========
MODEL_NAME = "yolov8n.pt"                                # 预训练模型（nano版，最小最快）
CONFIDENCE_THRESHOLD = 0.5                               # 默认置信度阈值
DEVICE = "cpu"                                           # 训练/推理设备：cpu / cuda:0

# ========== 训练超参数 ==========
EPOCHS = 15                                              # 训练轮数（演示用，正式训练建议50+）
BATCH_SIZE = 4                                           # 批量大小（CPU建议小一点）
IMG_SIZE = 640                                           # 输入图片尺寸
LEARNING_RATE = 0.001                                    # 初始学习率

# ========== 模拟数据配置 ==========
MOCK_IMAGE_COUNT = 60                                    # 生成模拟图片数量
MOCK_MIN_BOXES = 2                                       # 每张图最少标注框
MOCK_MAX_BOXES = 8                                       # 每张图最多标注框

# ========== Streamlit 界面配置 ==========
PAGE_TITLE = "教室场景目标检测系统"
PAGE_ICON = "🎓"
SIDEBAR_TITLE = "参数设置"
MAX_UPLOAD_SIZE_MB = 200                                 # 上传文件大小限制

# 确保必要目录存在
os.makedirs(IMAGE_DIR, exist_ok=True)
os.makedirs(LABEL_DIR, exist_ok=True)
os.makedirs(TRAIN_OUTPUT_DIR, exist_ok=True)
