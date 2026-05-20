# 教室场景目标检测系统

基于 YOLOv8 的教室/校园场景人员检测系统，支持图片、视频、摄像头实时检测，统计人数并可视化检测结果。

## 功能

- 使用 YOLOv8n 预训练模型微调（迁移学习）
- 自动生成模拟标注数据（演示用）
- 支持单张图片、视频文件、摄像头实时检测
- Streamlit Web 界面，调节置信度阈值，下载检测结果
- 训练输出 mAP、Precision、Recall 等评估指标

## 技术栈

- Python 3.9+
- Ultralytics YOLOv8
- Streamlit（Web界面）
- OpenCV（图像处理）

## 项目结构

```
classroom_detection/
├── app.py                 # Streamlit Web界面
├── train.py               # 训练脚本
├── predict.py             # 推理脚本（命令行）
├── generate_mock_data.py  # 模拟数据生成
├── config.py              # 全局配置文件
├── requirements.txt       # Python依赖
├── README.md              # 本文档
├── data/
│   ├── images/            # 图片目录
│   ├── labels/            # YOLO标注目录
│   └── dataset.yaml       # 数据集配置
└── runs/                  # 训练输出（自动生成）
    └── detect/train/weights/best.pt
```

## 安装

```bash
# 1. 进入项目目录
cd classroom_detection

# 2. 安装依赖（清华镜像）
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## 使用

### 第一步：生成模拟数据（或准备真实数据）

```bash
# 自动生成60张模拟教室图片 + YOLO标注
python generate_mock_data.py
```

**如果要使用真实数据：**
1. 收集50-100张教室/校园场景图片，放入 `data/images/`
2. 使用 [LabelImg](https://github.com/HumanSignal/labelImg) 标注（选YOLO格式）
3. 标注文件会自动保存到 `data/labels/`
4. 跳过 generate_mock_data.py，直接训练

LabelImg 安装：`pip install labelImg`，然后命令行运行 `labelImg`

### 第二步：训练模型

```bash
# 使用默认配置训练（15轮演示，CPU约10分钟）
python train.py
```

训练参数可在 `config.py` 中修改：
- `EPOCHS`: 训练轮数（演示15轮，正式建议50+）
- `BATCH_SIZE`: 批次大小（CPU建议4）
- `LEARNING_RATE`: 学习率（默认0.001）
- `DEVICE`: 训练设备（cpu / cuda:0）

训练输出保存在 `runs/detect/train/`，包含：
- `weights/best.pt` — 最佳模型
- `weights/last.pt` — 最后一轮模型
- `results.png` — 训练曲线图
- `confusion_matrix.png` — 混淆矩阵

### 第三步：推理测试

```bash
# 单张图片检测
python predict.py --source test.jpg

# 视频文件检测
python predict.py --source video.mp4

# 摄像头实时检测
python predict.py --source 0

# 指定置信度阈值
python predict.py --source test.jpg --conf 0.3
```

### 第四步：启动Web界面

```bash
streamlit run app.py
```

浏览器打开 http://localhost:8501，可以：
- 上传图片/视频进行检测
- 调节置信度阈值
- 查看检测详情和人数统计
- 下载检测结果

## YOLO标注格式说明

每张图片对应一个同名 `.txt` 文件，每行一个目标：

```
class_id cx cy w h
```

- `class_id`: 0 = person（人）
- `cx, cy`: 目标中心点坐标（归一化到0~1）
- `w, h`: 目标宽高（归一化到0~1）

示例（一张图有2个人）：
```
0 0.453125 0.521875 0.156250 0.312500
0 0.703125 0.618750 0.125000 0.287500
```

## 常见问题

**Q: 训练时报 "CUDA out of memory"？**
A: 在 `config.py` 中将 `DEVICE = "cpu"`，或减小 `BATCH_SIZE`。

**Q: 模拟数据训练的模型在真实图片上效果不好？**
A: 模拟数据仅用于演示流程。真实场景请使用标注工具标注至少50张真实图片。

**Q: 检测不到人怎么办？**
A: 降低置信度阈值（`--conf 0.2`），或使用更多真实数据重新训练。

## 简历描述参考

见项目根目录的 `RESUME_ULTRALYTICS.md`。
