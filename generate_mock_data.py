"""
模拟数据集生成脚本
====================
功能：在没有真实标注数据的情况下，自动生成模拟的"教室/校园场景"图片和YOLO格式标注。
生成的图片是彩色背景上的随机矩形块（模拟人物），用于演示完整的训练流程。

YOLO标注格式说明：
  每行一个目标：class_id cx cy w h
  - class_id: 类别编号（0=person）
  - cx, cy: 目标中心点坐标（归一化到0~1）
  - w, h: 目标宽高（归一化到0~1）

使用方法：
  python generate_mock_data.py

如果想用真实数据：
  1. 收集50-100张教室/校园场景图片，放入 data/images/
  2. 用LabelImg标注（选择YOLO格式），标注文件会保存到 data/labels/
  3. 运行 train.py 开始训练
"""

import os
import cv2
import numpy as np
from config import IMAGE_DIR, LABEL_DIR, MOCK_IMAGE_COUNT, MOCK_MIN_BOXES, MOCK_MAX_BOXES


def create_dataset_yaml():
    """生成YOLO训练所需的数据集配置文件"""
    yaml_content = f"""
# 教室场景人员检测数据集
path: {os.path.dirname(IMAGE_DIR)}  # 数据集根目录
train: images  # 训练图片相对路径
val: images    # 验证图片（简化：共用同一批）

# 类别名称（0-based索引）
names:
  0: person
nc: 1  # 类别数量
"""
    yaml_path = os.path.join(os.path.dirname(IMAGE_DIR), "dataset.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)
    print(f"[✓] 数据集配置文件已生成: {yaml_path}")


def draw_person_shape(img, x, y, w, h, color):
    """
    在图片上绘制一个"模拟人物"形状。
    用一个椭圆（身体）+ 一个小圆（头部）近似人物轮廓。
    """
    # 身体：椭圆
    body_center = (x + w // 2, y + h // 2 + h // 6)
    body_axes = (w // 2, h // 3)
    cv2.ellipse(img, body_center, body_axes, 0, 0, 360, color, -1)

    # 头部：圆形
    head_center = (x + w // 2, y + h // 5)
    head_radius = min(w, h) // 4
    cv2.circle(img, head_center, head_radius, color, -1)

    return img


def generate_images():
    """
    生成模拟图片和对应的YOLO标注文件。
    每张图片有随机的背景色和若干个随机位置/大小的"人物"。
    """
    print(f"开始生成 {MOCK_IMAGE_COUNT} 张模拟图片...")

    # 预定义几种背景颜色，模拟教室/走廊场景
    bg_colors = [
        (200, 210, 200),  # 浅灰绿（墙壁）
        (220, 210, 190),  # 米黄（教室墙壁）
        (190, 200, 210),  # 浅蓝灰（走廊）
        (210, 200, 180),  # 浅棕
        (200, 220, 220),  # 浅青
    ]

    # 人物颜色（模拟不同衣物）
    person_colors = [
        (50, 50, 150),     # 深蓝
        (50, 100, 50),     # 深绿
        (150, 50, 50),     # 深红
        (80, 80, 80),      # 深灰
        (50, 50, 50),      # 黑色
        (100, 80, 120),    # 紫色
    ]

    for i in range(MOCK_IMAGE_COUNT):
        # 随机选择背景色
        bg_color = bg_colors[np.random.randint(0, len(bg_colors))]
        img = np.full((640, 640, 3), bg_color, dtype=np.uint8)

        # 添加一些随机纹理（模拟地面/桌面/窗户等）
        noise = np.random.randint(-15, 15, (640, 640, 3), dtype=np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # 画一条水平线模拟地面/地板分界
        floor_y = np.random.randint(350, 500)
        cv2.line(img, (0, floor_y), (640, floor_y),
                 (bg_color[0] - 20, bg_color[1] - 20, bg_color[2] - 20), 2)

        # 随机决定这张图里有几个人
        num_boxes = np.random.randint(MOCK_MIN_BOXES, MOCK_MAX_BOXES + 1)
        labels = []  # 存储本张图的YOLO标注

        for _ in range(num_boxes):
            # 随机生成人物框的宽高（模拟不同大小的人物：远小近大）
            pw = np.random.randint(40, 160)   # 宽度
            ph = np.random.randint(60, 220)   # 高度

            # 随机位置（确保不超出边界）
            px = np.random.randint(5, 640 - pw - 5)
            py = np.random.randint(floor_y - ph, floor_y)  # 人物站在地板上
            py = max(5, min(635 - ph, py))    # 防止越界

            # 选择颜色并绘制
            color = person_colors[np.random.randint(0, len(person_colors))]
            draw_person_shape(img, px, py, pw, ph, color)

            # 转YOLO格式：归一化坐标
            cx = (px + pw / 2) / 640.0   # 中心x（归一化）
            cy = (py + ph / 2) / 640.0   # 中心y（归一化）
            w_norm = pw / 640.0           # 宽（归一化）
            h_norm = ph / 640.0           # 高（归一化）

            # YOLO格式：class_id cx cy w h
            labels.append(f"0 {cx:.6f} {cy:.6f} {w_norm:.6f} {h_norm:.6f}")

        # 保存图片（命名规则：用序号，方便对应）
        img_name = f"mock_{i:04d}.jpg"
        img_path = os.path.join(IMAGE_DIR, img_name)
        cv2.imwrite(img_path, img)

        # 保存对应的标注文件
        label_name = f"mock_{i:04d}.txt"
        label_path = os.path.join(LABEL_DIR, label_name)
        with open(label_path, "w", encoding="utf-8") as f:
            f.write("\n".join(labels))

        if (i + 1) % 20 == 0:
            print(f"  已生成 {i + 1}/{MOCK_IMAGE_COUNT} 张图片...")

    print(f"[✓] 模拟数据生成完毕！共 {MOCK_IMAGE_COUNT} 张图片 + {MOCK_IMAGE_COUNT} 个标注文件")
    print(f"    图片目录: {IMAGE_DIR}")
    print(f"    标注目录: {LABEL_DIR}")


if __name__ == "__main__":
    generate_images()
    create_dataset_yaml()
    print("\n[提示] 如果你有真实图片，请用 LabelImg 标注后替换 data/ 目录下的文件。")
    print("[提示] LabelImg 使用教程: https://github.com/HumanSignal/labelImg")
