"""
YOLOv8 推理脚本
===============
功能：使用训练好的模型对图片/视频进行人员检测，支持三种模式：
  1. 单张图片检测 — python predict.py --source image.jpg
  2. 视频文件检测 — python predict.py --source video.mp4
  3. 摄像头实时检测 — python predict.py --source 0 （即摄像头编号）

输出：
  - 检测结果图片/视频（带检测框和人数统计）
  - 控制台输出每张/每帧的检测到的人数

使用方法：
  python predict.py                          # 默认：对data/images的图片做测试
  python predict.py --source test.jpg        # 单张图片
  python predict.py --source video.mp4       # 视频文件
  python predict.py --source 0               # 摄像头（编号0通常是自带摄像头）
  python predict.py --source 0 --conf 0.3    # 指定置信度阈值
"""

import os
import sys
import argparse

os.environ["ULTRALYTICS_QUIET"] = "1"

try:
    import cv2
    from ultralytics import YOLO
except ImportError as e:
    print(f"[错误] 缺少依赖库: {e}")
    print("请运行: pip install ultralytics opencv-python")
    sys.exit(1)

from config import CONFIDENCE_THRESHOLD, IMAGE_DIR


def get_model_path():
    """自动查找训练好的模型权重文件"""
    # 优先级：runs下的best.pt > 当前目录best.pt > yolov8n.pt
    candidates = [
        os.path.join("runs", "detect", "train", "weights", "best.pt"),
        "best.pt",
        "yolov8n.pt",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return "yolov8n.pt"  # 回退到自动下载的预训练模型


def draw_boxes(image, results, conf_threshold):
    """
    在图片上绘制检测框和人数统计。

    参数:
        image: OpenCV BGR图片（numpy数组）
        results: ultralytics推理结果
        conf_threshold: 置信度阈值

    返回:
        image: 绘制后的图片
        person_count: 检测到的人数
    """
    person_count = 0
    # 获取检测结果：boxes.xyxy是边界框坐标 [x1,y1,x2,y2]
    # boxes.cls是类别，boxes.conf是置信度
    if results[0].boxes is not None:
        boxes = results[0].boxes
        for box in boxes:
            class_id = int(box.cls[0])
            conf = float(box.conf[0])

            # 只处理person类（class_id=0）且置信度足够的框
            if class_id == 0 and conf >= conf_threshold:
                person_count += 1
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                # 绘制绿色检测框
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # 绘制置信度标签
                label = f"person {conf:.2f}"
                # 标签背景
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(image, (x1, y1 - th - 4), (x1 + tw, y1), (0, 255, 0), -1)
                # 标签文字
                cv2.putText(image, label, (x1, y1 - 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    # 在图片左上角绘制人数统计
    count_text = f"Person Count: {person_count}"
    cv2.putText(image, count_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    return image, person_count


def predict_image(model, source, conf_threshold, save_dir="predictions"):
    """对单张图片进行检测并保存结果"""
    os.makedirs(save_dir, exist_ok=True)

    image = cv2.imread(source)
    if image is None:
        print(f"[错误] 无法读取图片: {source}")
        return

    results = model(source, conf=conf_threshold, device=model.device)
    image, count = draw_boxes(image, results, conf_threshold)

    # 保存结果
    filename = os.path.basename(source)
    save_path = os.path.join(save_dir, f"pred_{filename}")
    # 处理中文路径：用imencode + 文件写入
    _, buf = cv2.imencode(os.path.splitext(save_path)[1], image)
    with open(save_path, "wb") as f:
        f.write(buf.tobytes())

    print(f"[✓] 检测到 {count} 个人 | 结果保存至: {save_path}")
    return image, count


def predict_video(model, source, conf_threshold):
    """对视频文件进行逐帧检测并实时显示"""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[错误] 无法打开视频: {source}")
        return

    print("[信息] 按 'q' 键退出视频预览")

    # 获取视频属性用于写入
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # 创建视频写入器
    save_path = os.path.join("predictions", "pred_video.mp4")
    os.makedirs("predictions", exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(save_path, fourcc, fps, (width, height))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 推理当前帧
        results = model(frame, conf=conf_threshold, device=model.device, verbose=False)
        frame, count = draw_boxes(frame, results, conf_threshold)

        # 显示和写入
        cv2.imshow("Detection Preview (press 'q' to quit)", frame)
        writer.write(frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"[✓] 视频处理完毕，结果保存至: {save_path}")


def predict_webcam(model, conf_threshold):
    """使用摄像头实时检测"""
    cap = cv2.VideoCapture(0)  # 0=默认摄像头
    if not cap.isOpened():
        print("[错误] 无法打开摄像头（编号0）")
        return

    print("[信息] 摄像头已打开，按 'q' 键退出")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 推理（低分辨率加速）
        results = model(frame, conf=conf_threshold, device=model.device, verbose=False)
        frame, count = draw_boxes(frame, results, conf_threshold)

        cv2.imshow("Real-time Detection (press 'q' to quit)", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"[信息] 摄像头检测已停止")


def main():
    parser = argparse.ArgumentParser(description="教室场景人员检测 — 推理脚本")
    parser.add_argument("--source", "-s", type=str, default=None,
                        help="检测源：图片路径 / 视频路径 / 摄像头编号(0,1,2...)")
    parser.add_argument("--model", "-m", type=str, default=None,
                        help="模型权重路径（默认自动查找 best.pt）")
    parser.add_argument("--conf", "-c", type=float, default=CONFIDENCE_THRESHOLD,
                        help=f"置信度阈值（默认{CONFIDENCE_THRESHOLD}）")
    parser.add_argument("--save_dir", type=str, default="predictions",
                        help="结果保存目录（默认predictions/）")
    args = parser.parse_args()

    print("=" * 50)
    print("教室场景人员检测 — 推理模式")
    print("=" * 50)

    # 加载模型
    model_path = args.model or get_model_path()
    print(f"[信息] 加载模型: {model_path}")
    model = YOLO(model_path)

    # 确定检测源
    source = args.source
    if source is None:
        # 默认：对 data/images 目录下第一张图片做测试
        images_dir = IMAGE_DIR
        images = [f for f in os.listdir(images_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
        if images:
            source = os.path.join(images_dir, images[0])
            print(f"[信息] 未指定检测源，使用默认测试图片: {source}")
        else:
            print("[错误] 没有找到图片，请指定 --source 参数")
            sys.exit(1)

    # 判断检测模式
    if source.isdigit():
        # 摄像头模式
        predict_webcam(model, args.conf)
    elif source.endswith((".jpg", ".png", ".jpeg", ".bmp")):
        # 图片模式
        predict_image(model, source, args.conf, args.save_dir)
    elif source.endswith((".mp4", ".avi", ".mov", ".mkv")):
        # 视频模式
        predict_video(model, source, args.conf)
    else:
        # 尝试当作图片处理
        if os.path.isfile(source):
            predict_image(model, source, args.conf, args.save_dir)
        else:
            print(f"[错误] 无效的检测源: {source}")
            print("[提示] 使用示例: python predict.py --source test.jpg")


if __name__ == "__main__":
    main()
