"""
教室场景目标检测系统 — Streamlit Web 界面
===========================================
功能：
  1. 上传图片检测 — 展示检测框和人数统计
  2. 上传视频检测 — 处理并下载结果视频
  3. 摄像头实时检测（需浏览器授权）
  4. 置信度阈值调节
  5. 检测结果下载

启动方式：
  streamlit run app.py
"""

import os
import sys
import tempfile
import time
from pathlib import Path

# 设置环境（必须在streamlit导入前）
os.environ["ULTRALYTICS_QUIET"] = "1"

import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

from config import CONFIDENCE_THRESHOLD, PAGE_TITLE, PAGE_ICON, SIDEBAR_TITLE, IMAGE_DIR

# ========== 页面配置 ==========
st.set_page_config(
    page_title=PAGE_TITLE,
    page_icon=PAGE_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ========== 自定义CSS样式 ==========
st.markdown("""
<style>
    /* 主标题样式 */
    .main-title {
        text-align: center;
        font-size: 2.2rem;
        font-weight: bold;
        color: #1f77b4;
        padding: 1rem 0;
    }
    /* 人数统计卡片 */
    .count-card {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        font-size: 1.5rem;
        font-weight: bold;
        margin: 1rem 0;
    }
    .count-number {
        font-size: 3.5rem;
        display: block;
    }
    /* 信息提示框 */
    .info-box {
        background-color: #e8f4f8;
        border-left: 4px solid #2196F3;
        padding: 1rem;
        border-radius: 4px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


# ========== 模型加载（缓存，只加载一次）==========
@st.cache_resource
def load_model(model_path=None):
    """
    加载YOLO模型（使用Streamlit缓存，避免每次刷新都重新加载）。

    自动查找顺序：用户指定 > 训练输出的 best.pt > 预训练 yolov8n.pt
    """
    if model_path and os.path.exists(model_path):
        path = model_path
    else:
        candidates = [
            os.path.join("runs", "detect", "train", "weights", "best.pt"),
            "best.pt",
            "yolov8n.pt",
        ]
        path = next((p for p in candidates if os.path.exists(p)), "yolov8n.pt")

    model = YOLO(path)
    st.sidebar.success(f"模型已加载: {os.path.basename(path)}")
    return model


def run_detection(model, image_np, conf_threshold):
    """
    对一张图片执行检测。

    返回:
        result_img: 绘制了检测框的图片（BGR）
        person_count: 检测到的人数
        boxes_info: 每个检测框的详细信息 [{"confidence": 0.85, "bbox": [x1,y1,x2,y2]}, ...]
    """
    # YOLO推理
    results = model(image_np, conf=conf_threshold, device=model.device, verbose=False)

    person_count = 0
    boxes_info = []

    if results[0].boxes is not None:
        boxes = results[0].boxes
        for box in boxes:
            class_id = int(box.cls[0])
            conf = float(box.conf[0])

            # 只处理 person 类（class_id=0）
            if class_id == 0:
                person_count += 1
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                # 绘制检测框
                cv2.rectangle(image_np, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # 绘制标签
                label = f"person {conf:.2f}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(image_np, (x1, y1 - th - 4), (x1 + tw, y1), (0, 255, 0), -1)
                cv2.putText(image_np, label, (x1, y1 - 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

                boxes_info.append({
                    "confidence": conf,
                    "bbox": [x1, y1, x2, y2],
                    "width": x2 - x1,
                    "height": y2 - y1,
                })

    # 在左上角绘制人数统计
    cv2.putText(image_np, f"Count: {person_count}", (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

    return image_np, person_count, boxes_info


def process_video(model, video_file, conf_threshold, progress_bar):
    """
    处理上传的视频文件：逐帧检测并合成结果视频。

    返回: 结果视频文件的路径
    """
    # 保存上传视频到临时文件
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(video_file.read())
        tmp_path = tmp.name

    cap = cv2.VideoCapture(tmp_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # 输出视频路径
    output_path = os.path.join(tempfile.gettempdir(), "detected_video.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detected_frame, _, _ = run_detection(model, frame, conf_threshold)
        writer.write(detected_frame)

        frame_idx += 1
        progress_bar.progress(frame_idx / total_frames)

    cap.release()
    writer.release()
    os.unlink(tmp_path)  # 清理临时文件

    return output_path


def main():
    """Streamlit 主界面"""
    # ===== 侧边栏 =====
    with st.sidebar:
        st.title(SIDEBAR_TITLE)
        st.markdown("---")

        # 检测模式选择
        detect_mode = st.radio(
            "检测模式",
            ["📷 上传图片", "🎬 上传视频", "📸 使用示例图片"],
            help="选择要检测的内容来源"
        )

        st.markdown("---")

        # 置信度阈值调节
        conf_threshold = st.slider(
            "置信度阈值",
            min_value=0.1,
            max_value=0.9,
            value=CONFIDENCE_THRESHOLD,
            step=0.05,
            help="只有置信度高于此值的检测结果才会显示。调高减少误检，调低减少漏检。"
        )

        st.markdown("---")

        # 模型选择
        st.subheader("模型设置")
        model_option = st.selectbox(
            "选择模型",
            options=["自动检测", "预训练 yolov8n", "自定义路径"],
            help="'自动检测'会优先使用训练好的best.pt"
        )

        if model_option == "自定义路径":
            custom_model = st.text_input("模型路径", placeholder="runs/detect/train/weights/best.pt")
        else:
            custom_model = None

        st.markdown("---")

        # 项目信息
        st.markdown("### 📋 项目信息")
        st.markdown("- **任务**: 教室场景人员检测")
        st.markdown("- **模型**: YOLOv8n (轻量级)")
        st.markdown("- **类别**: person (人)")
        st.markdown("- **框架**: Ultralytics + Streamlit")

    # ===== 主内容区 =====
    st.markdown('<div class="main-title">🎓 教室场景目标检测系统</div>', unsafe_allow_html=True)
    st.markdown("上传教室/校园场景的图片或视频，自动检测并统计人员数量。")

    # 加载模型
    model_path = None if model_option == "自动检测" else (
        "yolov8n.pt" if model_option == "预训练 yolov8n" else custom_model
    )
    with st.spinner("正在加载模型..."):
        model = load_model(model_path)

    # ===== 图片检测模式 =====
    if detect_mode == "📷 上传图片":
        uploaded_file = st.file_uploader(
            "选择图片文件",
            type=["jpg", "jpeg", "png", "bmp"],
            help="支持 JPG/PNG/BMP 格式"
        )

        if uploaded_file is not None:
            # 显示原图和处理后的图
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("原始图片")
                image = Image.open(uploaded_file)
                st.image(image, use_container_width=True)

            with col2:
                st.subheader("检测结果")
                with st.spinner("检测中..."):
                    # 转为OpenCV格式处理
                    image_np = np.array(image.convert("RGB"))
                    image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

                    start_time = time.time()
                    result_img, person_count, boxes_info = run_detection(
                        model, image_np, conf_threshold
                    )
                    elapsed = time.time() - start_time

                    # 转回RGB显示
                    result_rgb = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)
                    st.image(result_rgb, use_container_width=True)

            # 结果显示
            st.markdown(f"""
            <div class="count-card">
                检测到 <span class="count-number">{person_count}</span> 个人
            </div>
            """, unsafe_allow_html=True)

            st.caption(f"推理耗时: {elapsed:.2f} 秒 | 置信度阈值: {conf_threshold}")

            # 检测详情表格
            if boxes_info:
                with st.expander(f"查看检测详情 ({len(boxes_info)} 个检测框)"):
                    for i, info in enumerate(boxes_info, 1):
                        st.write(f"**#{i}** 置信度: {info['confidence']:.3f} | "
                                 f"位置: {info['bbox']} | "
                                 f"尺寸: {info['width']}×{info['height']}px")

            # 下载按钮
            result_bgr = cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR)
            _, buf = cv2.imencode(".jpg", result_bgr)
            st.download_button(
                label="📥 下载检测结果图片",
                data=buf.tobytes(),
                file_name="detected_result.jpg",
                mime="image/jpeg",
            )

    # ===== 视频检测模式 =====
    elif detect_mode == "🎬 上传视频":
        uploaded_video = st.file_uploader(
            "选择视频文件",
            type=["mp4", "avi", "mov", "mkv"],
            help="支持 MP4/AVI/MOV/MKV 格式"
        )

        if uploaded_video is not None:
            st.video(uploaded_video)

            if st.button("🔍 开始检测", type="primary"):
                progress_bar = st.progress(0)
                status_text = st.empty()

                status_text.text("正在逐帧检测...")
                output_path = process_video(model, uploaded_video, conf_threshold, progress_bar)

                status_text.text("检测完成！")
                progress_bar.progress(1.0)

                # 提供下载
                with open(output_path, "rb") as f:
                    video_bytes = f.read()
                st.download_button(
                    label="📥 下载检测结果视频",
                    data=video_bytes,
                    file_name="detected_video.mp4",
                    mime="video/mp4",
                )
                st.success("视频处理完成，点击上方按钮下载结果。")

    # ===== 示例图片模式 =====
    elif detect_mode == "📸 使用示例图片":
        # 查找 data/images 下的模拟图片
        if os.path.exists(IMAGE_DIR):
            sample_images = [f for f in os.listdir(IMAGE_DIR) if f.endswith(('.jpg', '.png', '.jpeg'))]
        else:
            sample_images = []

        if sample_images:
            selected_sample = st.selectbox("选择示例图片", sample_images)
            sample_path = os.path.join(IMAGE_DIR, selected_sample)

            # 加载并检测
            image_np = cv2.imread(sample_path)
            if image_np is not None:
                col1, col2 = st.columns(2)

                with col1:
                    st.subheader("原始图片")
                    st.image(cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB), use_container_width=True)

                with col2:
                    st.subheader("检测结果")
                    result_img, person_count, boxes_info = run_detection(
                        model, image_np.copy(), conf_threshold
                    )
                    st.image(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB), use_container_width=True)

                st.markdown(f"""
                <div class="count-card">
                    检测到 <span class="count-number">{person_count}</span> 个人
                </div>
                """, unsafe_allow_html=True)
            else:
                st.error(f"无法读取图片: {sample_path}")
        else:
            st.markdown("""
            <div class="info-box">
                <b>没有找到示例图片。</b><br>
                请先运行 <code>python generate_mock_data.py</code> 生成模拟数据，<br>
                或切换到"上传图片"模式使用自己的图片。
            </div>
            """, unsafe_allow_html=True)

    # ===== 底部使用提示 =====
    st.markdown("---")
    st.markdown("""
    ### 💡 使用提示

    | 模式 | 说明 |
    |------|------|
    | **上传图片** | 支持 JPG/PNG/BMP，单张检测并下载结果 |
    | **上传视频** | 支持 MP4/AVI/MOV，逐帧检测并合成结果视频 |
    | **示例图片** | 使用 `generate_mock_data.py` 生成的模拟数据 |
    | **置信度阈值** | 0.3=宽松（多检测），0.7=严格（少误检） |
    """)


if __name__ == "__main__":
    main()
