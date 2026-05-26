"""
人脸识别小软件 — 深度学习驱动，单人注册模式
使用 MTCNN 检测人脸 + InceptionResnetV1 提取特征 + 余弦相似度匹配
"""

import os
import tkinter as tk
from tkinter import messagebox, filedialog
import cv2
import numpy as np
import torch
from PIL import Image, ImageTk
from facenet_pytorch import MTCNN, InceptionResnetV1

# ── 常量 ──────────────────────────────────────────────
SIMILARITY_THRESHOLD = 0.65
DATA_DIR = "face_data"
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480


class FaceEngine:
    """封装人脸检测 + 特征提取 + 相似度比较"""

    def __init__(self):
        self.device = torch.device("cpu")
        self.detector = MTCNN(keep_all=False, device=self.device)
        self.model = self._load_model_with_retry()
        self.registered_name = None
        self.registered_embedding = None
        self._load_registered_face()

    def _load_model_with_retry(self, max_retries=3):
        """加载模型，若权重文件损坏则删除重试"""
        for attempt in range(max_retries):
            try:
                return InceptionResnetV1(pretrained="vggface2").eval().to(self.device)
            except (RuntimeError, EOFError) as e:
                if attempt < max_retries - 1:
                    # 找到并删除损坏的权重文件
                    ckpt_dir = os.path.join(
                        os.path.expanduser("~"), ".cache", "torch", "checkpoints"
                    )
                    for f in os.listdir(ckpt_dir) if os.path.isdir(ckpt_dir) else []:
                        fp = os.path.join(ckpt_dir, f)
                        if "vggface2" in f or f.startswith("tmp"):
                            os.remove(fp)
                    print(f"权重文件损坏，正在重新下载（第 {attempt + 2} 次尝试）...")
                else:
                    raise RuntimeError(
                        f"模型加载失败（已重试 {max_retries} 次）。"
                        f"请检查网络连接后重试。"
                    ) from e

    def _load_registered_face(self):
        """从磁盘加载已注册的人脸数据"""
        if not os.path.isdir(DATA_DIR):
            return
        for f in os.listdir(DATA_DIR):
            if f.endswith("_embedding.npy"):
                self.registered_name = f.replace("_embedding.npy", "")
                self.registered_embedding = np.load(
                    os.path.join(DATA_DIR, f)
                )
                return

    def detect_face(self, image):
        """检测图像中的人脸，返回裁剪后的人脸 tensor (3, 160, 160)"""
        face = self.detector(image)
        return face  # None 表示未检测到

    def get_embedding(self, face_tensor):
        """将人脸 tensor 转为 512 维 embedding 向量"""
        with torch.no_grad():
            face_tensor = face_tensor.unsqueeze(0).to(self.device)
            embedding = self.model(face_tensor)
        return embedding.squeeze().cpu().numpy()

    def compare(self, embedding):
        """计算与已注册人脸的余弦相似度，返回 (matched, similarity)"""
        if self.registered_embedding is None:
            return False, 0.0
        cos_sim = np.dot(embedding, self.registered_embedding) / (
            np.linalg.norm(embedding) * np.linalg.norm(self.registered_embedding)
        )
        similarity = float(np.clip(cos_sim, 0, 1))
        return similarity >= SIMILARITY_THRESHOLD, similarity

    def register(self, name, photo_path):
        """从照片注册人脸：检测人脸 → 提取特征 → 保存
        返回 (success, message) 元组
        """
        # 读取图片
        img = Image.open(photo_path).convert("RGB")
        img_np = np.array(img)

        # 检测人脸
        face = self.detector(img_np)
        if face is None:
            return False, "照片中未识别到人脸，请重新上传"

        # 提取 embedding
        embedding = self.get_embedding(face)

        # 清除旧数据，保存新数据
        self.clear_data()
        os.makedirs(DATA_DIR, exist_ok=True)
        name_safe = name.replace("/", "_").replace("\\", "_")
        np.save(os.path.join(DATA_DIR, f"{name_safe}_embedding.npy"), embedding)

        # 保存裁剪的人脸截图
        bbox = self.detector.detect(img_np)[0]
        if bbox is not None:
            x1, y1, x2, y2 = [int(v) for v in bbox[0]]
            face_img = img_np[y1:y2, x1:x2]
            Image.fromarray(face_img).save(
                os.path.join(DATA_DIR, f"{name_safe}_image.jpg")
            )

        self.registered_name = name_safe
        self.registered_embedding = embedding
        return True, f"人脸注册成功: {name}"

    def clear_data(self):
        """清除所有已注册数据"""
        self.registered_name = None
        self.registered_embedding = None
        if os.path.isdir(DATA_DIR):
            for f in os.listdir(DATA_DIR):
                os.remove(os.path.join(DATA_DIR, f))
            os.rmdir(DATA_DIR)


class FaceRecognitionApp:
    """tkinter GUI 应用"""

    def __init__(self):
        self.engine = FaceEngine()
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

        if not self.cap.isOpened():
            messagebox.showerror("错误", "无法打开摄像头")
            return

        self._setup_ui()
        self.current_face_tensor = None
        self.update_frame()

    def _setup_ui(self):
        self.root = tk.Tk()
        self.root.title("人脸识别")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.bind("<Escape>", lambda e: self._on_close())

        # 摄像头画面
        self.video_label = tk.Label(self.root)
        self.video_label.pack(pady=5)

        # 注册区域
        reg_frame = tk.Frame(self.root)
        reg_frame.pack(pady=5)
        tk.Label(reg_frame, text="姓名:").pack(side=tk.LEFT, padx=5)
        self.name_entry = tk.Entry(reg_frame, width=20)
        self.name_entry.pack(side=tk.LEFT, padx=5)
        self.register_btn = tk.Button(
            reg_frame, text="上传照片注册", command=self._register_face
        )
        self.register_btn.pack(side=tk.LEFT, padx=5)

        # 状态 & 识别结果
        self.status_label = tk.Label(
            self.root, text="状态: 加载模型中...", fg="blue"
        )
        self.status_label.pack(pady=2)
        self.result_label = tk.Label(
            self.root, text="识别: 等待注册...", fg="gray"
        )
        self.result_label.pack(pady=2)

        # 清除数据按钮
        self.clear_btn = tk.Button(
            self.root, text="清除数据", fg="red", command=self._clear_data
        )
        self.clear_btn.pack(pady=10)

        # 更新状态
        if self.engine.registered_name:
            self.status_label.config(
                text=f"状态: 已注册用户 [{self.engine.registered_name}]",
                fg="green",
            )
        else:
            self.status_label.config(text="状态: 等待注册...", fg="blue")

    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self.current_face_tensor = self.engine.detect_face(frame_rgb)

            # 在画面上标注人脸框
            display = frame_rgb.copy()
            if self.current_face_tensor is not None:
                bbox = self.engine.detector.detect(frame_rgb)[0]
                if bbox is not None:
                    x1, y1, x2, y2 = [int(v) for v in bbox[0]]
                    # 执行识别
                    embedding = self.engine.get_embedding(self.current_face_tensor)
                    matched, sim = self.engine.compare(embedding)
                    if matched:
                        color = (0, 200, 0)  # 绿框 = 匹配
                        self.result_label.config(
                            text=f"识别: 匹配 [{self.engine.registered_name}] (相似度: {sim:.1%})",
                            fg="green",
                        )
                    else:
                        color = (200, 0, 0)  # 红框 = 不匹配
                        if self.engine.registered_name:
                            self.result_label.config(
                                text=f"识别: 未匹配 (相似度: {sim:.1%})",
                                fg="red",
                            )
                        else:
                            self.result_label.config(
                                text="识别: 检测到人脸，等待注册", fg="blue"
                            )
                    cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
            else:
                if self.engine.registered_name:
                    self.result_label.config(
                        text="识别: 未检测到人脸", fg="gray"
                    )

            img = Image.fromarray(display)
            img = img.resize((FRAME_WIDTH, FRAME_HEIGHT))
            imgtk = ImageTk.PhotoImage(image=img)
            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk)

        self.root.after(30, self.update_frame)

    def _register_face(self):
        name = self.name_entry.get().strip()
        if not name:
            messagebox.showwarning("提示", "请输入姓名")
            return

        # 检查是否已注册，提醒更换
        if self.engine.registered_name:
            if not messagebox.askyesno(
                "确认更换",
                f"当前已注册用户 [{self.engine.registered_name}]，\n"
                f"重新注册将覆盖原有数据，是否继续？"
            ):
                return

        # 弹出文件选择对话框
        photo_path = filedialog.askopenfilename(
            title="选择人脸照片",
            filetypes=[
                ("图片文件", "*.jpg *.jpeg *.png *.bmp *.gif"),
                ("所有文件", "*.*"),
            ]
        )
        if not photo_path:
            return

        # 注册人脸
        success, msg = self.engine.register(name, photo_path)
        if success:
            self.status_label.config(
                text=f"状态: 已注册用户 [{self.engine.registered_name}]",
                fg="green",
            )
            self.result_label.config(text="识别: 匹配中...", fg="green")
            messagebox.showinfo("成功", msg)
        else:
            messagebox.showwarning("注册失败", msg + "\n请选择包含清晰人脸的照片")

    def _clear_data(self):
        if messagebox.askyesno("确认", "确定要清除所有已注册的人脸数据吗？"):
            self.engine.clear_data()
            self.status_label.config(text="状态: 等待注册...", fg="blue")
            self.result_label.config(text="识别: 等待注册...", fg="gray")
            self.name_entry.delete(0, tk.END)
            messagebox.showinfo("完成", "数据已清除")

    def _on_close(self):
        self.cap.release()
        self.root.destroy()

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    app = FaceRecognitionApp()
    app.run()
