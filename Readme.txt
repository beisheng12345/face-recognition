================================================================================
                        人脸识别小软件 — 代码说明
================================================================================

【项目概述】

本项目是一个基于深度学习的人脸识别桌面软件，使用 Python 实现，单文件架构。
核心功能：通过摄像头采集人脸图像，使用深度学习模型提取人脸特征，与已注册的人
脸进行相似度比对，实现实时人脸识别。

技术栈：
  - 编程语言：Python 3.12
  - 深度学习框架：PyTorch 2.6.0 (CPU)
  - 人脸检测：MTCNN（来自 facenet-pytorch 库）
  - 人脸特征提取：InceptionResnetV1（来自 facenet-pytorch 库）
  - 图像处理：OpenCV 4.11.0
  - GUI 界面：tkinter（Python 内置）
  - 数据存储：numpy .npy 文件


================================================================================
【整体架构】

整个应用分为两大模块，封装在一个文件 face_recognition_app.py 中：

  1. FaceEngine 类 —— 深度学习引擎（检测、提取、比较）
  2. FaceRecognitionApp 类 —— tkinter GUI 界面

识别流程为三步串联：

  摄像头画面 → 人脸检测（MTCNN）→ 特征提取（InceptionResnetV1）→ 相似度比较


================================================================================
【模块一：FaceEngine — 深度学习引擎】

位于 face_recognition_app.py 第 23-93 行，封装了所有人脸识别相关的逻辑。

【1.1 初始化】

    self.device = torch.device("cpu")
    self.detector = MTCNN(keep_all=False, device=self.device)
    self.model = self._load_model_with_retry()

- device：指定使用 CPU 进行计算（无需 GPU 即可运行）
- detector：MTCNN 人脸检测器，keep_all=False 表示只保留置信度最高的一张脸
- model：通过 _load_model_with_retry() 加载 InceptionResnetV1

初始化时还会调用 _load_registered_face()，从磁盘加载之前注册过的人脸数据。

【1.1.1 模型加载重试 — _load_model_with_retry()】

    def _load_model_with_retry(self, max_retries=3):
        for attempt in range(max_retries):
            try:
                return InceptionResnetV1(pretrained="vggface2").eval().to(self.device)
            except (RuntimeError, EOFError) as e:
                if attempt < max_retries - 1:
                    ckpt_dir = os.path.join(
                        os.path.expanduser("~"), ".cache", "torch", "checkpoints"
                    )
                    for f in os.listdir(ckpt_dir) if os.path.isdir(ckpt_dir) else []:
                        fp = os.path.join(ckpt_dir, f)
                        if "vggface2" in f or f.startswith("tmp"):
                            os.remove(fp)
                    print(f"权重文件损坏，正在重新下载（第 {attempt + 2} 次尝试）...")
                else:
                    raise RuntimeError(...)

功能：
  首次运行时会自动从网上下载预训练权重文件（约 107MB）。由于网络不稳定等原因，
  下载可能中途中断，导致权重文件不完整、torch.load() 解析时报错。

  此方法捕获 RuntimeError 和 EOFError（权重文件损坏的典型错误），自动执行以下
  恢复流程：
    1. 扫描 ~/.cache/torch/checkpoints/ 目录
    2. 删除文件名含 "vggface2" 或以 "tmp" 开头的文件（即损坏的权重文件）
    3. 重新触发 InceptionResnetV1 初始化，再次下载
    4. 最多重试 3 次，全部失败则抛出 RuntimeError 提示检查网络

【1.2 人脸检测 — detect_face()】

    def detect_face(self, image):
        face = self.detector(image)
        return face

输入：RGB 格式的图像（numpy 数组）
输出：裁剪并 resize 到 160x160 的人脸 tensor，形状为 (3, 160, 160)
      如果未检测到人脸，返回 None

MTCNN 原理：
  MTCNN 是一个三级级联卷积神经网络，逐级精炼检测结果：
    第一级 P-Net（Proposal Network）：快速扫描全图，粗略找出候选区域
    第二级 R-Net（Refine Network）：过滤误检，初步精炼框位置
    第三级 O-Net（Output Network）：最终输出精确的人脸框坐标和 5 个关键点

  最终将检测到的人脸区域裁剪并缩放到统一的 160x160 像素，供后续网络处理。

【1.3 特征提取 — get_embedding()】

    def get_embedding(self, face_tensor):
        with torch.no_grad():
            face_tensor = face_tensor.unsqueeze(0).to(self.device)
            embedding = self.model(face_tensor)
        return embedding.squeeze().cpu().numpy()

输入：160x160 的人脸 tensor
输出：512 维浮点向量（numpy 数组）

InceptionResnetV1 网络结构：
  输入 160x160x3
    → 卷积 Stem 层（初步特征提取 + 下采样）
    → 5 个 Inception-ResNet-A 模块
    → Reduction-A（空间降采样）
    → 10 个 Inception-ResNet-B 模块
    → Reduction-B（空间降采样）
    → 5 个 Inception-ResNet-C 模块
    → 全局平均池化 → Dropout → 全连接层
  输出 512 维向量

  其中 Inception 模块是 Google 提出的设计，核心思想是用 1x1、3x3、5x5 三条
  不同尺度的卷积路径并行处理，再拼接结果，让网络同时捕获局部和全局特征。
  ResNet 的残差连接则解决了深层网络训练时梯度消失的问题。

  残差连接的公式：output = F(x) + x
  即网络学习的是"残差" F(x)，而不是直接学习完整映射，降低了学习难度。

  VGGFace2 预训练：权重是在 VGGFace2 数据集上训练得到的，该数据集包含
  330 万人、9131 张图片，覆盖不同姿态、光照、年龄的人脸。因此这个网络
  学到的 512 维向量是专门用来区分不同人脸的特征表示。

  torch.no_grad() 关闭梯度计算，因为只做前向推理不做训练，节省内存和加速。
  unsqueeze(0) 增加 batch 维度，将 (3, 160, 160) 变为 (1, 3, 160, 160)，
  满足网络对 batch 输入的要求。

【1.4 相似度比较 — compare()】

    def compare(self, embedding):
        if self.registered_embedding is None:
            return False, 0.0
        cos_sim = np.dot(embedding, self.registered_embedding) / (
            np.linalg.norm(embedding) * np.linalg.norm(self.registered_embedding)
        )
        similarity = float(np.clip(cos_sim, 0, 1))
        return similarity >= SIMILARITY_THRESHOLD, similarity

输入：当前帧提取的 512 维 embedding
输出：(是否匹配, 相似度值)

余弦相似度原理：
  公式：similarity = (A · B) / (||A|| × ||B||)

  其中 A · B 是两个向量的点积，||A|| 和 ||B|| 是各自的 L2 范数（即向量长度）。
  余弦相似度衡量的是两个向量在方向上的相似程度，不考虑向量长度。

  结果范围 [-1, 1]，用 np.clip 截断到 [0, 1]：
    1.0 — 完全一致（同一个人，同一角度光照）
    0.65 — 阈值线，≥ 此值判定为匹配
    0.0 — 完全不相关（不同人）

  阈值 0.65 是经验值。过低会导致不同人被误判为同一人（假阳性），
  过高会导致同一人因角度变化被漏检（假阴性）。

【1.5 注册人脸 — register()】

    def register(self, name, photo_path):
        img = Image.open(photo_path).convert("RGB")
        img_np = np.array(img)
        face = self.detector(img_np)
        if face is None:
            return False, "照片中未识别到人脸，请重新上传"
        embedding = self.get_embedding(face)
        self.clear_data()
        os.makedirs(DATA_DIR, exist_ok=True)
        np.save(os.path.join(DATA_DIR, f"{name_safe}_embedding.npy"), embedding)
        bbox = self.detector.detect(img_np)[0]
        if bbox is not None:
            x1, y1, x2, y2 = [int(v) for v in bbox[0]]
            face_img = img_np[y1:y2, x1:x2]
            Image.fromarray(face_img).save(...)
        self.registered_name = name_safe
        self.registered_embedding = embedding
        return True, f"人脸注册成功: {name}"

输入参数：
  - name：用户姓名
  - photo_path：人脸照片的文件路径（支持 jpg/png/bmp 等格式）

返回值：
  - (True, "人脸注册成功: xxx") — 注册成功
  - (False, "照片中未识别到人脸，请重新上传") — 照片中没有检测到人脸

功能：
  1. 用 PIL 打开照片并转为 RGB 格式
  2. 调用 MTCNN 检测照片中是否有人脸
     - 若无人脸：返回失败，不保存任何数据，提示用户重新上传
     - 若有人脸：继续执行
  3. 调用 clear_data() 清除旧的注册数据（保证每次只注册一个人）
  4. 调用 get_embedding() 提取 512 维特征向量
  5. 用 np.save() 保存为 .npy 文件
  6. 裁剪人脸区域保存为 .jpg 截图（方便用户确认）
  7. 文件名中的 / 和 \ 自动替换为 _，防止路径问题
  8. 返回成功，更新内存中的 registered_name 和 registered_embedding

【1.6 清除数据 — clear_data()】

    def clear_data(self):
        self.registered_name = None
        self.registered_embedding = None
        if os.path.isdir(DATA_DIR):
            for f in os.listdir(DATA_DIR):
                os.remove(os.path.join(DATA_DIR, f))
            os.rmdir(DATA_DIR)

功能：清除内存中的注册数据，并删除 face_data/ 目录下的所有文件。

【1.7 加载已注册数据 — _load_registered_face()】

启动时自动调用，扫描 face_data/ 目录，找到第一个以 _embedding.npy 结尾的
文件并加载。由于只需要保存一个人的面部信息，找到一个就立即 return。


================================================================================
【模块二：FaceRecognitionApp — GUI 界面】

位于 face_recognition_app.py 第 95-243 行，基于 tkinter 构建。

【2.1 界面布局】

┌──────────────────────────────────────┐
│        [ 摄像头实时画面 640x480 ]       │
├──────────────────────────────────────┤
│  姓名: [___________] [上传照片注册]    │
├──────────────────────────────────────┤
│  状态: 已注册用户 [张三]                │
│  识别: 匹配 [张三] (相似度: 87.3%)      │
├──────────────────────────────────────┤
│         [ 清除数据 ]                   │
└──────────────────────────────────────┘

组件说明：
  - video_label：tkinter Label，用于显示摄像头画面
  - name_entry：tkinter Entry，输入要注册的姓名
  - register_btn：tkinter Button，点击后弹出文件选择对话框上传照片
  - status_label：tkinter Label，显示当前状态（已注册/等待注册）
  - result_label：tkinter Label，显示实时识别结果
  - clear_btn：tkinter Button，触发数据清除操作

【2.2 实时视频流 — update_frame()】

    def update_frame(self):
        ret, frame = self.cap.read()
        ...
        self.root.after(30, self.update_frame)

这是整个 GUI 的核心循环。tkinter 是单线程事件驱动框架，这里使用
root.after(30, callback) 技巧实现"实时视频流"：

  第 1 步：cap.read() 从摄像头读取一帧（BGR 格式）
  第 2 步：cvtColor 转换为 RGB（MTCNN 需要 RGB 输入）
  第 3 步：调用 detect_face() 检测人脸
  第 4 步：如果检测到人脸，再次调用 detect() 获取边界框坐标
  第 5 步：调用 get_embedding() 提取特征向量
  第 6 步：调用 compare() 计算相似度
  第 7 步：根据匹配结果选择颜色（绿=匹配，红=不匹配），在画面上画矩形框
  第 8 步：更新 result_label 的文字和颜色
  第 9 步：将 numpy 数组转为 PIL Image，再转为 ImageTk.PhotoImage 显示
  第 10 步：root.after(30, update_frame) 告诉 tkinter "30 毫秒后再执行一次"

  帧间隔 30ms 对应约 33 FPS，实际帧率受模型推理速度影响（CPU 上通常 5-10 FPS）。

  人脸框颜色含义：
    绿色框 — 检测到人脸，余弦相似度 ≥ 0.65，判定为匹配
    红色框 — 检测到人脸，余弦相似度 < 0.65，判定为不匹配
    无框   — 画面中未检测到人脸

【2.3 注册操作 — _register_face()】

    def _register_face(self):
        name = self.name_entry.get().strip()
        if not name:
            messagebox.showwarning("提示", "请输入姓名")
            return
        if self.engine.registered_name:
            if not messagebox.askyesno("确认更换", ...):
                return
        photo_path = filedialog.askopenfilename(
            title="选择人脸照片",
            filetypes=[("图片文件", "*.jpg *.jpeg *.png *.bmp *.gif"), ...]
        )
        if not photo_path:
            return
        success, msg = self.engine.register(name, photo_path)
        if success:
            ...
            messagebox.showinfo("成功", msg)
        else:
            messagebox.showwarning("注册失败", msg + "\n请选择包含清晰人脸的照片")

执行流程：
  1. 检查姓名输入是否为空
  2. 检查是否已有注册数据：
     - 若有：弹出确认框 "当前已注册用户 [xxx]，重新注册将覆盖原有数据，是否继续？"
     - 用户取消则终止操作
  3. 弹出文件选择对话框，让用户选择人脸照片
     - 支持的格式：jpg、jpeg、png、bmp、gif
     - 用户取消选择则终止操作
  4. 调用 FaceEngine.register(name, photo_path) 进行注册
  5. 注册成功：更新状态标签，弹出成功提示框
  6. 注册失败（照片无人脸）：弹出警告框，提示重新上传

【2.4 清除数据 — _clear_data()】

弹出确认对话框，用户确认后调用 FaceEngine.clear_data()，重置所有状态标签。

【2.5 窗口关闭 — _on_close()】

    def _on_close(self):
        self.cap.release()
        self.root.destroy()

释放摄像头资源，销毁窗口。绑定了窗口关闭按钮和 ESC 键。


================================================================================
【数据存储】

运行时会在当前目录下创建 face_data/ 文件夹，存放以下文件：

  <姓名>_embedding.npy — 512 维人脸特征向量（numpy 二进制格式）
  <姓名>_image.jpg    — 注册时裁剪的人脸区域截图

启动时自动从 face_data/ 加载已有数据，无需重复注册。

● 权重文件保存在：

  C:\Users\20688\.cache\torch\checkpoints\

  文件名是 20180402-114759-vggface2.pt（约 107MB）。

  从源码可以看到下载逻辑（facenet_pytorch/models/inception_resnet_v1.py 的 load_weights 函数）：

  model_dir = os.path.join(get_torch_home(), 'checkpoints')
  cached_file = os.path.join(model_dir, '20180402-114759-vggface2.pt')
  download_url_to_file(path, cached_file)

  其中 get_torch_home() 返回 ~/.cache/torch（Windows 上是 C:\Users\20688\.cache\torch）。这个路径是 PyTorch
  的默认缓存目录，可以被环境变量 TORCH_HOME 覆盖。


================================================================================
【依赖说明】

所有依赖：
  - torch / torchvision — PyTorch 深度学习框架（已预装）
  - opencv-python — 图像处理和摄像头读取（已预装）
  - facenet-pytorch — 提供 MTCNN 和 InceptionResnetV1 模型（需额外安装）
  - numpy — 数值计算（随 PyTorch 自动安装）
  - Pillow — 图像格式转换，用于 tkinter 显示（随 facenet-pytorch 自动安装）
  - tkinter — GUI 框架（Python 内置）

安装命令（使用清华大学镜像）：
  pip install facenet-pytorch -i https://pypi.tuna.tsinghua.edu.cn/simple


================================================================================
【运行方式】

  python face_recognition_app.py

首次运行时会自动从网上下载预训练权重文件（约 107MB），后续运行直接使用缓存。
若下载过程中因网络不稳定导致文件损坏，程序会自动删除损坏文件并重新下载，
最多重试 3 次。建议首次运行时保持网络稳定。

使用步骤：
  1. 启动程序，摄像头画面自动显示
  2. 在姓名输入框中输入你的名字
  3. 点击"上传照片注册"按钮，选择一张包含清晰人脸的照片
     - 若照片中未识别到人脸，会提示"照片中未识别到人脸，请重新上传"
  4. 注册成功后，程序自动进入实时识别模式，绿色框表示识别成功
  5. 如需更换注册用户，直接重新点击"上传照片注册"，系统会提示覆盖确认

按 ESC 键或点击窗口关闭按钮退出程序。

================================================================================
