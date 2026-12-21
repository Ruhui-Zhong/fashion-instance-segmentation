"""时尚智能 V2.2：现代化本地服装检测与实例分割 GUI。

启动：.venv\\Scripts\\python.exe gui_app.py
自检：.venv\\Scripts\\python.exe gui_app.py --self-test --input <图片> --output <结果.png>
"""
from __future__ import annotations

import argparse
import json
import queue
import threading
import time
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import customtkinter as ctk
import torch
from PIL import Image, ImageOps, ImageTk
from torchvision.transforms import functional as F

from fashion_v2.model import load_checkpoint
from fashion_v2.visualize import render_instances
from train import resolve_device

ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINTS = (
    ROOT / "weights" / "v21_best.pt",
    ROOT / "runs" / "v21_augmented" / "best.pt",
)
IMAGE_TYPES = [("图片文件", "*.jpg *.jpeg *.png *.bmp *.webp"), ("所有文件", "*.*")]
CATEGORY_ZH = {
    "bag": "包袋", "belt": "腰带", "boots": "靴子", "footwear": "鞋履",
    "outer": "外衣", "dress": "连衣裙", "sunglasses": "太阳镜",
    "pants": "长裤", "top": "上衣", "shorts": "短裤", "skirt": "半身裙",
    "headwear": "头饰", "scarf/tie": "围巾/领带", "background": "背景",
}

COLORS = {
    "window": "#F3F6FB", "card": "#FFFFFF", "sidebar": "#111827",
    "sidebar_card": "#1D2737", "sidebar_hover": "#2A3648", "text": "#172033",
    "muted": "#667085", "line": "#E4EAF2", "accent": "#6C5CE7",
    "accent_hover": "#5848C7", "teal": "#12B8A6", "green": "#12A879",
    "canvas": "#F8FAFD", "warning": "#D99116",
}
FONT = "Microsoft YaHei UI"


@dataclass
class InferenceResult:
    image: Image.Image
    output: dict[str, torch.Tensor]
    category_names: dict[int, str]
    checkpoint: Path
    checkpoint_epoch: int | None
    device: str
    inference_seconds: float


class FashionPredictor:
    """模型仅加载一次，真实推理放在后台线程中执行。"""

    def __init__(self, checkpoint: Path, device_name: str = "auto"):
        self.checkpoint = Path(checkpoint)
        self.device = resolve_device(device_name)
        self.model = None
        self.checkpoint_payload = None
        self.category_names: dict[int, str] = {}

    def load(self) -> None:
        if self.model is not None:
            return
        if not self.checkpoint.is_file():
            raise FileNotFoundError(
                "未找到模型权重。请将上交包中的 weights/v21_best.pt 放入 weights 目录，"
                "或点击左侧“更换”选择权重。"
            )
        self.model, self.checkpoint_payload = load_checkpoint(str(self.checkpoint), self.device)
        self.model.eval()
        categories = self.checkpoint_payload.get("categories", [])
        self.category_names = {
            0: "background",
            **{int(item["id"]): item["name"] for item in categories},
        }

    @torch.inference_mode()
    def predict(self, image_path: Path) -> InferenceResult:
        self.load()
        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        tensor = F.to_tensor(image)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        output = self.model([tensor.to(self.device)])[0]
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - started
        output = {key: value.detach().cpu() for key, value in output.items()}
        return InferenceResult(
            image=image, output=output, category_names=self.category_names,
            checkpoint=self.checkpoint,
            checkpoint_epoch=self.checkpoint_payload.get("epoch"),
            device=str(self.device), inference_seconds=elapsed,
        )


def detections_for(result: InferenceResult, score_threshold: float, mask_threshold: float):
    rows = []
    scores = result.output["scores"].numpy()
    labels = result.output["labels"].numpy()
    boxes = result.output["boxes"].numpy()
    masks = result.output["masks"].numpy()
    for index, score in enumerate(scores):
        if float(score) < score_threshold:
            continue
        category_id = int(labels[index])
        name = result.category_names.get(category_id, str(category_id))
        mask = masks[index, 0] >= mask_threshold
        rows.append({
            "category_id": category_id, "category": name,
            "category_zh": CATEGORY_ZH.get(name, name), "score": float(score),
            "box_xyxy": [round(float(value), 2) for value in boxes[index]],
            "mask_area_pixels": int(mask.sum()),
        })
    return rows


def render_result(result: InferenceResult, score_threshold: float, mask_threshold: float) -> Image.Image:
    return render_instances(
        F.to_tensor(result.image), result.output, result.category_names,
        score_threshold=score_threshold, mask_threshold=mask_threshold,
    )


def comparison_image(original: Image.Image, predicted: Image.Image) -> Image.Image:
    gap = 12
    combined = Image.new("RGB", (original.width + predicted.width + gap,
                                 max(original.height, predicted.height)), "#E8EDF5")
    combined.paste(original, (0, 0))
    combined.paste(predicted, (original.width + gap, 0))
    return combined


class PreviewCanvas(tk.Canvas):
    def __init__(self, master, on_select):
        super().__init__(master, background=COLORS["canvas"], highlightthickness=0, bd=0)
        self.image = None
        self.photo = None
        self.on_select = on_select
        self.bind("<Configure>", lambda _event: self.refresh())
        self.bind("<Button-1>", lambda _event: self.on_select())

    def set_image(self, image: Image.Image | None):
        self.image = image.copy() if image is not None else None
        self.refresh()

    def refresh(self):
        self.delete("all")
        width = max(self.winfo_width(), 200)
        height = max(self.winfo_height(), 200)
        if self.image is None:
            self.create_oval(width / 2 - 32, height / 2 - 90, width / 2 + 32, height / 2 - 26,
                             fill="#EEEAFD", outline="")
            self.create_text(width / 2, height / 2 - 58, text="＋", fill=COLORS["accent"],
                             font=(FONT, 30, "bold"))
            self.create_text(width / 2, height / 2 + 4, text="点击这里选择一张时尚图片",
                             fill=COLORS["text"], font=(FONT, 16, "bold"))
            self.create_text(width / 2, height / 2 + 36,
                             text="支持 JPG、PNG、BMP、WebP｜图片仅在本机处理",
                             fill=COLORS["muted"], font=(FONT, 10))
            return
        scale = min((width - 16) / self.image.width, (height - 16) / self.image.height)
        scale = max(scale, 0.01)
        size = (max(1, round(self.image.width * scale)), max(1, round(self.image.height * scale)))
        resized = self.image.resize(size, Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(resized)
        x, y = width / 2, height / 2
        self.create_rectangle(x - size[0] / 2 - 5, y - size[1] / 2 - 5,
                              x + size[0] / 2 + 5, y + size[1] / 2 + 5,
                              fill="#FFFFFF", outline=COLORS["line"])
        self.create_image(x, y, image=self.photo, anchor="center")


class MetricCard(ctk.CTkFrame):
    def __init__(self, master, title: str, accent: str):
        super().__init__(master, fg_color=COLORS["card"], corner_radius=12, height=78,
                         border_width=1, border_color=COLORS["line"])
        self.grid_propagate(False)
        self.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(self, text=title, text_color=COLORS["muted"],
                     font=(FONT, 10)).grid(row=0, column=0, sticky="w", padx=16, pady=(7, 0))
        self.value = ctk.CTkLabel(self, text="—", text_color=COLORS["text"],
                                  font=(FONT, 20, "bold"))
        self.value.grid(row=1, column=0, sticky="w", padx=16)
        self.note = ctk.CTkLabel(self, text="等待识别", text_color=accent, font=(FONT, 9))

    def set(self, value: str, note: str):
        self.value.configure(text=value)
        self.note.configure(text=note)


class ZoomWindow(ctk.CTkToplevel):
    """独立大图窗口：缩放只改变显示，不修改图片或推理结果。"""

    def __init__(self, master, image: Image.Image):
        super().__init__(master)
        self.source = image.copy()
        self.zoom = 1.0
        self.photo = None
        self.title("时尚智能 V2.2｜大图查看")
        width = min(1400, self.winfo_screenwidth() - 100)
        height = min(900, self.winfo_screenheight() - 100)
        self.geometry(f"{width}x{height}")
        self.minsize(760, 560)
        self.configure(fg_color=COLORS["window"])
        toolbar = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=0, height=58)
        toolbar.pack(fill="x")
        ctk.CTkLabel(toolbar, text="大图查看", text_color=COLORS["text"],
                     font=(FONT, 15, "bold")).pack(side="left", padx=18)
        ctk.CTkLabel(toolbar, text="滚轮缩放 · 拖动滚动条查看细节",
                     text_color=COLORS["muted"], font=(FONT, 10)).pack(side="left", padx=8)
        ctk.CTkButton(toolbar, text="适应窗口", width=82, command=self.fit,
                      fg_color=COLORS["accent"], hover_color=COLORS["accent_hover"]).pack(side="right", padx=(6, 16), pady=10)
        ctk.CTkButton(toolbar, text="原始尺寸", width=82, command=self.actual_size,
                      fg_color="#E9EDF4", text_color=COLORS["text"], hover_color="#DCE3ED").pack(side="right", padx=6)
        ctk.CTkButton(toolbar, text="＋", width=38, command=lambda: self.zoom_by(1.25),
                      fg_color="#E9EDF4", text_color=COLORS["text"], hover_color="#DCE3ED").pack(side="right", padx=3)
        self.zoom_label = ctk.CTkLabel(toolbar, text="100%", width=52, text_color=COLORS["muted"],
                                       font=(FONT, 10))
        self.zoom_label.pack(side="right")
        ctk.CTkButton(toolbar, text="－", width=38, command=lambda: self.zoom_by(0.8),
                      fg_color="#E9EDF4", text_color=COLORS["text"], hover_color="#DCE3ED").pack(side="right", padx=3)
        body = ctk.CTkFrame(self, fg_color="#E8EDF4", corner_radius=0)
        body.pack(fill="both", expand=True)
        body.grid_rowconfigure(0, weight=1)
        body.grid_columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(body, background="#E8EDF4", highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        ybar = ttk.Scrollbar(body, orient="vertical", command=self.canvas.yview)
        ybar.grid(row=0, column=1, sticky="ns")
        xbar = ttk.Scrollbar(body, orient="horizontal", command=self.canvas.xview)
        xbar.grid(row=1, column=0, sticky="ew")
        self.canvas.configure(yscrollcommand=ybar.set, xscrollcommand=xbar.set)
        self.canvas.bind("<MouseWheel>", self._mouse_wheel)
        self.canvas.bind("<Configure>", lambda _event: self.fit() if not self.photo else None)
        self.after(80, self.fit)

    def _mouse_wheel(self, event):
        self.zoom_by(1.12 if event.delta > 0 else 0.89)

    def zoom_by(self, factor: float):
        self.zoom = min(5.0, max(0.10, self.zoom * factor))
        self.refresh()

    def fit(self):
        width = max(self.canvas.winfo_width() - 28, 100)
        height = max(self.canvas.winfo_height() - 28, 100)
        self.zoom = min(width / self.source.width, height / self.source.height)
        self.refresh()

    def actual_size(self):
        self.zoom = 1.0
        self.refresh()

    def refresh(self):
        size = (max(1, round(self.source.width * self.zoom)),
                max(1, round(self.source.height * self.zoom)))
        resized = self.source.resize(size, Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(resized)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        self.canvas.configure(scrollregion=(0, 0, size[0], size[1]))
        self.zoom_label.configure(text=f"{self.zoom * 100:.0f}%")


class FashionGUI(ctk.CTk):
    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("light")
        self.title("时尚智能 V2.2｜服装检测与实例分割")
        self.geometry("1440x900")
        self.minsize(1200, 760)
        self.configure(fg_color=COLORS["window"])
        self.events: queue.Queue = queue.Queue()
        self.worker = None
        self.predictor = None
        self.result: InferenceResult | None = None
        self.rendered: Image.Image | None = None
        self.source_path: Path | None = None
        self.checkpoint = next((p for p in DEFAULT_CHECKPOINTS if p.is_file()), DEFAULT_CHECKPOINTS[0])
        self.render_job = None
        self.score_var = tk.DoubleVar(value=0.50)
        self.mask_var = tk.DoubleVar(value=0.50)
        self.view_var = tk.StringVar(value="分割结果")
        self._build_table_style()
        self._build_layout()
        self.after(100, self._poll_events)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_table_style(self):
        style = ttk.Style(self)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("Fashion.Treeview", background="#FFFFFF", fieldbackground="#FFFFFF",
                        foreground=COLORS["text"], font=(FONT, 10), rowheight=31,
                        borderwidth=0, relief="flat")
        style.configure("Fashion.Treeview.Heading", background="#F3F6FB", foreground=COLORS["muted"],
                        font=(FONT, 10, "bold"), relief="flat", padding=(8, 9))
        style.map("Fashion.Treeview", background=[("selected", "#EAE6FD")],
                  foreground=[("selected", COLORS["text"])])

    def _build_layout(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self._build_sidebar()
        main = ctk.CTkFrame(self, fg_color="transparent")
        main.grid(row=0, column=1, sticky="nsew", padx=24, pady=22)
        main.grid_columnconfigure(0, weight=1)
        main.grid_rowconfigure(3, weight=1)
        self._build_header(main)
        self._build_metrics(main)
        self._build_workspace(main)
        self._build_details(main)

    def _build_sidebar(self):
        side = ctk.CTkFrame(self, width=278, fg_color=COLORS["sidebar"], corner_radius=0)
        side.grid(row=0, column=0, sticky="nsew")
        side.grid_propagate(False)
        side.grid_columnconfigure(0, weight=1)
        brand = ctk.CTkFrame(side, fg_color="transparent")
        brand.grid(row=0, column=0, sticky="ew", padx=22, pady=(25, 22))
        ctk.CTkLabel(brand, text="时", width=43, height=43, fg_color=COLORS["accent"],
                     corner_radius=12, text_color="#FFFFFF", font=(FONT, 20, "bold")).pack(side="left")
        text = ctk.CTkFrame(brand, fg_color="transparent")
        text.pack(side="left", padx=11)
        ctk.CTkLabel(text, text="时尚智能", text_color="#FFFFFF",
                     font=(FONT, 18, "bold")).pack(anchor="w")
        ctk.CTkLabel(text, text="服装分割工作台  V2.2", text_color="#9AA7BA",
                     font=(FONT, 10)).pack(anchor="w", pady=(3, 0))

        ctk.CTkLabel(side, text="项目工作台", text_color="#7F8DA3", font=(FONT, 10)).grid(
            row=1, column=0, sticky="w", padx=25, pady=(0, 8))
        ctk.CTkLabel(side, text="▣   图像识别", fg_color=COLORS["sidebar_hover"],
                     text_color="#FFFFFF", corner_radius=9, height=39,
                     font=(FONT, 12, "bold"), anchor="w").grid(row=2, column=0, sticky="ew", padx=17)

        upload = ctk.CTkFrame(side, fg_color=COLORS["sidebar_card"], corner_radius=13)
        upload.grid(row=3, column=0, sticky="ew", padx=17, pady=(23, 14))
        ctk.CTkLabel(upload, text="01  输入图片", text_color="#FFFFFF",
                     font=(FONT, 12, "bold")).pack(anchor="w", padx=15, pady=(14, 3))
        self.file_label = ctk.CTkLabel(upload, text="尚未选择图片", text_color="#9AA7BA",
                                       font=(FONT, 10), wraplength=220, justify="left")
        self.file_label.pack(anchor="w", padx=15, pady=(0, 12))
        self.choose_button = ctk.CTkButton(
            upload, text="＋  选择本地图片", command=self.choose_image, height=38,
            fg_color="#303D50", hover_color="#3A485C", text_color="#FFFFFF", font=(FONT, 11),
        )
        self.choose_button.pack(fill="x", padx=14, pady=(0, 14))

        params = ctk.CTkFrame(side, fg_color=COLORS["sidebar_card"], corner_radius=13)
        params.grid(row=4, column=0, sticky="ew", padx=17, pady=(0, 14))
        header = ctk.CTkFrame(params, fg_color="transparent")
        header.pack(fill="x", padx=15, pady=(14, 12))
        ctk.CTkLabel(header, text="02  识别参数", text_color="#FFFFFF",
                     font=(FONT, 12, "bold")).pack(side="left")
        ctk.CTkButton(header, text="重置", width=44, height=23, command=self.reset_thresholds,
                      fg_color="#303D50", hover_color="#3A485C", font=(FONT, 9)).pack(side="right")
        self.score_title = ctk.CTkLabel(params, text="置信度阈值   0.50", text_color="#C7D0DD",
                                        font=(FONT, 10))
        self.score_title.pack(anchor="w", padx=15)
        self.score_scale = ctk.CTkSlider(params, from_=0.05, to=0.95, variable=self.score_var,
                                         command=self._threshold_changed, progress_color=COLORS["accent"],
                                         button_color="#8B7CF6", button_hover_color="#A397F8")
        self.score_scale.pack(fill="x", padx=15, pady=(2, 12))
        ctk.CTkLabel(params, text="过滤低置信度实例", text_color="#7F8DA3",
                     font=(FONT, 9)).pack(anchor="w", padx=15, pady=(0, 10))
        self.mask_title = ctk.CTkLabel(params, text="掩码阈值   0.50", text_color="#C7D0DD",
                                       font=(FONT, 10))
        self.mask_title.pack(anchor="w", padx=15)
        self.mask_scale = ctk.CTkSlider(params, from_=0.10, to=0.90, variable=self.mask_var,
                                        command=self._threshold_changed, progress_color=COLORS["teal"],
                                        button_color="#36CABC", button_hover_color="#68DCD2")
        self.mask_scale.pack(fill="x", padx=15, pady=(2, 12))
        ctk.CTkLabel(params, text="调整分割区域的边界范围", text_color="#7F8DA3",
                     font=(FONT, 9)).pack(anchor="w", padx=15, pady=(0, 14))

        self.run_button = ctk.CTkButton(
            side, text="开始识别  →", command=self.run_inference, height=46,
            fg_color=COLORS["accent"], hover_color=COLORS["accent_hover"],
            text_color="#FFFFFF", font=(FONT, 13, "bold"), corner_radius=11,
        )
        self.run_button.grid(row=5, column=0, sticky="ew", padx=17, pady=(2, 9))
        self.save_button = ctk.CTkButton(
            side, text="保存结果图片与数值", command=self.save_result, height=37, state="disabled",
            fg_color="transparent", hover_color=COLORS["sidebar_hover"], border_width=1,
            border_color="#445168", text_color="#D9E0EA", font=(FONT, 11),
        )
        self.save_button.grid(row=6, column=0, sticky="ew", padx=17)

        model = ctk.CTkFrame(side, fg_color="transparent")
        model.grid(row=7, column=0, sticky="sew", padx=21, pady=18)
        side.grid_rowconfigure(7, weight=1)
        top = ctk.CTkFrame(model, fg_color="transparent")
        top.pack(fill="x")
        ctk.CTkLabel(top, text="当前模型", text_color="#7F8DA3", font=(FONT, 9)).pack(side="left")
        ctk.CTkButton(top, text="更换", width=38, height=21, command=self.choose_checkpoint,
                      fg_color="#303D50", hover_color="#3A485C", font=(FONT, 9)).pack(side="right")
        self.model_label = ctk.CTkLabel(model, text=self.checkpoint.name, text_color="#D5DDE8",
                                        font=(FONT, 10), wraplength=225, justify="left")
        self.model_label.pack(anchor="w", pady=(5, 5))
        self.model_state = ctk.CTkLabel(model, text="●  权重待加载 · 自动选择计算设备",
                                        text_color="#D9A94E", font=(FONT, 9))
        self.model_state.pack(anchor="w")

    def _build_header(self, main):
        header = ctk.CTkFrame(main, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", pady=(0, 17))
        left = ctk.CTkFrame(header, fg_color="transparent")
        left.pack(side="left")
        ctk.CTkLabel(left, text="服装实例分割工作台", text_color=COLORS["text"],
                     font=(FONT, 25, "bold")).pack(anchor="w")
        ctk.CTkLabel(left, text="输入一张图片，观察模型如何定位服装并分离每一件实例",
                     text_color=COLORS["muted"], font=(FONT, 11)).pack(anchor="w", pady=(5, 0))
        ctk.CTkLabel(header, text="●  本地运行 · 图片不上传", text_color=COLORS["green"],
                     fg_color="#E4F6EF", corner_radius=15, height=31,
                     font=(FONT, 10)).pack(side="right", pady=8)

    def _build_metrics(self, main):
        metrics = ctk.CTkFrame(main, fg_color="transparent")
        metrics.grid(row=1, column=0, sticky="ew", pady=(0, 15))
        for index in range(4):
            metrics.grid_columnconfigure(index, weight=1, uniform="metric")
        self.metric_instances = MetricCard(metrics, "识别实例", COLORS["accent"])
        self.metric_instances.grid(row=0, column=0, sticky="ew", padx=(0, 7))
        self.metric_score = MetricCard(metrics, "平均置信度", COLORS["teal"])
        self.metric_score.grid(row=0, column=1, sticky="ew", padx=7)
        self.metric_time = MetricCard(metrics, "模型推理耗时", "#E0795E")
        self.metric_time.grid(row=0, column=2, sticky="ew", padx=7)
        self.metric_size = MetricCard(metrics, "输入图片尺寸", "#4385D8")
        self.metric_size.grid(row=0, column=3, sticky="ew", padx=(7, 0))

    def _build_workspace(self, main):
        workspace = ctk.CTkFrame(main, fg_color=COLORS["card"], corner_radius=15,
                                 border_width=1, border_color=COLORS["line"])
        workspace.grid(row=3, column=0, sticky="nsew")
        workspace.grid_columnconfigure(0, weight=1)
        workspace.grid_rowconfigure(1, weight=1)
        top = ctk.CTkFrame(workspace, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=18, pady=(14, 10))
        ctk.CTkLabel(top, text="可视化结果", text_color=COLORS["text"],
                     font=(FONT, 13, "bold")).pack(side="left")
        ctk.CTkLabel(top, text="图片在主画布内自适应放大显示", text_color=COLORS["muted"],
                     font=(FONT, 9)).pack(side="left", padx=14)
        self.view_switch = ctk.CTkSegmentedButton(
            top, values=["分割结果", "原始图片", "左右对比"], variable=self.view_var,
            command=lambda _value: self._refresh_preview(), selected_color=COLORS["accent"],
            selected_hover_color=COLORS["accent_hover"], unselected_color="#EEF2F7",
            unselected_hover_color="#E2E8F0", text_color=COLORS["text"], font=(FONT, 10),
        )
        self.view_switch.pack(side="right")
        self.preview = PreviewCanvas(workspace, self.choose_image)
        self.preview.grid(row=1, column=0, sticky="nsew", padx=18)
        footer = ctk.CTkFrame(workspace, fg_color="transparent")
        footer.grid(row=2, column=0, sticky="ew", padx=18, pady=(10, 13))
        self.status_var = tk.StringVar(value="准备就绪。请先选择图片，再点击左侧“开始识别”。")
        ctk.CTkLabel(footer, textvariable=self.status_var, text_color=COLORS["muted"],
                     font=(FONT, 10), anchor="w").pack(side="left", fill="x", expand=True)
        self.progress = ctk.CTkProgressBar(footer, width=125, height=5, progress_color=COLORS["accent"],
                                           fg_color="#E8EDF4", mode="indeterminate")
        self.progress.pack(side="right", padx=(12, 0))
        self.progress.set(0)

    def _build_details(self, main):
        self.details_expanded = False
        self.details_count = 0
        self.details = ctk.CTkFrame(main, fg_color=COLORS["card"], corner_radius=12,
                                    border_width=1, border_color=COLORS["line"], height=42)
        self.details.grid(row=4, column=0, sticky="ew", pady=(10, 0))
        self.details.grid_propagate(False)
        self.details_button = ctk.CTkButton(
            self.details, text="实例明细　点击展开 ▼", command=self.toggle_details,
            fg_color="transparent", hover_color="#EEF2F7", text_color=COLORS["text"],
            anchor="w", font=(FONT, 11, "bold"), height=34,
        )
        self.details_button.pack(fill="x", padx=7, pady=3)
        self.details_body = ctk.CTkFrame(self.details, fg_color="transparent")
        columns = ("index", "category", "score", "area", "box")
        self.table = ttk.Treeview(self.details_body, columns=columns, show="headings", height=3,
                                  style="Fashion.Treeview")
        headings = {
            "index": ("序号", 55), "category": ("服装类别", 150), "score": ("置信度", 100),
            "area": ("掩码面积 / 像素", 150), "box": ("检测框坐标  [x1, y1, x2, y2]", 480),
        }
        for key, (text, width) in headings.items():
            self.table.heading(key, text=text)
            self.table.column(key, width=width, anchor="center" if key != "box" else "w")
        scrollbar = ttk.Scrollbar(self.details_body, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scrollbar.set)
        self.table.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    def toggle_details(self):
        self.details_expanded = not self.details_expanded
        if self.details_expanded:
            self.details.configure(height=170)
            self.details_body.pack(fill="both", expand=True, padx=14, pady=(0, 10))
        else:
            self.details_body.pack_forget()
            self.details.configure(height=42)
        action = "收起 ▲" if self.details_expanded else "点击展开 ▼"
        self.details_button.configure(text=f"实例明细（{self.details_count}）　{action}")

    def open_large_preview(self):
        if self.preview.image is None:
            messagebox.showinfo("请先选择图片", "选择图片后即可使用大图查看。", parent=self)
            return
        existing = getattr(self, "zoom_window", None)
        if existing is not None and existing.winfo_exists():
            existing.lift()
            existing.focus_set()
            return
        self.zoom_window = ZoomWindow(self, self.preview.image)
        self.zoom_window.focus_set()

    def choose_image(self):
        path = filedialog.askopenfilename(title="选择一张时尚图片", filetypes=IMAGE_TYPES)
        if not path:
            return
        try:
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                image.load()
        except Exception as exc:
            messagebox.showerror("无法读取图片", str(exc), parent=self)
            return
        self.source_path = Path(path)
        self.result = None
        self.rendered = None
        self.file_label.configure(text=self.source_path.name)
        self.metric_size.set(f"{image.width} × {image.height}", "图片已载入")
        self.metric_instances.set("—", "等待识别")
        self.metric_score.set("—", "等待识别")
        self.metric_time.set("—", "等待识别")
        self._clear_table()
        self.details_count = 0
        self.details_button.configure(text="实例明细　点击展开 ▼")
        self.save_button.configure(state="disabled")
        self.view_var.set("原始图片")
        self.view_switch.set("原始图片")
        self.preview.set_image(image)
        self.status_var.set("图片已载入。点击左侧“开始识别”，首次运行会先加载模型。")

    def choose_checkpoint(self):
        path = filedialog.askopenfilename(title="选择本项目训练权重", filetypes=[("PyTorch 权重", "*.pt")])
        if not path:
            return
        if self.worker and self.worker.is_alive():
            messagebox.showinfo("正在识别", "请等待当前识别结束后再更换模型。", parent=self)
            return
        self.checkpoint = Path(path)
        self.predictor = None
        self.model_label.configure(text=self.checkpoint.name)
        self.model_state.configure(text="●  权重待加载", text_color="#D9A94E")
        self.status_var.set("模型已切换，将在下次识别时加载。仅可加载本项目可信权重。")

    def reset_thresholds(self):
        self.score_var.set(0.50)
        self.mask_var.set(0.50)
        self._threshold_changed()

    def run_inference(self):
        if self.source_path is None:
            messagebox.showinfo("请先选择图片", "先选择一张图片，再开始识别。", parent=self)
            return
        if self.worker and self.worker.is_alive():
            return
        self.run_button.configure(state="disabled", text="正在识别…")
        self.choose_button.configure(state="disabled")
        self.save_button.configure(state="disabled")
        self.progress.start()
        self.status_var.set("正在加载模型并执行真实推理，请稍候……")
        self.predictor = self.predictor or FashionPredictor(self.checkpoint, "auto")
        self.worker = threading.Thread(target=self._inference_worker, daemon=True)
        self.worker.start()

    def _inference_worker(self):
        try:
            self.events.put(("success", self.predictor.predict(self.source_path)))
        except Exception as exc:
            self.events.put(("error", f"{type(exc).__name__}: {exc}"))

    def _poll_events(self):
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "success":
                    self._inference_done(payload)
                else:
                    self._inference_failed(payload)
        except queue.Empty:
            pass
        if self.winfo_exists():
            self.after(100, self._poll_events)

    def _inference_done(self, result: InferenceResult):
        self.result = result
        self.progress.stop()
        self.progress.set(0)
        self.run_button.configure(state="normal", text="重新识别  →")
        self.choose_button.configure(state="normal")
        self.save_button.configure(state="normal")
        device_text = "显卡加速" if result.device == "cuda" else "处理器运行"
        self.model_state.configure(text=f"●  模型已加载 · {device_text}", text_color="#55D9B5")
        self.metric_time.set(f"{result.inference_seconds:.2f} 秒", device_text)
        self.view_var.set("分割结果")
        self.view_switch.set("分割结果")
        self._refresh_result()

    def _inference_failed(self, error: str):
        self.progress.stop()
        self.progress.set(0)
        self.run_button.configure(state="normal", text="开始识别  →")
        self.choose_button.configure(state="normal")
        self.status_var.set("识别失败，请检查权重和运行环境。")
        messagebox.showerror("识别失败", error, parent=self)

    def _threshold_changed(self, _value=None):
        self.score_title.configure(text=f"置信度阈值   {self.score_var.get():.2f}")
        self.mask_title.configure(text=f"掩码阈值   {self.mask_var.get():.2f}")
        if self.result is None:
            return
        if self.render_job is not None:
            self.after_cancel(self.render_job)
        self.render_job = self.after(100, self._refresh_result)

    def _refresh_result(self):
        self.render_job = None
        if self.result is None:
            return
        score, mask = self.score_var.get(), self.mask_var.get()
        self.rendered = render_result(self.result, score, mask)
        rows = detections_for(self.result, score, mask)
        self.details_count = len(rows)
        action = "收起 ▲" if self.details_expanded else "点击展开 ▼"
        self.details_button.configure(text=f"实例明细（{len(rows)}）　{action}")
        self._clear_table()
        for index, row in enumerate(rows, start=1):
            self.table.insert("", "end", values=(
                index, row["category_zh"], f"{row['score']:.3f}",
                f"{row['mask_area_pixels']:,}", row["box_xyxy"],
            ))
        average = sum(row["score"] for row in rows) / len(rows) if rows else 0
        self.metric_instances.set(str(len(rows)), "当前阈值下的实例")
        self.metric_score.set(f"{average * 100:.1f}%" if rows else "—", "当前显示实例的均值")
        self._refresh_preview()
        self.status_var.set(
            f"识别完成：显示 {len(rows)} 件实例｜置信度 {score:.2f}｜掩码阈值 {mask:.2f}｜"
            "拖动左侧滑块可实时比较"
        )

    def _refresh_preview(self):
        if self.source_path is None:
            self.preview.set_image(None)
            return
        if self.result is None:
            with Image.open(self.source_path) as source:
                self.preview.set_image(ImageOps.exif_transpose(source).convert("RGB"))
            return
        view = self.view_var.get()
        if view == "原始图片":
            self.preview.set_image(self.result.image)
        elif view == "左右对比" and self.rendered is not None:
            self.preview.set_image(comparison_image(self.result.image, self.rendered))
        else:
            self.preview.set_image(self.rendered)

    def _clear_table(self):
        for item in self.table.get_children():
            self.table.delete(item)

    def save_result(self):
        if self.result is None or self.rendered is None or self.source_path is None:
            return
        path = filedialog.asksaveasfilename(
            title="保存分割结果", defaultextension=".png",
            initialfile=f"{self.source_path.stem}_V2.2_分割结果.png",
            filetypes=[("PNG 图片", "*.png")],
        )
        if not path:
            return
        output_path = Path(path)
        score, mask = self.score_var.get(), self.mask_var.get()
        rows = detections_for(self.result, score, mask)
        try:
            self.rendered.save(output_path)
            payload = {
                "project_version": "V2.2", "source_image": str(self.source_path),
                "checkpoint": str(self.result.checkpoint),
                "checkpoint_epoch": self.result.checkpoint_epoch, "device": self.result.device,
                "inference_seconds": self.result.inference_seconds,
                "score_threshold": score, "mask_threshold": mask, "detections": rows,
                "note": "任意输入图片属于域外定性观察，不参与测试集定量指标。",
            }
            json_path = output_path.with_suffix(".json")
            with json_path.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
        except Exception as exc:
            messagebox.showerror("保存失败", str(exc), parent=self)
            return
        self.status_var.set(f"已保存结果图片和数值：{output_path.name}、{json_path.name}")
        messagebox.showinfo("保存成功", f"结果图片：\n{output_path}\n\n实例数值：\n{json_path}", parent=self)

    def _on_close(self):
        if self.worker and self.worker.is_alive():
            if not messagebox.askyesno("识别仍在进行", "确定关闭吗？后台识别结果将不会保存。", parent=self):
                return
        self.destroy()


def self_test(args) -> int:
    checkpoint = args.checkpoint or next((p for p in DEFAULT_CHECKPOINTS if p.is_file()), None)
    if checkpoint is None:
        raise FileNotFoundError("未找到 weights/v21_best.pt 或 runs/v21_augmented/best.pt")
    result = FashionPredictor(checkpoint, args.device).predict(Path(args.input))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    render_result(result, args.score_threshold, args.mask_threshold).save(output)
    rows = detections_for(result, args.score_threshold, args.mask_threshold)
    print(json.dumps({
        "ok": True, "output": str(output), "device": result.device,
        "inference_seconds": result.inference_seconds, "instances": len(rows),
        "checkpoint": str(result.checkpoint), "checkpoint_epoch": result.checkpoint_epoch,
    }, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="时尚智能 V2.2 本地 GUI")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--input")
    parser.add_argument("--output")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--mask-threshold", type=float, default=0.5)
    args = parser.parse_args()
    if args.self_test:
        if not args.input or not args.output:
            parser.error("--self-test 需要同时提供 --input 和 --output")
        return self_test(args)
    app = FashionGUI()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
