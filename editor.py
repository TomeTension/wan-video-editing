"""Offline Tk front end for edit.py. Run via start.cmd."""
import os
import subprocess
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from edit import DEMO_PROMPT, ROOT
from video_io import make_masks, read_video


class Editor:
    def __init__(self, root):
        self.root = root
        root.title("Wan 2.1 VACE  ·  本地视频编辑")
        root.resizable(False, False)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.job = self.output = None
        self.anchor = None
        top = ttk.Frame(root, padding=16)
        top.pack()
        bar = ttk.Frame(top)
        bar.pack(fill="x", pady=(0, 8))
        self.buttons = []
        for title, action in [("选择视频", self.pick_video), ("加载掩码", self.pick_mask),
                              ("恢复示例", self.demo)]:
            button = ttk.Button(bar, text=title, command=action)
            button.pack(side="left", padx=(0, 8))
            self.buttons.append(button)
        ttk.Label(bar, text="本地推理    12 fps    最多 17 帧    无音频").pack(side="right")
        self.canvas = tk.Canvas(top, width=640, height=360, highlightthickness=0,
                                background="#14222C", cursor="cross")
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.begin)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<ButtonRelease-1>", self.end)
        self.slider = ttk.Scale(top, from_=0, to=16, command=self.preview)
        self.slider.pack(fill="x", pady=(6, 3))
        self.selection = tk.StringVar()
        ttk.Label(top, textvariable=self.selection).pack(anchor="w")
        ttk.Label(top, text="目标画面    描述选区里应出现的内容、背景和运动").pack(anchor="w", pady=(10, 4))
        self.text = tk.Text(top, width=55, height=4, wrap="char", font=("Microsoft YaHei UI", 10),
                            padx=8, pady=6, borderwidth=1, relief="solid")
        self.text.pack(fill="x")
        footer = ttk.Frame(top)
        footer.pack(fill="x", pady=(12, 0))
        self.run_button = ttk.Button(footer, text="开始编辑", command=self.start)
        self.run_button.pack(side="left")
        self.buttons.append(self.run_button)
        self.open_button = ttk.Button(footer, text="打开结果目录", command=lambda: os.startfile(self.output),
                                     state="disabled")
        self.open_button.pack(side="right")
        self.status = tk.StringVar(value="可直接运行示例，或选择自己的视频")
        ttk.Label(footer, textvariable=self.status).pack(side="left", padx=12)
        self.demo()

    def demo(self):
        self.load(ROOT / "demo" / "source.mp4", ROOT / "demo" / "mask.mp4")
        self.text.delete("1.0", "end")
        self.text.insert("1.0", DEMO_PROMPT)

    def pick_video(self):
        path = filedialog.askopenfilename(title="选择视频", filetypes=[("视频", "*.mp4 *.mov *.avi *.mkv *.webm")])
        if path:
            try:
                self.load(Path(path))
                self.text.delete("1.0", "end")
                self.status.set("在画面上拖动鼠标框选编辑区域")
            except Exception as exc:
                messagebox.showerror("读取失败", str(exc))

    def load(self, path, mask=None):
        frames = read_video(path, 17, 12, 512)
        if len(frames) < 5:
            raise ValueError("片段太短，按每秒 12 帧读取时应至少有 5 帧。")
        self.frames = frames[:(len(frames)-1)//4*4+1]
        self.path, self.mask, self.box = path, mask, None
        self.masks = make_masks(self.frames, None, mask, 12, 0) if mask else []
        w, h = frames[0].size
        scale = min(640 / w, 360 / h)
        self.w, self.h = round(w*scale), round(h*scale)
        self.x, self.y = (640-self.w)//2, (360-self.h)//2
        self.slider.configure(to=len(self.frames)-1)
        self.slider.set(0)
        self.preview(0)

    def pick_mask(self):
        path = filedialog.askopenfilename(title="加载黑白掩码，白色区域重绘",
                                          filetypes=[("图片或视频", "*.png *.jpg *.bmp *.mp4 *.mov *.mkv *.avi")])
        if path:
            try:
                self.masks = make_masks(self.frames, None, Path(path), 12, 0)
            except Exception as exc:
                messagebox.showerror("读取掩码失败", str(exc))
                return
            self.mask, self.box = Path(path), None
            self.preview(self.slider.get())

    def preview(self, value):
        i = round(float(value))
        image = self.frames[i]
        if self.mask:
            overlay = Image.new("RGB", image.size, "#FFE057")
            tint = self.masks[i].point(lambda value: round(value * .28))
            image = Image.composite(overlay, image, tint)
        image = image.resize((self.w, self.h), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(image)
        self.canvas.delete("all")
        self.canvas.create_image(self.x, self.y, image=self.photo, anchor="nw")
        mode = "拖动框选区域，或加载黑白掩码"
        if self.box:
            x1, y1, x2, y2 = self.box
            self.canvas.create_rectangle(self.x+x1*self.w, self.y+y1*self.h, self.x+x2*self.w, self.y+y2*self.h,
                                         outline="#FFE057", width=2, tags="box")
            mode = "固定选区，需覆盖所有帧中的目标"
        elif self.mask:
            mode = f"掩码 {self.mask.name[:25]}（黄色区域将重绘）"
        self.selection.set(f"{self.path.name[:25]}    {i+1}/{len(self.frames)}    {mode}")

    def clamp(self, event):
        return (min(max(event.x, self.x), self.x+self.w), min(max(event.y, self.y), self.y+self.h))

    def begin(self, event):
        if self.job is None:
            self.anchor = self.clamp(event)

    def drag(self, event):
        if self.anchor:
            self.canvas.delete("box")
            self.canvas.create_rectangle(*self.anchor, *self.clamp(event), outline="#FFE057", width=2, tags="box")

    def end(self, event):
        if self.anchor:
            a, b = self.anchor
            c, d = self.clamp(event)
            if abs(a-c) > 5 and abs(b-d) > 5:
                self.box = ((min(a,c)-self.x)/self.w, (min(b,d)-self.y)/self.h,
                            (max(a,c)-self.x)/self.w, (max(b,d)-self.y)/self.h)
                self.mask = None
            self.anchor = None
            self.preview(self.slider.get())

    def start(self):
        prompt = self.text.get("1.0", "end").strip()
        if not prompt or not (self.box or self.mask):
            messagebox.showinfo("无法开始", "请先选定编辑区域，再填写目标画面描述。")
            return
        self.output = ROOT / "outputs" / time.strftime("%Y%m%d_%H%M%S")
        args = [sys.executable, "-u", str(ROOT / "edit.py"), "--input", str(self.path),
                "--out", str(self.output), "--prompt", prompt]
        args += ["--box", *map(str, self.box)] if self.box else ["--mask", str(self.mask)]
        self.job = subprocess.Popen(args, cwd=ROOT)
        self.status.set("正在编辑，请在命令窗口查看进度")
        for button in [*self.buttons, self.open_button, self.text]:
            button.configure(state="disabled")
        self.root.after(500, self.check)

    def check(self):
        result = self.job.poll()
        if result is None:
            self.root.after(500, self.check)
            return
        self.job = None
        for button in [*self.buttons, self.text]:
            button.configure(state="normal")
        if result == 0:
            self.status.set("完成，打开结果目录查看 comparison.mp4")
            self.open_button.configure(state="normal")
        else:
            self.status.set("编辑失败，请查看命令窗口的报错")

    def close(self):
        if self.job is not None and self.job.poll() is None:
            if not messagebox.askyesno("编辑尚未完成", "停止本次推理并关闭窗口？"):
                return
            self.job.terminate()
        self.root.destroy()


if __name__ == "__main__":
    window = tk.Tk()
    Editor(window)
    window.mainloop()
