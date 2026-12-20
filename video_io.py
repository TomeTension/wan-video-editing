"""Small RGB video I/O helpers. FFmpeg comes from the imageio-ffmpeg wheel."""
from contextlib import closing
from pathlib import Path

import imageio_ffmpeg as ffmpeg
from PIL import Image, ImageDraw


def read_video(path, count, fps, long_edge, *, start=0.0, size=None):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with closing(ffmpeg.read_frames(str(path), input_params=["-ss", str(start)],
                                    output_params=["-vf", f"fps={fps}", "-frames:v", str(count)])) as frames:
        w, h = next(frames)["size"]
        if size is None:
            size = tuple(max(16, round(x * long_edge / max(w, h) / 16) * 16) for x in (w, h))
        return [Image.frombytes("RGB", (w, h), data).resize(size, Image.Resampling.LANCZOS)
                for data in frames]


def write_video(path, frames, fps):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    size = frames[0].size
    with closing(ffmpeg.write_frames(str(path), size, fps=fps, codec="libx264",
                                     pix_fmt_out="yuv420p", macro_block_size=1,
                                     quality=None, output_params=["-crf", "15", "-movflags", "+faststart"])) as writer:
        next(writer)
        for frame in frames:
            if frame.size != size:
                raise ValueError("视频帧尺寸不一致")
            writer.send(frame.convert("RGB").tobytes())
    if not path.is_file() or path.stat().st_size < 100:
        raise RuntimeError(f"视频写入失败 {path}")


def make_masks(source, box, mask_path, fps, start):
    size = source[0].size
    if box:
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError("--box 请使用介于 0 和 1 之间的左、上、右、下坐标")
        mask = Image.new("L", size)
        w, h = size
        ImageDraw.Draw(mask).rectangle((int(x1*w), int(y1*h), int(x2*w), int(y2*h)), fill=255)
        masks = [mask] * len(source)
    elif mask_path.suffix.lower() in {".png", ".bmp", ".jpg", ".jpeg", ".webp"}:
        with Image.open(mask_path) as img:
            masks = [img.convert("L").resize(size, Image.Resampling.NEAREST)] * len(source)
    else:
        masks = read_video(mask_path, len(source), fps, max(size), size=size, start=start)
        if len(masks) != len(source):
            raise ValueError("掩码视频比选取的片段短，请检查时长和起始时间")
    masks = [m.convert("L").point(lambda x: 255 if x >= 128 else 0) for m in masks]
    if not any(m.getbbox() for m in masks):
        raise ValueError("掩码全黑，没有待编辑区域")
    return masks
