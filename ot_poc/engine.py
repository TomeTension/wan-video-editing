"""Offline Wan2.1-VACE PoC. Loading is independent of the slider logic."""
import gc
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "ot_poc"
sys.path.insert(0, str(ROOT))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

from edit import MODEL, NEGATIVE, encode_prompts
from video_io import write_video
import numpy as np
from PIL import Image
import torch
from diffusers import (WanVACETransformer3DModel, WanVACEPipeline, AutoencoderKLWan,
                       UniPCMultistepScheduler)

W, H, FRAMES, FPS, STEPS, SEED, CFG = 448, 256, 17, 12, 20, 42, 5.
PROMPTS = [
    "A car driving along a road surrounded by trees.",
    NEGATIVE,
    "A bright red car driving along a road surrounded by trees.",
    "A white car driving along a road surrounded by trees.",
]
SOURCE_PROMPT = ("实拍汽车广告，侧面跟拍镜头。一辆纯白色的现代四门轿车正在平整的柏油路上从左向右行驶，"
                 "白色车身，黑色轮胎，深色玻璃车窗，车轮转动。画面中央始终完整显示一辆白色轿车的侧面，"
                 "车占画面宽度的一半。道路两旁是绿色的行道树和远处的现代建筑。白天，自然阳光，背景平稳后移，镜头稳定。")


def load(prompts):
    torch.cuda.reset_peak_memory_stats()
    print("Encoding prompts", flush=True)
    embs = torch.cat(encode_prompts(prompts)).split(1)
    assert len(embs) == len(prompts)
    gc.collect()
    torch.cuda.empty_cache()
    model = WanVACETransformer3DModel.from_pretrained(
        MODEL / "transformer", torch_dtype=torch.bfloat16, device_map={"": 0},
        local_files_only=True, use_safetensors=True).eval()
    vae = AutoencoderKLWan.from_pretrained(
        MODEL / "vae", torch_dtype=torch.float32, local_files_only=True,
        use_safetensors=True).to("cuda").eval()
    vae.enable_tiling(tile_sample_min_height=256, tile_sample_min_width=256,
                      tile_sample_stride_height=192, tile_sample_stride_width=192)
    sch = UniPCMultistepScheduler.from_pretrained(MODEL/"scheduler", local_files_only=True)
    assert sch.config.prediction_type == "flow_prediction" and sch.config.use_flow_sigmas
    pipe = WanVACEPipeline(tokenizer=None, text_encoder=None, vae=vae,
                           scheduler=sch, transformer=model)
    return pipe, embs


def cache_clip(out, name, rgb):
    assert rgb.shape == (FRAMES, H, W, 3) and rgb.dtype == np.uint8
    out.mkdir(parents=True, exist_ok=True)
    np.save(out/(name+".npy"), rgb, allow_pickle=False)
    frames = [Image.fromarray(f) for f in rgb]
    write_video(out/(name+".mp4"), frames, FPS)
    Image.fromarray(np.vstack(rgb[::8])).save(out/(name+"_sample.png"))


@torch.inference_mode()
def make_source():
    out = HERE / "input"
    if (out/"car.npy").exists():
        raise FileExistsError("Source already exists")
    start = time.perf_counter()
    pipe, (positive, negative) = load([SOURCE_PROMPT, NEGATIVE])
    frames = pipe(prompt_embeds=positive, negative_prompt_embeds=negative,
                  height=H, width=W, num_frames=FRAMES, guidance_scale=CFG,
                  generator=torch.Generator("cpu").manual_seed(SEED),
                  num_inference_steps=STEPS, output_type="pil").frames[0]
    cache_clip(out, "car", np.stack([np.asarray(f) for f in frames]))
    print("Source seconds", time.perf_counter() - start, flush=True)


if __name__ == "__main__":
    make_source()
