"""Local, single-GPU text-guided video inpainting with Wan2.1 VACE."""
import argparse
import gc
import json
import os
import time
from pathlib import Path

from PIL import Image, ImageChops, ImageFilter

from download import MODEL, REPO, ROOT
from video_io import make_masks, read_video, write_video

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HOME"] = str(ROOT / ".cache" / "hf")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

DEMO_PROMPT = (
    "写实产品摄影特写。浅色木桌上放着一颗饱满鲜红的苹果，表皮光滑有天然细小斑点，"
    "顶部有一根棕色短果柄和一片小绿叶。柔和的阳光从左上方照亮苹果，桌面上有自然的阴影。"
    "背景是浅青绿色的墙。镜头缓慢向右平移，苹果在画面中从右向左移动。"
)
NEGATIVE = "低质量，过曝，模糊，扭曲，变形，闪烁，重影，重复物体，文字，字幕，水印，边框，噪点，画面抖动"


def encode_prompts(prompts):
    """Map weights on demand, use CPU embedding lookup and offload each encoder layer."""
    import torch
    from accelerate import cpu_offload
    from transformers import T5TokenizerFast, UMT5EncoderModel
    from diffusers.pipelines.wan.pipeline_wan_vace import prompt_clean

    tokenizer = T5TokenizerFast.from_pretrained(MODEL / "tokenizer", local_files_only=True)
    tokens = tokenizer([prompt_clean(p) for p in prompts], padding=True, truncation=True,
                       max_length=512, return_tensors="pt")
    encoder = UMT5EncoderModel.from_pretrained(
        MODEL / "text_encoder", dtype=torch.bfloat16, local_files_only=True,
        low_cpu_mem_usage=True, use_safetensors=True,
    ).eval()
    inputs = encoder.get_input_embeddings()(tokens.input_ids)
    cpu_offload(encoder, execution_device=torch.device("cuda:0"))
    mask = tokens.attention_mask.cuda()
    hidden = encoder(inputs_embeds=inputs.cuda(), attention_mask=mask).last_hidden_state
    # Match WanVACEPipeline's zero padding without attending to 512 tokens in UMT5.
    hidden = hidden.masked_fill(mask.unsqueeze(-1) == 0, 0)
    return torch.nn.functional.pad(hidden, (0, 0, 0, 512 - hidden.size(1))).chunk(2)


def run_model(source, masks, args):
    import torch
    from diffusers import (AutoencoderKLWan, UniPCMultistepScheduler, WanVACEPipeline,
                           WanVACETransformer3DModel)

    if not torch.cuda.is_available():
        raise RuntimeError("未检测到支持 CUDA 的显卡，请确认使用了项目的 .venv 环境和 NVIDIA 驱动")
    torch.cuda.reset_peak_memory_stats()
    print(f"GPU  {torch.cuda.get_device_name()}，可用显存 {torch.cuda.mem_get_info()[0]/2**30:.2f} GiB")
    with torch.inference_mode():
        print("1/3  编码提示词")
        positive, negative = encode_prompts([args.prompt, args.negative])
        gc.collect()
        torch.cuda.empty_cache()
        print("2/3  加载 Wan VACE 和视频自编码器")
        transformer = WanVACETransformer3DModel.from_pretrained(
            MODEL / "transformer", torch_dtype=torch.bfloat16,
            device_map={"": 0}, local_files_only=True, use_safetensors=True,
        ).eval()
        vae = AutoencoderKLWan.from_pretrained(
            MODEL / "vae", torch_dtype=torch.float32, local_files_only=True,
            use_safetensors=True,
        ).to("cuda").eval()
        vae.enable_tiling(tile_sample_min_height=256, tile_sample_min_width=256,
                          tile_sample_stride_height=192, tile_sample_stride_width=192)
        scheduler = UniPCMultistepScheduler.from_pretrained(MODEL / "scheduler", local_files_only=True)
        pipeline = WanVACEPipeline(tokenizer=None, text_encoder=None, vae=vae,
                                   scheduler=scheduler, transformer=transformer)
        # VACE's reactive channel carries a condition even under white pixels.
        # Neutral gray there asks for replacement instead of reconstructing the source.
        video = [Image.composite(Image.new("RGB", im.size, (128,)*3), im, mask)
                 for im, mask in zip(source, masks)]
        width, height = video[0].size
        print(f"3/3  编辑 {len(video)} 帧，分辨率 {width} × {height}，采样 {args.steps} 步")
        result = pipeline(
            video=video, mask=masks, width=width, height=height, num_frames=len(video),
            prompt_embeds=positive, negative_prompt_embeds=negative, guidance_scale=args.cfg,
            num_inference_steps=args.steps, generator=torch.Generator("cpu").manual_seed(args.seed),
            output_type="pil",
        ).frames[0]
        stats = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                 "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20),
                 "video_transformer_parameters": sum(p.numel() for p in transformer.parameters())}
        return result, stats


def save_results(out, source, masks, raw, fps):
    if len(raw) != len(source) or any(frame.size != source[0].size for frame in raw):
        raise ValueError("输出视频与输入的帧数或尺寸不匹配")
    edited, comparison = [], []
    w, h = source[0].size
    for before, mask, generated in zip(source, masks, raw):
        # Feather only inside the selection so unselected pixels remain unchanged.
        alpha = ImageChops.multiply(mask, mask.filter(ImageFilter.GaussianBlur(3)))
        after = Image.composite(generated, before, alpha)
        pair = Image.new("RGB", (w*2, h))
        pair.paste(before)
        pair.paste(after, (w, 0))
        edited.append(after)
        comparison.append(pair)
    out.mkdir(parents=True, exist_ok=False)
    write_video(out / "raw.mp4", raw, fps)
    write_video(out / "edited.mp4", edited, fps)
    write_video(out / "comparison.mp4", comparison, fps)
    comparison[len(source)//2].save(out / "preview.png")


def parse_args():
    parser = argparse.ArgumentParser(description="Wan2.1 VACE 本地视频编辑，直接运行使用自带示例")
    parser.add_argument("--input", type=Path, help="原视频")
    region = parser.add_mutually_exclusive_group()
    region.add_argument("--mask", type=Path, help="黑白视频或图片，白色区域重绘")
    region.add_argument("--box", type=float, nargs=4, help="固定区域，按比例填写左 上 右 下")
    parser.add_argument("--prompt", help="描述编辑后应看到的画面")
    parser.add_argument("--negative", default=NEGATIVE)
    parser.add_argument("--out", type=Path, help="新建结果目录")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--cfg", type=float, default=5.0)
    parser.add_argument("--frames", type=int, default=17)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--start", type=float, default=0, help="起始时间，秒")
    parser.add_argument("--long-edge", type=int, default=512, help="长边像素数，自动对齐到 16")
    args = parser.parse_args()
    if args.input is None:
        args.input = ROOT / "demo" / "source.mp4"
        if not args.box and not args.mask:
            args.mask = ROOT / "demo" / "mask.mp4"
        args.prompt = args.prompt or DEMO_PROMPT
    elif not (args.prompt and args.prompt.strip() and (args.mask or args.box)):
        parser.error("请提供 --prompt 和 --mask 或 --box")
    if args.frames < 5 or args.frames % 4 != 1:
        parser.error("--frames 应为 5、9、13、17 等 4n+1 帧")
    if args.fps < 1 or args.steps < 1 or args.long_edge < 64 or args.start < 0:
        parser.error("请检查帧率、采样步数、分辨率或起始时间")
    args.out = args.out or ROOT / "outputs" / time.strftime("%Y%m%d_%H%M%S")
    if args.out.exists():
        parser.error(f"目录已存在，请更换 --out 以避免覆盖 {args.out}")
    return args


def main():
    args = parse_args()
    start = time.perf_counter()
    source = read_video(args.input, args.frames, args.fps, args.long_edge, start=args.start)
    if len(source) < 5:
        raise ValueError("视频在起始位置之后不足 5 帧")
    if len(source) < args.frames:
        args.frames = (len(source) - 1) // 4 * 4 + 1
        source = source[:args.frames]
        print(f"片段较短，实际处理 {args.frames} 帧")
    masks = make_masks(source, args.box, args.mask, args.fps, args.start)
    raw, stats = run_model(source, masks, args)
    save_results(args.out, source, masks, raw, args.fps)
    stats.update(model=REPO, size=source[0].size, seconds=round(time.perf_counter()-start, 2))
    (args.out / "run.json").write_text(json.dumps({**vars(args), **stats}, default=str,
                                                ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成，用时 {stats['seconds']} 秒，PyTorch 峰值显存 {stats['peak_allocated_mib']} MiB")
    print(args.out.resolve())


if __name__ == "__main__":
    main()
