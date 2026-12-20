"""Three independent T2V inputs, fixed prompts/seeds, before any editing."""
import sys
import time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from engine import load,cache_clip,NEGATIVE,H,W,STEPS,CFG,FRAMES,torch
from experiment import log

PROMPTS={
    101:"日间汽车广告，稳定的侧面跟拍，一辆纯白色现代轿车正在林间道路上行驶。完整的纯白色轿车侧面居中，黑色轮胎，车窗深色，背景是茂密的绿色树林和蓝天，阳光柔和，写实。",
    102:"真实摄影，白天，一辆白色紧凑型运动型多用途汽车行驶在郊区干燥平坦的柏油路上，两边是树木和低矮的住宅。前侧方三分之四视角跟拍，深色车窗，整个白色车身清晰可见，稳定镜头。",
    103:"写实风格，长焦镜头，一辆纯白双门跑车沿着林荫大道从右往左行驶，黑色轮胎，车身轮廓完整，车侧面朝向镜头。道路两旁有绿树、灰色的护栏和远山，白天多云，镜头平稳跟随车辆移动。"
}


@torch.inference_mode()
def generate():
    pipe,emb=load([NEGATIVE,*PROMPTS.values()])
    pipe.set_progress_bar_config(disable=True)
    for (seed,prompt),positive in zip(PROMPTS.items(),emb[1:]):
        dest=HERE/"validation"/f"s{seed}"
        if (dest/"input.json").exists(): continue
        if (dest/"src.npy").exists(): raise FileExistsError(dest)
        start=time.perf_counter()
        frames=pipe(prompt_embeds=positive,negative_prompt_embeds=emb[0],
            height=H,width=W,num_frames=FRAMES,guidance_scale=CFG,
            generator=torch.Generator("cpu").manual_seed(seed),
            num_inference_steps=STEPS,output_type="pil").frames[0]
        torch.cuda.synchronize()
        seconds=time.perf_counter()-start
        cache_clip(dest,"src",np.stack([np.asarray(f) for f in frames]))
        log(dest/"input.json",dict(kind="synthetic",seed=seed,prompt=prompt,negative=NEGATIVE,
            steps=STEPS,cfg=CFG,seconds=seconds,condition_calls=STEPS*2))
        print(seed,seconds,flush=True)


if __name__=="__main__":
    generate()
