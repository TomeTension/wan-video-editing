"""Time one warmed Wan VACE white-branch call using the six archived inputs, without T5/VAE."""
import argparse
import json
from pathlib import Path
from statistics import median
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from engine import MODEL, WanVACETransformer3DModel, torch
import diffusers


@torch.inference_mode()
def bench(root, repeats):
    checkpoints = ["0","F","Q","C","W","B"]
    with np.load(root/"states.npz",allow_pickle=False) as states:
        t = torch.from_numpy(states["timestep"]).cuda()
        context,control,scale = [torch.from_numpy(states[k]).cuda().bfloat16() for k in ("text","control","scale")]
        inputs = [torch.from_numpy(states["y"+k]).cuda() for k in checkpoints]
        ref = torch.from_numpy(states["v0"]).cuda()
    model = WanVACETransformer3DModel.from_pretrained(
        MODEL/"transformer",torch_dtype=torch.bfloat16,device_map={"":0},
        local_files_only=True,use_safetensors=True).eval()

    def call(x):
        return model(hidden_states=x.bfloat16(),timestep=t,encoder_hidden_states=context,
                     control_hidden_states=control,control_hidden_states_scale=scale,return_dict=False)[0].float()

    warm = call(inputs[0])
    call(inputs[1])
    error = float((warm-ref).norm()/ref.norm())
    assert torch.isfinite(warm).all()
    times=[]
    for _ in range(repeats):
        torch.cuda.synchronize()
        start=time.perf_counter()
        for x in inputs:
            call(x)
        torch.cuda.synchronize()
        times.append((time.perf_counter()-start)/len(inputs))
    hardware=torch.cuda.get_device_name()
    result=dict(gpu=hardware,torch=torch.__version__,diffusers=diffusers.__version__,model=MODEL.name,
                precision="bf16",shape=list(inputs[0].shape),new_nfe=2+len(inputs)*repeats,
                relative_diff_first_state=error,seconds_per_forward=times,median_seconds=median(times))
    previous=root/"bench_4060.json"
    if previous.exists():
        base=json.loads(previous.read_text(encoding="utf8"))
        result["speedup_vs_4060_laptop"]=base["median_seconds"]/median(times)
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--run",type=Path,default=HERE/"data")
    cli.add_argument("--repeats",type=int,default=3)
    cli.add_argument("--out",type=Path)
    args=cli.parse_args()
    if args.repeats<1 or (args.out and args.out.exists()):
        cli.error("Need a positive number of repeats and a new --out path.")
    result=bench(args.run,args.repeats)
    text=json.dumps(result,indent=2,allow_nan=False)
    if args.out:
        with args.out.open("x",encoding="utf8") as f:
            f.write(text)
    print(text)
