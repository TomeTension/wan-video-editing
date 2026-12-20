"""Isolate input rounding and transformer arithmetic on exactly the same UniPC states."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from engine import MODEL, WanVACETransformer3DModel, torch

KEYS = ("0","F","Q","C","W","B")


class FloatBlock(torch.nn.Module):
    """Use a temporary FP32 view of one block. Never requantize FP32 master parameters."""
    def __init__(self, block):
        super().__init__()
        self.base = block
        self.calls = 0

    def forward(self,*args,**kwargs):
        state = {k:t.float() if t.is_floating_point() else t
                 for items in (self.base.named_parameters(),self.base.named_buffers()) for k,t in items}
        assert all(t.dtype==torch.float32 for t in state.values() if t.is_floating_point())
        self.calls += 1
        return torch.func.functional_call(self.base,state,args,kwargs,strict=True)


def float_execution(model):
    # Upcast non-block components permanently, and both main and VACE blocks transiently.
    blocks = {name:getattr(model,name) for name in ("blocks","vace_blocks")}
    for name in blocks:
        delattr(model,name)
    model.float()
    assert all(p.dtype==torch.float32 for p in model.parameters())
    wrapped = []
    for name,group in blocks.items():
        wrappers = torch.nn.ModuleList([FloatBlock(block) for block in group])
        setattr(model,name,wrappers)
        wrapped.extend(wrappers)
    return wrapped


@torch.inference_mode()
def run(root):
    if (root/"fp32.npz").exists() or (root/"precision_run.json").exists():
        raise FileExistsError("Use a fresh folder with local.json and states.npz.")
    info = json.loads((root/"local.json").read_text(encoding="utf8"))
    assert hashlib.sha256((root/"states.npz").read_bytes()).hexdigest() == info["states_sha256"]
    with np.load(root/"states.npz",allow_pickle=False) as bank:
        data = {k:torch.from_numpy(bank[k]).cuda() for k in bank.files}
    model = WanVACETransformer3DModel.from_pretrained(
        MODEL/"transformer",torch_dtype=torch.bfloat16,device_map={"":0},
        local_files_only=True,use_safetensors=True).eval()
    dtypes = {}
    for p in model.parameters():
        dtypes[str(p.dtype)] = dtypes.get(str(p.dtype),0)+p.numel()

    def predict(x):
        return model(hidden_states=x,timestep=data["timestep"],encoder_hidden_states=data["text"].to(x.dtype),
                     control_hidden_states=data["control"].to(x.dtype),
                     control_hidden_states_scale=data["scale"].to(x.dtype),return_dict=False)[0]

    result,seconds,exact = {},{},{}
    start = time.perf_counter()
    for k in KEYS:
        pred = predict(data["y"+k].bfloat16())
        exact[k] = torch.equal(pred.float(),data["v"+k])
        if not exact[k]:
            raise RuntimeError(f"Did not reproduce C0 on state {k}")
    seconds["C0_check"] = time.perf_counter()-start
    print("Reproduced all C0 outputs bit for bit.",flush=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    wrappers = float_execution(model)
    num = [0]

    def require_float(module,inputs,output):
        assert module.weight.dtype == inputs[0].dtype == output.dtype == torch.float32
        num[0] += 1

    for layer in model.modules():
        if isinstance(layer,(torch.nn.Linear,torch.nn.Conv3d)):
            layer.register_forward_hook(require_float)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with torch.autocast("cuda",enabled=False):
        for phase in ("C1","C2"):
            start = time.perf_counter()
            for k in KEYS:
                y = data["y"+k]
                inp = y.bfloat16().float() if phase=="C1" else y
                pred = predict(inp)
                assert pred.dtype==torch.float32 and torch.isfinite(pred).all()
                result[phase+"_"+k] = pred.cpu().numpy()
                print(phase,k,round(time.perf_counter()-start,2),"s",flush=True)
            seconds[phase] = time.perf_counter()-start
    assert all(m.calls==2*len(KEYS) for m in wrappers) and num[0] > 0
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    np.savez(root/"fp32.npz",**result)
    report = dict(C0_exact=exact,model=MODEL.name,weights=dtypes,source_states=info["states_sha256"],
                  dtype="fp32",autocast=False,tf32=False,blocks=len(wrappers),
                  forward_per_block=wrappers[0].calls,checked_linear_conv3d_calls=num[0],
                  new_nfe=dict(C0_check=len(KEYS),C1=len(KEYS),C2=len(KEYS)),
                  seconds=seconds,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  fp32_sha256=hashlib.sha256((root/"fp32.npz").read_bytes()).hexdigest())
    (root/"precision_run.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")
    print(report,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=HERE/"data")
    run(parser.parse_args().out)
