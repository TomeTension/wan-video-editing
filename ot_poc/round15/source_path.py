"""R15/16. Offline Wan inference and identical inputs, independent of evaluation."""
from pathlib import Path
import sys, time, json, gc
from PIL import Image
BASE = Path(__file__).resolve().parent
POC = BASE.parent
ELEVEN = POC / 'round11'
sys.path.insert(0, str(POC / 'round10'))
from fresh import (torch, np, read, write, sha, hash_arr, check, init, identical_noise,
                   start_clock, now, persist, done, CFG, ETA, signature)
from rollout import engine, expand
from branches import save_array

def base_version():
    return sha((signature(ELEVEN)+sha(Path(__file__).read_bytes())).encode())

def source(m, scene, seed, mirror=False):
    old = ELEVEN/'results'/f'{scene}_{seed}'
    doc = read(old/'BU.json')
    rgb = np.load(ELEVEN/'inputs'/scene/'src.npy', allow_pickle=False)
    check(hash_arr(rgb)==doc['source'] and doc['stamp']==signature(ELEVEN), 'input changed')
    identical_noise(m, seed)
    check(hash_arr(m.x0)==doc['noise'], 'noise changed')
    if mirror:
        rgb = rgb[:,:,::-1,:].copy()
        m.x0 = m.x0.flip(-1)
    frames,mask,refs = m.pipe.preprocess_conditions([Image.fromarray(f) for f in rgb],
                           None,None,1,256,448,17,torch.float32,'cuda')
    check(float(mask.min())==1 and not refs[0], 'whole frame control')
    c=m.pipe.prepare_video_latents(frames,mask,refs,None,'cuda')
    # With the full reactive mask this is the normalized source VAE posterior mode.
    check(c.dtype==torch.float32 and c.shape==(1,32,5,32,56), 'latent layout')
    z=c[:,16:32].contiguous().clone()
    m.control=torch.cat([c,m.pipe.prepare_masks(mask,refs,None)],dim=1).to(torch.bfloat16)
    ctrl=hash_arr(m.control.float())
    if not mirror:
        check(ctrl==doc['control'], 'R11 control mismatch')
    return z,dict(scene=scene,seed=seed,source=hash_arr(rgb),noise=hash_arr(m.x0),
                  control=ctrl,latent=hash_arr(z),mirror=mirror)

def path_state(m,z,i):
    sigma=m.sigmas[i]
    return (1.-sigma)*z+sigma*m.x0

def encode_list(prompts):
    t=torch.cat(engine.encode_prompts(prompts)).split(1)
    check(len(t)==len(prompts),'embeddings')
    gc.collect()
    torch.cuda.empty_cache()
    return t
