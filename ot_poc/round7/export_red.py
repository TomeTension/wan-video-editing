"""Export R6 plain-red text from the local T5 before VACE releases it."""
import sys
from pathlib import Path
import numpy as np
from branches import hash_arr,read,write,sha,check

HERE=Path(__file__).resolve().parent
POC=HERE.parent
sys.path.insert(0,str(POC))
from engine import PROMPTS, encode_prompts, torch


@torch.inference_mode()
def main():
    folder=HERE/"text"
    folder.mkdir(exist_ok=True)
    meta=read(POC/"round6/data/prompts.json")
    prompts=meta["prompts"]
    check(PROMPTS[2].replace("bright red","red")==prompts[2] and PROMPTS[3]==prompts[3] and
          prompts[1]==PROMPTS[1],"R6 prompt strings changed")
    emb=torch.cat(encode_prompts(prompts)).split(1)
    with np.load(POC/"round4/data/states.npz",allow_pickle=False) as old:
        np.testing.assert_array_equal(emb[3].float().cpu().numpy(),old["text"])
    dest=folder/"red.npy"
    x=emb[2].float().cpu().numpy()
    if dest.exists(): np.testing.assert_array_equal(x,np.load(dest,allow_pickle=False))
    else: np.save(dest,x,allow_pickle=False)
    info=dict(prompts=prompts,source="R6 prompts.json and engine.encode_prompts",
              red_sha256=hash_arr(x),white_sha256=hash_arr(emb[3]),negative_sha256=hash_arr(emb[1]),
              embedding_file_sha256=sha(dest.read_bytes()),shape=list(x.shape),white_matches_R4=True)
    write(folder/"red.json",info)
    print("R6 plain-red embedding",info["shape"],info["red_sha256"],"white reference matches R4")


if __name__=="__main__":
    main()
