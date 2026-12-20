"""Generate a local comparison page. Preview strips are visual aids, never scores."""
import argparse
import json
import numpy as np
from PIL import Image
from report import PAIRS
from evidence import R7,VIS,REPORT,EVIDENCE,RESULTS,SCENES,OLD,NEW,rows,read,rgb_path


def convert(row,keys):
    return {k:(float(row[k]) if row[k] else None) for k in keys.split()}


def make(scenes):
    videos=rows(REPORT/"videos.csv")
    pairs=rows(REPORT/"pairs.csv")
    frames=rows(REPORT/"frames.csv",reference="white")
    data=dict(scenes=scenes,contrasts=PAIRS,byScene={})
    for scene in scenes:
        event,=rows(EVIDENCE/"events.csv",scene=scene)
        info=dict(k=int(event["event"]),swap=int(event["swap"]),red_event=read(RESULTS/scene/"red.json")["red_event"],
                  clips={},pairs={})
        for arm in ("source",*OLD,*NEW):
            rgb=np.load(rgb_path(scene,arm),mmap_mode="r")
            # A single strip is loaded for each displayed video so both sides share one frame clock.
            strip=VIS/"previews"/scene
            strip.mkdir(parents=True,exist_ok=True)
            Image.fromarray(rgb.reshape(-1,rgb.shape[2],3)).save(strip/(arm+".jpg"),quality=93,subsampling=0)
            if arm=="source": continue
            entries=[r for r in videos if r["scene"]==scene and r["arm"]==arm]
            assert len(entries)==2
            clip={r["reference"]:convert(r,"red_gain net bg_red_abs bg_red_sq bg_mae bg_psnr bg_ssim flicker high_red_fraction")
                  for r in entries}
            clip.update(nfe=int(entries[0]["standalone_nfe"]),success=entries[0]["success"]=="True",
                curve=[float(r["red_gain"]) for r in frames if r["scene"]==scene and r["arm"]==arm])
            assert len(clip["curve"])==17
            info["clips"][arm]=clip
        for a,b in PAIRS:
            rs=[r for r in pairs if r["scene"]==scene and r["arm"]==a and r["control_arm"]==b]
            assert len(rs)==2 and rs[0]["present"]=="True"
            info["pairs"][a+"/"+b]=dict(status=rs[0]["status"],ratio=float(rs[0]["net_ratio"]) if rs[0]["net_ratio"] else None,
                **{r["reference"]:float(r["B_change"]) for r in rs})
        data["byScene"][scene]=info
    return data


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--page-only",action="store_true")
    options=p.parse_args()
    cache=EVIDENCE/"review_data.json"
    if not options.page_only:
        cache.write_text(json.dumps(make(SCENES),ensure_ascii=False,allow_nan=False,separators=(",",":")),encoding="utf8")
    template=(R7/"review_template.html").read_text(encoding="utf8")
    page=template.replace("/*ARCHIVE*/null",cache.read_text(encoding="utf8"))
    (R7/"review.html").write_text(page,encoding="utf8")
    print("R7 comparison page and synchronized strips",len(SCENES)*15)


if __name__=="__main__":
    main()
