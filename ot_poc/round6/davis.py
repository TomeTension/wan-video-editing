"""Read only selected car frames and labels from the DAVIS TrainVal archive."""
import argparse
import io
import json
import zipfile
import time
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps

URL="https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip"
OUT=Path(__file__).resolve().parent/"validation"/"davis"
SCENES=["car-roundabout","car-turn","car-shadow"]
SIZE=832766765


def fetch(start,end):
    import requests
    if not 0<=start<end<=SIZE or end-start>16800000: raise ValueError((start,end))
    for retry in range(3):
        try:
            with requests.get(URL,headers={"Range":f"bytes={start}-{end-1}"},stream=True,timeout=32) as resp:
                if resp.status_code!=206 or resp.headers.get("Content-Range")!=f"bytes {start}-{end-1}/{SIZE}":
                    raise IOError((resp.status_code,resp.headers.get("Content-Range")))
                value=resp.content
                if len(value)!=end-start: raise IOError("Truncated response")
                return value
        except (OSError,requests.RequestException):
            if retry==2: raise
            time.sleep(2+retry)


class Parts(io.RawIOBase):
    def __init__(self):
        self.pos=0
        self.spans=[]
        self.cache(SIZE-32768,SIZE)

    def cache(self,start,end):
        self.spans.append((start,end,fetch(start,end)))

    def seekable(self): return True

    def seek(self,offset,whence=0):
        self.pos=[0,self.pos,SIZE][whence]+offset
        return self.pos

    def tell(self): return self.pos

    def read(self,n=-1):
        a=self.pos
        b=min(a+n,SIZE) if n>=0 else SIZE
        if b<=a: return b""
        self.pos=b
        for start,end,value in self.spans:
            if a>=start and b<=end: return value[a-start:b-start]
        self.cache(a,b)
        return self.spans[-1][-1]


def download(names):
    OUT.mkdir(exist_ok=True,parents=True)
    stream=Parts()
    with zipfile.ZipFile(stream) as z:
        for name in names:
            folder=OUT/name
            folder.mkdir(exist_ok=True)
            for mod,ext in [("JPEGImages","jpg"),("Annotations","png")]:
                prefix=f"DAVIS/{mod}/480p/{name}/"
                files=[r for r in z.infolist() if r.filename.startswith(prefix) and r.filename.endswith("."+ext)]
                assert 17<=len(files)<=120
                if all((folder/Path(r.filename).name).exists() for r in files): continue
                a=min(r.header_offset for r in files)
                b=max(r.header_offset+r.compress_size for r in files)+512
                print(name,mod,len(files),b-a,flush=True)
                stream.cache(a,b)
                for r in files:
                    raw=z.read(r)
                    Image.open(io.BytesIO(raw)).verify()
                    (folder/Path(r.filename).name).write_bytes(raw)
            photos=sorted(folder.glob("*.jpg"))
            sheet=Image.new("RGB",(4*320,3*180))
            for idx,i in enumerate(np.linspace(0,len(photos)-1,12).round().astype(int)):
                photo=Image.open(photos[i]).convert("RGB")
                sheet.paste(photo.resize((320,180)),((idx%4)*320,(idx//4)*180))
            sheet.save(OUT/(name+".jpg"),quality=94)


def prepare(name,start,stride):
    folder=OUT/name
    indices=[start+stride*j for j in range(17)]
    frames,labels=[],[]
    for i in indices:
        rgb=Image.open(folder/f"{i:05}.jpg").convert("RGB")
        m=Image.open(folder/f"{i:05}.png")
        assert m.size==rgb.size
        frames.append(np.asarray(ImageOps.fit(rgb,(448,256),method=Image.Resampling.LANCZOS)))
        mm=np.asarray(ImageOps.fit(m,(448,256),method=Image.Resampling.NEAREST))
        assert set(np.unique(mm))<={0,1}
        labels.append(mm==1)
    target=OUT.parent/name
    target.mkdir(exist_ok=True)
    for k,data in (("src",frames),("roi",labels)):
        file=target/(k+".npy")
        if file.exists(): np.testing.assert_array_equal(np.load(file),np.stack(data))
        else: np.save(file,np.stack(data),allow_pickle=False)
    (target/"input.json").write_text(json.dumps(dict(kind="DAVIS",url=URL,sequence=name,
        frames=indices,transform="center fit 448x256, Lanczos RGB, nearest for id 1"),indent=2),encoding="utf-8")
    print(name,indices,np.mean(labels))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--fetch",nargs="+",choices=SCENES)
    p.add_argument("--use",nargs=3,action="append",default=[])
    args=p.parse_args()
    if args.fetch: download(args.fetch)
    for name,start,stride in args.use:
        assert name in SCENES
        prepare(name,int(start),int(stride))
