"""Lossless RGB measurements shared across R8+ with R6 masks and definitions."""
import csv,hashlib,json,os,sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
HERE=Path(__file__).resolve().parent
POC=HERE.parent
sys.path[:0]=list(map(str,(POC,POC/"round6",POC.parent)))
from measure import measure,reduce_mask
from selection import Point,match_pair

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(data):return hashlib.sha256(data).hexdigest()
def digest(a):return sha(np.ascontiguousarray(a).tobytes())
def write(p,obj):
    tmp=p.with_suffix(p.suffix+'.part')
    tmp.write_text(json.dumps(obj,allow_nan=False,indent=2,ensure_ascii=False),encoding='utf-8')
    os.replace(tmp,p)
def save(p,items):
    if not items:raise ValueError(str(p)+' has no rows')
    names=list(dict.fromkeys(k for u in items for k in u))
    tmp=p.with_suffix(p.suffix+'.part')
    with tmp.open("w",newline="",encoding='utf-8-sig') as f:
        out=csv.DictWriter(f,fieldnames=names)
        out.writeheader()
        out.writerows(items)
    os.replace(tmp,p)
def rows(p,**filters):
    with p.open(encoding="utf-8-sig") as f:
        return [u for u in csv.DictReader(f) if all(u[k]==str(v) for k,v in filters.items())]
def C(x):
    r,g,b=x.astype(np.int16).transpose(3,0,1,2)
    return (2*r-g-b)/510.
def load(p):
    a=np.load(p,allow_pickle=False)
    assert a.shape==(17,256,448,3) and a.dtype==np.uint8
    return a

class Scene:
    def __init__(self,src,white,roi,stop=None):
        self.base={'source':load(src),'white':load(white)}
        self.ref={k:C(x) for k,x in self.base.items()}
        self.mask=np.load(roi,allow_pickle=False).astype(bool)
        assert self.mask.shape==self.ref['source'].shape
        assert self.mask.any((1,2)).all() and (~self.mask).any((1,2)).all()
        self.outside={k:~ndi.maximum_filter(self.mask,size=(1,2*k+1,2*k+1)) for k in (4,8)}
        self.stop=C(load(stop)) if stop else None
        self.w0=(self.ref['white']-self.ref['source'])[self.mask].mean()
        self.psnr=measure(self.base['source'],self.base['white'],self.mask)[0]['bg_psnr']
        self.eligible=self.psnr>=15.
        self.key=sha(("".join(digest(t) for t in [*self.base.values(),self.mask]+([self.stop] if stop else []))+sha(Path(__file__).read_bytes())).encode())

    def point(self,y,arm,q):
        gain=(C(y)-self.ref['source'])[self.mask].mean()
        return Point(arm,q,gain,gain-self.w0)

    def compute(self,y):
        c=C(y)
        obs={}
        f=self.mask
        bg=~f
        high=np.mean((y[...,0][f]>234.6)&(c[f]>.5))
        net=(c-self.ref['white'])[f].mean()
        for ref,x in self.base.items():
            val,series=measure(x,y,f)
            d=c-self.ref[ref]
            res=d[bg]
            pos=np.maximum(res,0.).mean()
            neg=np.maximum(-res,0.).mean()
            B=val['bg_red_abs']
            assert abs(pos+neg-B)<1e-12
            z=dict(B=B,signed=res.mean(),positive=pos,negative=neg,
                B2=np.square(res).mean(),R=val['red_gain'],G=net,high=high,
                MAE=val['bg_mae'],SSIM=val['bg_ssim'],
                PSNR=val['bg_psnr'] if np.isfinite(val['bg_psnr']) else None,
                flicker=val['flicker'],per_frame=series.tolist(),
                pad4=abs(d[self.outside[4]]).mean(),pad8=abs(d[self.outside[8]]).mean())
            if self.stop is not None:
                prev=(self.stop-self.ref[ref])[bg]
                v=res-prev
                cancel=(abs(prev)+abs(v)-abs(res)).mean()
                step2=(v*v).mean()
                cross=2*(prev*v).mean()
                assert abs(z['B2']-(prev**2).mean()-step2-cross)<1.e-11
                assert abs(B-abs(prev).mean()-abs(v).mean()+cancel)<1.e-11
                z.update(stop_B=abs(prev).mean(),after=abs(v).mean(),cancel=cancel,
                         after_sq=step2,cross=cross,opposite=np.mean((prev*v)<0))
            obs[ref]=z
        return obs

    def cached(self,y,directory,fp):
        directory.mkdir(exist_ok=True,parents=True)
        p=directory/(sha((fp+self.key).encode())+'.json')
        assert digest(y)==fp
        if not p.exists():write(p,self.compute(y))
        return read(p)

def compare(a,b):
    assert b['B']>0
    z=dict(B_rel=a['B']/b['B']-1)
    for k in a:
        if k=='per_frame':continue
        z['d'+k]=a[k]-b[k] if b[k] is not None and a[k] is not None else None
    return z

def analyze_cross(data,keys):
    b0,b1,r0,r1=[data[k] for k in keys]
    bright=compare(b1,b0)
    red=compare(r1,r0)
    return dict(DB=bright['B_rel'],DR=red['B_rel'],interaction=bright['B_rel']-red['B_rel'],
                I_B=bright['dB']-red['dB'],I_R=bright['dR']-red['dR'],
                reversal=bright['B_rel']<0<red['B_rel'],
                **{word+'_'+k:v for word,rec in [('bright',bright),('red',red)] for k,v in rec.items() if k!='B_rel'})
