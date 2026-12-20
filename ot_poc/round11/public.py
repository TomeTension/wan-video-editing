"""Prepare independent KITTI tracking image_2 / KITTI MOTS validation crops.
Research-only local data, see SOURCES.md. No generated clips, scores or model access.
"""
import argparse, io, zipfile, json, time, hashlib, re, collections
from pathlib import Path
import requests
import numpy as np
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'inputs'
CACHE=ROOT/'kitti'
ARCHIVE=CACHE/'instances.zip'
URL='https://s3.eu-central-1.amazonaws.com/avg-kitti/data_tracking_image_2.zip'
SIZE=15813146295
MOTS='https://www.vision.rwth-aachen.de/media/resource_files/instances.zip'
def checksum(raw):return hashlib.sha256(raw).hexdigest()
def write(f,x):
    f.parent.mkdir(exist_ok=True,parents=True)
    f.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def read(f):return json.loads(f.read_text(encoding='utf-8'))
def fetch(a,b,images=True):
    url,limit=(URL,SIZE) if images else (MOTS,22568391)
    if a<0 or b>limit or not 0<b-a<=24000000:raise ValueError((a,b))
    expected=f'bytes {a}-{b-1}/{limit}'
    for i in range(4):
        try:
            with requests.get(url,headers={'Range':f'bytes={a}-{b-1}'},stream=True,timeout=(12,65)) as resp:
                if resp.status_code!=206 or resp.headers.get('Content-Range')!=expected:
                    raise IOError((resp.status_code,resp.headers.get('Content-Range'),expected))
                value=resp.content
                if len(value)!=b-a:raise IOError('truncated response')
                return value
        except (OSError,requests.RequestException):
            if i==3: raise
            time.sleep(i+2)

class Segments(io.RawIOBase):
    def __init__(self):
        self.pos=0
        self.small={}
        self.last=None
        self.span(SIZE-32768,SIZE,True)
    def span(self,a,b,hold=False):
        f=CACHE/f'span_{a}_{b}.bin'
        if hold:
            if not f.is_file(): f.write_bytes(fetch(a,b))
            self.small[(a,b)]=f.read_bytes()
        else:self.last=(a,b,fetch(a,b))
    def seekable(self):return True
    def seek(self,offset,whence=0):
        self.pos=[0,self.pos,SIZE][whence]+offset
        return self.pos
    def tell(self):return self.pos
    def read(self,n=-1):
        a=self.pos
        b=SIZE if n<0 else min(a+n,SIZE)
        if a>=b:return b''
        self.pos=b
        if self.last:
            lo,hi,raw=self.last
            if lo<=a and b<=hi:return raw[a-lo:b-lo]
        for (lo,hi),raw in self.small.items():
            if lo<=a and b<=hi:return raw[a-lo:b-lo]
        if b-a>5000000:raise IOError((a,b))
        self.span(a,b,True)
        return self.small[(a,b)]

def motspng(z):
    return {(int(m[1]),int(m[2])):v for v in z.namelist()
        if (m:=re.search(r'(?:^|/)(\d{4})/(\d{6})\.png$',v)) and '__MACOSX' not in v}
def label(z,name):
    return np.asarray(Image.open(io.BytesIO(z.read(name))))
def scan():
    if not ARCHIVE.exists():ARCHIVE.write_bytes(fetch(0,22568391,False))
    per=collections.defaultdict(dict)
    with zipfile.ZipFile(ARCHIVE) as z:
        names=motspng(z)
        if not names:raise ValueError(z.namelist()[:2])
        print(len(names),checksum(ARCHIVE.read_bytes()))
        for (s,t),p in sorted(names.items()):
            a=label(z,p)
            h,w=a.shape
            yy,xx=np.where((a>=1000)&(a<2000))
            if len(xx)<4500:continue
            ids=a[yy,xx]
            for cid in np.flatnonzero(np.bincount(ids)>=4500):
                x=xx[ids==cid];y=yy[ids==cid]
                if x.min()<=3 or x.max()>=w-4 or y.min()<=2 or y.max()>=h-3:continue
                per[s,int(cid)][t]=(len(x),int(x.min()),int(x.max()),w,h)
    choices=[]
    for (s,cid),tr in sorted(per.items()):
        top=None
        for start in sorted(tr):
            if any(t not in tr for t in range(start,start+17)):continue
            vals=[tr[t] for t in range(start,start+17)]
            w,h=vals[0][-2:];width=round(h*448/256)
            lo=min(x[1] for x in vals);hi=max(x[2] for x in vals)
            if hi-lo>width-40:continue
            left=max(0,min((lo+hi-width)//2,w-width))
            areas=[x[0] for x in vals]
            c=dict(seq=s,obj=cid,start=start,left=left,width=width,height=h,
                min_area=min(areas),median=int(np.median(areas)),frame=start+8)
            if top is None or c['median']>top['median']:top=c
        if top:choices.append(top)
    choices.sort(key=lambda a:(a['seq'],-a['median'],a['obj']))
    for i,a in enumerate(choices):a['id']=i
    write(CACHE/'candidates.json',choices)
    print(len(choices),'unique tracks',dict(collections.Counter(t['seq'] for t in choices)))

def imgpath(s,t):return CACHE/f'{s:04}_{t:06}.png'
def download(rows,full=False):
    wanted=sorted(set((c['seq'],t) for c in rows
        for t in (range(c['start'],c['start']+17) if full else [c['frame']]) if not imgpath(c['seq'],t).exists()))
    if not wanted:return
    stream=Segments()
    with zipfile.ZipFile(stream) as z:
        entries={(s,t):z.getinfo(f'training/image_02/{s:04}/{t:06}.png') for s,t in wanted}
        groups=[]
        for key in sorted(entries,key=lambda x:entries[x].header_offset):
            e=entries[key];lo=e.header_offset;hi=lo+e.compress_size+512
            if not groups or lo>groups[-1][1]+1024 or hi-groups[-1][0]>13000000:groups.append([lo,hi,[key]])
            else:groups[-1][1]=hi;groups[-1][2].append(key)
        print(len(entries),'images',len(groups),'spans',sum(hi-lo for lo,hi,_ in groups),'bytes')
        for a,b,keys in groups:
            stream.span(a,b)
            for s,t in keys:
                val=z.read(entries[s,t])
                Image.open(io.BytesIO(val)).verify()
                imgpath(s,t).write_bytes(val)
            print('received',keys[0],len(keys),flush=True)
def crop(c,img):
    left=c['left']
    return img[:,left:left+c['width']]
def preview(chosen):
    sheet=Image.new('RGB',(320*4,206*((len(chosen)+3)//4)),'white')
    d=ImageDraw.Draw(sheet)
    with zipfile.ZipFile(ARCHIVE) as z:
        names=motspng(z)
        for j,c in enumerate(chosen):
            s,t=c['seq'],c['frame']
            frame=crop(c,np.asarray(Image.open(imgpath(s,t)).convert('RGB')))
            m=crop(c,label(z,names[s,t]))==c['obj']
            photo=Image.fromarray(frame).resize((320,183),Image.Resampling.LANCZOS)
            x,y=j%4*320,j//4*206
            sheet.paste(photo,(x,y+20))
            vals=frame[m].astype(float)
            lum=vals.mean(axis=1)
            neutral=np.mean((lum>=145)&(np.ptp(vals,axis=1)<=45))
            p=int(np.percentile(lum,75))
            d.text((x+2,y+2),f"#{c['id']}   {s:02d}-{c['obj']}   p75 {p}   light {neutral:.0%}",fill='black')
            xx=np.nonzero(m)[1];mid=int((xx.min()+xx.max())*.5*320/c['width'])+x
            d.polygon([(mid-4,y+14),(mid+4,y+14),(mid,y+20)],fill='#dc145d')
    sheet.save(CACHE/'screen.png')

def materialize(rows):
    with zipfile.ZipFile(ARCHIVE) as z:
        names=motspng(z)
        for c in rows:
            s=c['seq'];dst=DATA/f"k{s:02}"
            dst.mkdir(parents=True,exist_ok=True)
            rgb=[];roi=[];provenance=[]
            for t in range(c['start'],c['start']+17):
                raw=imgpath(s,t).read_bytes()
                frame=crop(c,np.asarray(Image.open(io.BytesIO(raw)).convert('RGB')))
                m=crop(c,label(z,names[s,t]))==c['obj']
                assert frame.shape[:2]==m.shape==(c['height'],c['width']) and m.sum()>=4500
                rgb.append(np.asarray(Image.fromarray(frame).resize((448,256),Image.Resampling.LANCZOS)))
                roi.append(np.asarray(Image.fromarray(m.astype('uint8')).resize((448,256),Image.Resampling.NEAREST)))
                provenance.append(dict(frame=t,image=checksum(raw),mask=checksum(z.read(names[s,t]))))
            video=np.stack(rgb);masks=np.stack(roi).astype(bool)
            for name,arr in [('src',video),('roi',masks)]:
                f=dst/(name+'.npy')
                if f.exists(): assert np.array_equal(np.load(f),arr)
                else:np.save(f,arr,allow_pickle=False)
            write(dst/'source.json',dict(**c,frames=provenance,source=checksum(video.tobytes()),
                roi=checksum(masks.tobytes()),fraction=masks.mean(),mots=checksum(ARCHIVE.read_bytes())))
            print(dst.name,video.shape,round(masks.mean(),4))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['scan','sample','fetch','prep'])
    p.add_argument('--per-sequence',type=int,default=4)
    p.add_argument('--ids',nargs='+',type=int)
    a=p.parse_args()
    CACHE.mkdir(exist_ok=True)
    if a.action=='scan':scan()
    else:
        cand=read(CACHE/'candidates.json')
        if a.action=='sample':
            n=collections.Counter()
            which=[]
            for c in cand:
                n[c['seq']]+=1
                if n[c['seq']]<=a.per_sequence:which.append(c)
            download(which)
            preview(which)
        else:
            ids=a.ids or read(ROOT/'selection.json')['ids']
            which=[cand[i] for i in ids]
            assert len(set(c['seq'] for c in which))==len(which)
            if a.action=='fetch':download(which,True)
            materialize(which)
