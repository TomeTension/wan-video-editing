"""Prepare five new clips in a separate cache. See ../round11/SOURCES.md."""
from search_pairs import R,kit,EXCLUDE
import sys,io,zipfile,shutil,numpy as np
from PIL import Image,ImageDraw
OLD=kit.ROOT/'kitti'
CACHE=R/'kitti'
def selected():
    pool=kit.read(R/'candidates.json')
    for rec in kit.read(R/'selection.json'):
        row=next(c for c in pool if c['seq']==rec['seq'] and c['start']==rec['start'] and
              sorted(rec['ab'])==[c['a'],c['b']])
        assert row['seq'] not in EXCLUDE
        yield dict(rec,height=row['height'],width=row['width'],frame=row['frame'])
def fetch():
    CACHE.mkdir(exist_ok=True)
    kit.CACHE=CACHE
    for f in OLD.glob('span_*.bin'):
        if not (CACHE/f.name).exists():shutil.copyfile(f,CACHE/f.name)
    for c in selected():
        for i in range(17):
            path=kit.imgpath(c['seq'],c['start']+i)
            if (OLD/path.name).exists() and not path.exists():shutil.copyfile(OLD/path.name,path)
    kit.download(list(selected()),full=True)
def prep():
    kit.CACHE=CACHE
    frames=[0,2,8,13,16]
    panel=Image.new('RGB',(336*len(frames),218*5),'white')
    draw=ImageDraw.Draw(panel)
    with zipfile.ZipFile(kit.ARCHIVE) as z:
        names=kit.motspng(z)
        for j,c in enumerate(selected()):
            s=c['seq']
            key=f'h{s:02}'
            dst=R/'inputs'/key
            dst.mkdir(exist_ok=True,parents=True)
            rgb=[];lab=[];provenance=[]
            for i in range(17):
                t=c['start']+i
                raw=kit.imgpath(s,t).read_bytes()
                x=kit.crop(c,np.asarray(Image.open(io.BytesIO(raw)).convert('RGB')))
                y=kit.crop(c,kit.label(z,names[s,t]))
                assert x.shape[:2]==y.shape==(c['height'],c['width'])
                rgb.append(np.asarray(Image.fromarray(x).resize((448,256),Image.Resampling.LANCZOS)))
                lab.append(np.asarray(Image.fromarray(y).resize((448,256),Image.Resampling.NEAREST)))
                provenance.append(dict(frame=t,image=kit.checksum(raw),mask=kit.checksum(z.read(names[s,t]))))
                if i in frames:
                    l=336*frames.index(i);u=218*j
                    panel.paste(Image.fromarray(x).resize((336,192),Image.Resampling.LANCZOS),(l,u+26))
                    draw.text((l+3,u+3),key+' / '+str(i),fill='black')
                    for v,n,col in zip(c['ab'],'AB',['#0582b5','#ca4c04']):
                        inds=np.nonzero(y==v)[1]
                        if not len(inds):continue
                        px=l+round(inds.mean()*336/c['width'])
                        draw.text((px-4,u+2),n,fill=col)
                        draw.polygon([(px-5,u+16),(px+5,u+16),(px,u+25)],fill=col)
            video=np.stack(rgb);labels=np.stack(lab)
            roi=labels==c['ab'][0]
            for n,v in [('src',video),('labels',labels),('roi',roi)]:
                f=dst/(n+'.npy')
                if f.exists():assert np.array_equal(np.load(f),v)
                else:np.save(f,v,allow_pickle=False)
            presence={}
            for name,obj in zip('AB',c['ab']):
                mask=labels==obj
                assert mask.mean()>.01
                presence[name]=dict(fraction=float(mask.mean()),area=mask.sum((1,2)).tolist(),
                    xs=[round(float(np.where(a)[1].mean()),2) if a.any() else None for a in mask])
            kit.write(dst/'source.json',dict(**c,frames=provenance,source=kit.checksum(video.tobytes()),
                  labels=kit.checksum(labels.tobytes()),mots=kit.checksum(kit.ARCHIVE.read_bytes()),stats=presence))
            print(key,presence)
    panel.save(R/'inputs/preview.png')
if __name__=='__main__':
    if 'fetch' in sys.argv:fetch()
    if 'prep' in sys.argv:prep()
