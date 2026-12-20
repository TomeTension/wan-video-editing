"""Scan unused KITTI MOTS sequences. Choose pairs without observing any edited output."""
from pathlib import Path
import sys,itertools,collections,zipfile
import numpy as np
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'round11'))
import public as kit
EXCLUDE={0,9,11,15,18,19,20}
def find():
    tracks=collections.defaultdict(lambda:collections.defaultdict(dict))
    with zipfile.ZipFile(kit.ARCHIVE) as z:
        for (seq,t),name in sorted(kit.motspng(z).items()):
            if seq in EXCLUDE:continue
            a=kit.label(z,name)
            h,w=a.shape
            yy,xx=np.where((a>=1000)&(a<2000))
            if len(xx)<900:continue
            obj=a[yy,xx]
            for i in np.flatnonzero(np.bincount(obj)>=900):
                x=xx[obj==i]
                tracks[seq][int(i)][t]=[len(x),int(x.min()),int(x.max()),float(x.mean()),h,w]
    entries=[]
    for seq,dicts in sorted(tracks.items()):
        for (a,x),(b,y) in itertools.combinations(sorted(dicts.items()),2):
            common=x.keys()&y.keys()
            if len(common)<12:continue
            for start in sorted(common):
                ts=[i for i in range(start,start+17) if i in common]
                if len(ts)<12 or ts[-1]!=start+16:continue
                h,w=x[start][-2:]
                width=round(h*448/256)
                allvals=[track[t] for track in (x,y) for t in range(start,start+17) if t in track]
                l=min(v[1] for v in allvals)
                r=max(v[2] for v in allvals)
                if r-l>=width-6:continue
                areas=[sum(track[i][0] for i in ts)/(17*h*width) for track in (x,y)]
                if min(areas)<.007:continue
                gap=[x[t][3]-y[t][3] for t in ts]
                cross=min(gap)<-5 and max(gap)>5
                if abs(gap[0])<10:continue
                minleft=max(0,r+3-width);maxleft=min(w-width,l-3)
                if minleft>maxleft:continue
                mid=(l+r-width)//2
                left=max(minleft,min(maxleft,mid))
                places=[v[3] for v in allvals]
                ls=[minleft,maxleft]
                def same(i):
                    return max(i+width*.5-max(places),min(places)-(i+width*.5))
                sameleft=max(ls,key=same)
                p=dict(seq=seq,a=a,b=b,start=start,frame=start+8,left=left,width=width,height=h,
                    L=sameleft,same=int(same(sameleft)),fraction=areas,co=len(ts),cross=cross,
                    gap=[round(gap[0]),round(gap[-1])],balance=round(max(areas)/min(areas),2))
                entries.append(p)
    kit.write(R/'candidates.json',entries)
    for seq in sorted(tracks):
        group=[e for e in entries if e['seq']==seq]
        if not group:print(seq,'none');continue
        print(seq,len(group),end=' ')
        for nm,flt in [('pair',lambda e:True),('same',lambda e:e['same']>=15),('cross',lambda e:e['cross']),
                       ('occl',lambda e:e['co']<=15),('scale',lambda e:e['balance']>=3)]:
            pool=[e for e in group if flt(e)]
            if not pool:continue
            top=max(pool,key=lambda e:min(e['fraction']))
            print(nm,top['start'],[round(100*v,1) for v in top['fraction']],end=' ')
        print()
if __name__=='__main__':find()
