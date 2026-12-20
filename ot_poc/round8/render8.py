"""Render the frozen five-point curves, response examples and a local offline explorer."""
import argparse, json
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np
from signals import POC,HERE,load,rows
from figures import label
from video_io import write_video

VIS=HERE/'visuals'
COLORS={'BU':'#125b9b','BM':'#00796c','RU':'#ba5317','RM':'#992960','BG':'#727384'}
NAMES={'BU':'亮红','BM':'亮红门控','RU':'普通红','RM':'普通红门控','BG':'亮红分量对照'}
INK='#142f44'
MUTED='#506678'
LIGHT='#dbe3ea'
def curves(table,selection):
    im=Image.new('RGB',(1520,1360),'#f3f7f9')
    draw=ImageDraw.Draw(im)
    def text(x,y,s,size=17,c=INK,b=False,a='lm'):
        label(im,x,y,s,size,c,b,a)
    text(26,39,'R8     /     后段注入强度怎样改变净增红和车外色偏',31,INK,True)
    text(26,85,'横轴为后段系数与 2.8125 的比值。连线连接实测点，浅绿色区域为合格基线净增红的 ±5%。不同片源的纵轴独立。',18,MUTED)
    for i,k in enumerate(COLORS):
        x=35+i*289
        draw.line((x,129,x+35,129),fill=COLORS[k],width=5)
        text(x+46,128,k+'  '+NAMES[k],18,COLORS[k],True)
    for x,k in [(474,'车内净增红 G'),(1166,'相对源片的车外色偏 B')]:
        text(x,173,k,20,INK,True,'mm')
    for j,e in enumerate(selection):
        s=e['scene'];y=205+217*j
        sub=[r for r in table if r['scene']==s and r['arm'] in COLORS and r['phase']!='refine']
        text(19,y+53,s,18,INK,True)
        text(19,y+84,'G* %.4f'%float(e['target']),16,MUTED)
        text(19,y+117,{'anchor_failed':'基线无效','no_tuple':'四组失配','matched':'四组配平','incomplete':'生成中','W0':'重建偏弱'}[e['status']],16,'#097564' if e['status']=='matched' else '#9b4b2b')
        for field,left in [('net',236),('B',930)]:
            right=left+554
            target=float(e['target'])
            vals=[float(u[field]) for u in sub]
            if field=='net':vals.extend([target*.95,target*1.05])
            pad=max(.001,.11*(max(vals)-min(vals)))
            lo=min(vals)-pad;hi=max(vals)+pad
            X=lambda x:left+(right-left)*(x-.6)
            Y=lambda v:y+159-159*(v-lo)/(hi-lo)
            draw.rectangle((left,y,right,y+159),fill='white')
            if field=='net' and e['status'] not in ('anchor_failed','W0') and target>=.05:
                draw.rectangle((left,Y(target*1.05),right,Y(target*.95)),fill='#c0eadd')
                draw.line((left,Y(target),right,Y(target)),fill='#74a69c',width=1)
            for t in [lo,(lo+hi)/2,hi]:
                draw.line((left,Y(t),right,Y(t)),fill=LIGHT)
                text(left-8,Y(t),'%.4f'%t,15,MUTED,a='rm')
            for q in [.6,.8,1.,1.25,1.6]:
                text(X(q),y+178,str(q),15,MUTED,a='mm')
            for k in ['BG','BU','BM','RU','RM']:
                zz=sorted((u for u in sub if u['arm']==k),key=lambda v:float(v['q']))
                pp=[(X(float(u['q'])),Y(float(u[field]))) for u in zz]
                if len(pp)>=2:draw.line(pp,fill=COLORS[k],width=3)
                for x1,y1 in pp:
                    draw.ellipse((x1-5,y1-5,x1+5,y1+5),fill=COLORS[k],outline='white')
    text(24,1320,'仅展示最初五点网格。四组配平还要求彼此最大增红与最小增红之比不超过 1.05。灰色分量对照单独检查。',17,MUTED)
    im.save(VIS/'curves.png')

def explorer(table,selection,folder):
    data={'phase':folder.name,'names':NAMES,'colors':COLORS,'scenes':{}}
    for s in selection:
        scene=s['scene']
        pts=[]
        options={'target':float(s['target']),'status':s['status'],'pts':pts}
        archive=VIS/'previews'/scene
        archive.mkdir(exist_ok=True,parents=True)
        source=archive/'source.jpg'
        if not source.exists():
            im=load(POC/'round6'/'validation'/scene/'src.npy')
            Image.fromarray(im.reshape(-1,448,3)).save(source,quality=92,subsampling=0)
        for r in table:
            if r['ref']!='source' or r['scene']!=scene:continue
            other,=[z for z in table if z['scene']==scene and z['arm']==r['arm'] and z['q']==r['q'] and z['ref']=='white']
            tag=r['arm']+'_'+str(round(float(r['q'])*10000))
            strip=archive/(tag+'.jpg')
            if not strip.exists():
                y=load(POC/r['path'])
                Image.fromarray(y.reshape(-1,448,3)).save(strip,quality=92,subsampling=0)
            pt=dict(tag=tag,arm=r['arm'],q=float(r['q']),g=float(r['net']),matched=r['selected']=='True',
                success=r['success']=='True',phase=r['phase'])
            for ref,z in [('source',r),('white',other)]:
                pt[ref]={k:float(z[k]) if z[k] else None for k in 'B R positive negative signed MAE SSIM PSNR high flicker after cancel pad8'.split()}
            pts.append(pt)
        data['scenes'][scene]=options
    text=(HERE/'viewer_template.html').read_text(encoding='utf8').replace("/*INPUT*/null",json.dumps(data,separators=(',',':'),ensure_ascii=False,allow_nan=False))
    (HERE/'review.html').write_text(text,encoding='utf8')

def montage(data,selection,folder):
    refs=[r for r in data if r['ref']=='source']
    scenes=[r['scene'] for r in selection]
    title='R8     /     四组实际增红配对'
    canvas=Image.new('RGB',(1920,1216),'#102535')
    t=lambda x,y,s,z=17,c='white',b=False:label(canvas,x,y,s,z,c,b,'lm')
    t(24,34,title,30,'white',True)
    t(24,74,'浅绿行使用实际配平的成片。橙色行保留原倍率 1，不计入配对。BG 为分量范数与交叉项对照。',18,'#b9cfdf')
    groups=['source','BU','BM','RU','RM','BG']
    clips=[]
    for j,key in enumerate(groups):
        x=126+j*296
        t(x,113,{'source':'原始输入',**NAMES}[key],19,'white',True)
        for i,s in enumerate(scenes):
            y=145+i*213
            sel=selection[i]
            ok=sel['status']=='matched'
            col='#9be8d6' if ok else '#ffdda0'
            if key=='source':
                t(10,y+64,s,18,col,True)
                t(10,y+102,'配平' if ok else '未配平',16,col)
                path=POC/'round6'/'validation'/s/'src.npy'
                t(x,y+182,'目标 G %.5f'%float(sel['target']),17,col)
            else:
                q=sel[key] if ok else '1'
                bank=[r for r in refs if r['scene']==s and r['arm']==key and q and float(r['q'])==float(q)]
                if not bank:
                    t(x,y+80,'无配对或未安排',18,'#b2c7d4')
                    continue
                row,=bank
                path=POC/row['path']
                t(x,y+182,'×%g  G %.4f   B %.5f'%(float(q),float(row['net']),float(row['B'])),16,col)
            clips.append((x,y,np.load(path,mmap_mode='r')))
    frames=[]
    for i in range(17):
        im=canvas.copy()
        for x,y,video in clips:im.paste(Image.fromarray(video[i]).resize((287,164),Image.Resampling.LANCZOS),(x,y))
        label(im,1890,41,'%02d / 17'%(i+1),20,'white',True,'rm')
        frames.append(im)
    frames[8].save(VIS/(folder.name+'.png'))
    write_video(VIS/(folder.name+'.mp4'),frames,12)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--phase',default='grid',choices=['grid','refine','snapshot'])
    folder=HERE/p.parse_args().phase
    VIS.mkdir(exist_ok=True)
    t=rows(folder/'videos.csv')
    s=rows(folder/'selection.csv')
    if folder.name!='refine':curves([v for v in t if v['ref']=='source'],s)
    explorer(t,s,folder)
    if folder.name!='snapshot':montage(t,s,folder)
