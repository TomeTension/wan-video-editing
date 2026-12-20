"""Diagnostic matrices and a replayable six-column comparison. Research only."""
from analyze13 import *
from PIL import Image,ImageDraw
from figures import label
from video_io import write_video
from scipy.ndimage import binary_erosion,binary_dilation
VIS=ROOT/'visuals'
INK='#17364d';MUT='#546b7b'
def make():
    VIS.mkdir(exist_ok=True)
    rows1=rows(REPORT/'videos.csv')
    by={(v['scene'],int(v['seed']),v['arm']):v for v in rows1}
    im=Image.new('RGB',(1480,989),'#f4f7fa')
    d=ImageDraw.Draw(im)
    text=lambda x,y,t,sz=18,c=INK,b=False,al='lm':label(im,x,y,t,sz,c,b,al)
    text(35,39,'R13     /     每个场景的三次尝试，有几次完成目标改色',29,INK,True)
    text(35,84,'每格显示有效次数及三种子的平均车内净增红 G。次数要求车身增红、G 至少 0.05 且白车重建车外 PSNR 至少 15 dB。',18,MUT)
    cols=['BU','BM','M4','NU','NM','TK','T0']
    for a,b,cap in [(0,2,'原提示词'),(3,4,'删除树林描述'),(5,6,'离线真值干预')]:
        f=185+180*a;g=185+180*(b+1)-13
        text((f+g)/2,143,cap,21,INK if a<5 else '#8f5019',True,'mm')
        d.line((f,165,g,165),fill='#a2b7c5' if a<5 else '#d7a477',width=2)
    for j,(a,name) in enumerate(zip(cols,['基线','早期图','固定第 4 步','基线','早期图','从 k 起','从 0 起'])):
        x=185+180*j
        text(x+83,192,a+'   '+name,17,INK,False,'mm')
        for i,s in enumerate(PLAN['sources']):
            y=220+i*94
            if not j:text(35,y+40,s,21,INK,True)
            values=[by[s,k,a] for k in PLAN['seeds']]
            g=np.mean([float(v['G']) for v in values]);n=sum(v['success']=='True' for v in values)
            bg=(['#e6ebf0','#d2e7ee','#a9dbd5','#7ec7b9'] if j<5 else ['#ede9e3','#f8e2c8','#f9d6ae','#efbe85'])[n]
            d.rounded_rectangle((x,y,x+167,y+80),radius=9,fill=bg)
            text(x+83,y+25,f'{n} / 3',21,INK,True,'mm')
            text(x+83,y+57,'G %+.3f'%g,16,INK,False,'mm')
    text(35,908,'每组的 G 均相对同提示词白车重建计算。未通过的样本也计入平均 G。有效次数没有排除其他车辆同时被改红的样本。',17,MUT)
    text(35,950,'右侧两列只用于诊断，直接使用目标车标注并改变了编辑强度。具体误改和目标选择性见报告。',17,MUT)
    im.save(VIS/'effect.png')
    for k in PLAN['seeds']:
        page=Image.new('RGB',(1920,1740),'#0c2332')
        def t(x,y,v,sz=17,c='white',b=False):label(page,x,y,v,sz,c,b,'lm')
        t(26,39,f'R13     /     种子 {k}     ·     指定车辆与邻车增红     ·     最后两列使用真实轮廓',27,'white',True)
        captions=['指定目标及邻车','BU   原始基线','BM   原始门控','NM   短提示门控','TK   真值自 k 步','T0   真值自第 0 步']
        for j,h in enumerate(captions):t(26+313*j,91,h,19,'#ffd4a0' if j>=4 else '#d7f4fa',True)
        clips=[]
        for i,s in enumerate(PLAN['sources']):
            m,o,_=region_masks(s)
            y=123+i*225
            rgb=arr(s,'src').copy()
            for mask,col in [(o,[248,164,18]),(m,[13,255,193])]:
                for h,f in enumerate(mask):rgb[h,binary_dilation(f)^binary_erosion(f)]=col
            clips.append((26,y,rgb));t(26,y+193,s+'     绿为目标，橙为其他车')
            for j,a in enumerate(['BU','BM','NM','TK','T0'],1):
                x=26+j*313
                clips.append((x,y,load(filename(s,k,a))))
                u=by[s,k,a]
                tg=float(u['G']);bg=('%+.3f'%float(u['other_G'])) if u['multiple']=='True' else '—'
                t(x,y+193,f'目标 {tg:+.3f}    其他 {bg}',16)
        t(26,1716,'KITTI © Geiger, Lenz & Urtasun   ·   MOTS © Voigtlaender et al.   ·   Crops, annotations and edited outputs   ·   CC BY-NC-SA 3.0',15,'#c5d6df')
        frames=[]
        for h in range(17):
            im=page.copy()
            for x,y,frameset in clips:im.paste(Image.fromarray(frameset[h]).resize((301,172),Image.Resampling.LANCZOS),(x,y))
            label(im,1893,39,f'{h+1:02} / 17',19,'white',True,'rm')
            frames.append(im)
        frames[8].save(VIS/f'seed{k}.png')
        write_video(VIS/f'seed{k}.mp4',frames,12)
        print('done',k)
if __name__=='__main__':make()
