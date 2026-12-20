"""Per-source/seed audit grids and comparison reels. Read the final measurements."""
from assess import *
from PIL import Image,ImageDraw
from figures import label
from video_io import write_video
INK='#18364a'
MUT='#526f81'
def draw(root):
    r=read(root/'design.json');n=r['round'];seeds=r['seeds'];sources=r['sources']
    dest=root/'visuals';dest.mkdir(exist_ok=True)
    pairs=rows(root/'report/pairs.csv',ref='source')
    vid=rows(root/'report/videos.csv',ref='source')
    pair={(a['scene'],int(a['seed']),a['a'],a['ctrl']):a for a in pairs}
    v={(a['scene'],int(a['seed']),a['arm']):a for a in vid}
    cols=[('BM','BU'),('H','BU'),('H','BM')]
    width=1696;block=485;step=block/len(seeds)
    im=Image.new('RGB',(width,338+len(sources)*109),'#f5f8fb')
    def t(x,y,st,sz=18,c=INK,b=False,m='lm'):label(im,x,y,st,sz,c,b,m)
    d=ImageDraw.Draw(im)
    t(36,41,f'R{n}     /     '+('同一片源换四个种子，门控效果会重复吗' if n==10 else '七段新实拍，哪几组能完成指定车辆的改色'),31,INK,True)
    t(36,90,'每格是相对各自对照的车外色偏变化。绿色为改善，橙色为恶化，灰色表示未通过净增红配对。每列一个独立生成种子。',19,MUT)
    for j,(a,b) in enumerate(cols):
        x=204+block*j
        t(x+block/2-8,142,['全门控 BM 对基线 BU','差分门控 H 对基线 BU','差分门控 H 对全门控 BM'][j],20,INK,True,'mm')
        d.line((x,168,x+block-17,168),fill='#b4c4d1',width=2)
        for k,seed in enumerate(seeds):
            cx=x+step*k
            t(cx+step/2-10,193,f'种子 {seed}',17,MUT,False,'mm')
            for i,s in enumerate(sources):
                y=219+i*109
                if j==0 and k==0:
                    t(31,y+29,s,20,INK,True)
                    count=sum(v[s,u,'BU']['success']=='True' for u in seeds)
                    t(31,y+65,f'基线有效 {count}/{len(seeds)}',16,MUT)
                z=pair[s,seed,a,b];db=float(z['B_rel'])
                ok=z['matched']=='True'
                bg=('#d9f0e9' if db<0 else '#ffe0ce') if ok else '#e6ebf0'
                fg=('#006f5c' if db<0 else '#a23e0e') if ok else MUT
                d.rounded_rectangle((cx,y,cx+step-14,y+91),radius=9,fill=bg)
                t(cx+step/2-7,y+29,f'{db:+.1%}',20,fg,True,'mm')
                why={'matched':'已配平','strength_gap':'强度差','weak_W0':'重建弱','weak_control':'对照弱','weak_variant':'实验组弱'}[z['reason']]
                if not z['event']:why='未触发'
                t(cx+step/2-7,y+64,why,15,MUT,False,'mm')
    y=219+len(sources)*109
    t(31,y+27,'基线有效要求 W0 车外 PSNR 至少 15 dB、车内相对源片增红且净增红 G 至少 0.05。配平还要求两组 G 比例偏差不超过 5%。',18,INK)
    t(31,y+72,'灰格保留固定倍率结果。解读时先对每个片源的合格种子取均值，再在片源间等权汇总。',17,MUT)
    im.save(dest/'effects.png')
    for seed in seeds:
        width=1912;height=132+224*len(sources)
        page=Image.new('RGB',(width,height),'#102735')
        def put(x,y,st,sz=18,c='#edf6fb',b=False):label(page,x,y,st,sz,c,b,'lm')
        put(24,39,f'R{n}    /    种子 {seed}     ·     G 为车内净增红，B 为车外绝对红度误差',27,'white',True)
        pages=[]
        for j,(arm,head) in enumerate(zip(['src','W0','BU','BM','H','RU'],['原始输入','W0   白车重建','BU   亮红基线','BM   全门控','H   差分门控','RU   后段普通红'])):
            x=22+313*j;put(x,91,head,20,'#a2e7cf' if arm=='H' else 'white',True)
            for i,s in enumerate(sources):
                y=122+224*i
                rec=v[s,seed,'BU' if j==0 else arm]
                base=source(root,s) if j==0 else result(root,s,seed)
                video=load(base/(arm+'.npy'))
                pages.append((video,x,y))
                caption=f"{s}     k = {rec['event'] or '—'}" if j==0 else "G %.3f    B %.4f"%(float(rec['G']),float(rec['B']))
                put(x,y+193,caption,17)
        whole=[]
        for i in range(17):
            frame=page.copy()
            for video,x,y in pages:frame.paste(Image.fromarray(video[i]).resize((301,172),Image.Resampling.LANCZOS),(x,y))
            label(frame,width-32,39,f'{i+1:02} / 17',19,'white',True,'rm')
            if i==8:frame.save(dest/f'seed{seed}.png')
            whole.append(frame)
        write_video(dest/f'seed{seed}.mp4',whole,12)
        print('rendered',seed,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--study',type=int,choices=[10,11],default=10)
    draw(HERE.parent/f'round{p.parse_args().study}')
