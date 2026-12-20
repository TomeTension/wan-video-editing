"""Lossless arrays are scored before composing review panels."""
from score16 import *
from PIL import Image,ImageDraw
from figures import label
from video_io import write_video
VIS=ROOT/'visuals'
CREDIT='KITTI © Geiger, Lenz & Urtasun    ·    MOTS © Voigtlaender et al.    ·    Cropped and edited    ·    CC BY-NC-SA 3.0'
PRIMARY=['source','BU','Direct','Residual','ResidualM']
CTL=['source','BU','EulerBU','Plain','Residual','Dual']
RECON=['source','W0','VAE','E0','Plain0']
NAMES={'source':'输入与指定车辆','BU':'BU  原方向','Direct':'Direct  直接亮红','Residual':'Residual  锚定',
       'ResidualM':'ResidualM  锚定加原图','W0':'W0  原重建','VAE':'VAE  编解码','E0':'E0  纯欧拉重建',
       'Plain0':'Plain0  无 CFG 重建','EulerBU':'EulerBU  欧拉基线','Plain':'Plain  无 CFG',
       'Dual':'Dual  双侧 CFG 锚定','BM':'BM  原门控'}
def marked(s):
    p=OLD/'inputs'/s
    rgb=load(p/'src.npy').copy()
    fg=np.load(p/'roi.npy')
    other=(np.load(p/'labels.npy')//1000==1)&~fg
    for j in range(17):
        for m,c in [(other[j],[255,151,44]),(fg[j],[25,253,203])]:
            rgb[j][ndi.binary_dilation(m)^ndi.binary_erosion(m)]=c
    return rgb

def render(tab,seed,arms,tag,title,dest):
    scores={(r['scene'],r['arm']):r for r in tab if r['seed']==str(seed)}
    scenes=[s for s in SOURCES if all((s,a) in scores for a in arms[1:])]
    if not scenes:return
    cell=316
    page=Image.new('RGB',(cell*len(arms)+32,206*len(scenes)+148),'#0c2737')
    def t(x,y,v,n=17,c='white',bold=False):label(page,x,y,v,n,c,bold,'lm')
    t(23,33,f'R16    /    {title}    ·    种子 {seed}',24,'white',True)
    frames=[]
    for j,a in enumerate(arms):
        left=20+j*cell
        t(left,84,NAMES[a],18,'#a8e1d8' if a in ['VAE','ResidualM','Residual','Dual'] else '#ffffff',True)
        for i,s in enumerate(scenes):
            y=106+i*206
            if a=='source':
                z=marked(s)
                text=s+'     青色为目标，橙色为其他车'
            else:
                z=arr(s,seed,a)
                rec=scores[s,a]
                text='R %+.3f   G %+.3f    %.1f dB'%(float(rec['R']),float(rec['G']),float(rec['PSNR']))
            frames.append((left,y,z))
            t(left,y+182,text,15)
    t(23,page.height-24,CREDIT,14,'#c3d8de')
    output=[]
    for j in range(17):
        img=page.copy()
        label(img,page.width-24,34,f'{j+1:02}  /  17',18,'white',True,'rm')
        for x,y,z in frames:
            img.paste(Image.fromarray(z[j]).resize((294,168),Image.Resampling.LANCZOS),(x,y))
        output.append(img)
    output[8].save(dest/(tag+'.png'))
    write_video(dest/(tag+'.mp4'),output,12)

def plot(table,dest):
    arms=['BU','BM','Direct','Residual','ResidualM']
    page=Image.new('RGB',(1510,915),'#f5f8fa')
    draw=ImageDraw.Draw(page)
    fg='#133247';sub='#466477'
    def t(x,y,v,n=18,c=fg,b=False,anchor='lm'):label(page,x,y,v,n,c,b,anchor)
    t(34,46,'R16    /    改对车，也要保留背景',31,fg,True)
    t(34,98,'每格依次为联合成功次数、相对源片增红 R 和车外 PSNR。绿色表示至少一个种子达标，灰色为全未通过。',19,sub)
    for j,a in enumerate(arms):
        left=145+269*j
        t(left+124,154,NAMES[a],18,fg,True,'mm')
        for i,s in enumerate(SOURCES+['总体']):
            group=[r for r in table if r['arm']==a and (i==7 or r['scene']==s)]
            y=186+i*78+(9 if i==7 else 0)
            if j==0:t(35,y+32,s,20,fg,True)
            if not group:continue
            n=sum(v['joint']=='True' for v in group)
            m=lambda k:np.mean([float(v[k]) for v in group])
            draw.rounded_rectangle((left,y,left+250,y+64),7,'#d9f0e9' if n else '#e5ebef')
            t(left+16,y+32,f'{n}/{len(group)}',20,'#116652' if n else sub,True)
            t(left+87,y+32,f"{m('R'):+.3f}",17,fg,i==7)
            t(left+166,y+32,f"{m('PSNR'):.1f} dB",16,fg,i==7)
    t(34,849,'要求 R > 0、相对配套零编辑的 G ≥ 0.05、成片车外 PSNR ≥ 15 dB，且 G 比每辆主要邻车至少高 0.02。',17,sub)
    t(34,886,'三种子共享七段输入。Direct 的增红剂量较高，各列均为固定参数全量结果。',17,sub)
    page.save(dest/'effects.png')

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--partial',action='store_true')
    a=cli.parse_args()
    path=ROOT/'progress' if a.partial else T
    folder=path/'visuals' if a.partial else VIS
    folder.mkdir(exist_ok=True,parents=True)
    table=rows(path/'videos.csv')
    plot(table,folder)
    for k in SEEDS:render(table,k,PRIMARY,'seed'+str(k),'原方向、直接改色与两种锚定',folder)
    render(table,42,CTL,'controls','求解器与引导对照',folder)
    render(table,42,RECON,'references','不加编辑时的重建',folder)
