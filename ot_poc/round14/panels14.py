"""Plots for the two base prompts and the crossed directions."""
from analyze14 import *
from PIL import Image,ImageDraw
from scipy.ndimage import binary_dilation,binary_erosion
from figures import label
from video_io import write_video
VIS=BASE/'visuals'
def make(partial=False):
    folders=BASE/'progress' if partial else T
    dest=VIS/'progress' if partial else VIS
    dest.mkdir(exist_ok=True,parents=True)
    sources=read(folders/'summary.json')['complete']
    vals={(v['scene'],v['arm']):v for v in rows(folders/'videos.csv')}
    shots=[]
    page=Image.new('RGB',(1920,216*len(sources)+166),'#0e2836')
    def t(x,y,st,n=18,c='white',bold=False):label(page,x,y,st,n,c,bold,'lm')
    t(27,37,'R14     /     白车重建用词 × 编辑方向用词     ·     O 原描述，N 删去树林     ·     种子 42',26,'white',True)
    for j,cap in enumerate(['输入与目标','OO   原白车，原方向','ON   原白车，短方向','NO   短白车，原方向','NN   短白车，短方向']):
        x=24+j*376
        t(x,91,cap,19,'#a9e6dd' if j in (2,3) else 'white',True)
        for i,s in enumerate(sources):
            y=121+i*216
            if j==0:
                m=arr(s,'roi');rgb=arr(s,'src').copy()
                for k,z in enumerate(m):rgb[k,binary_dilation(z)^binary_erosion(z)]=[0,240,173]
                text=s+'    输入轮廓仅作标记'
            else:
                a=ORDER[j-1]
                rgb=load(file(s,a))
                q=vals[s,a]
                text='R %+.3f   G %+.3f   B %.3f'%(float(q['R']),float(q['G']),float(q['B']))
            shots.append((x+10,y,rgb))
            t(x+10,y+193,text,16)
    t(25,page.height-23,'KITTI © Geiger, Lenz & Urtasun    ·    MOTS © Voigtlaender et al.    ·    Cropped and edited    ·    CC BY-NC-SA 3.0',15,'#a9c6d4')
    frames=[]
    for k in range(17):
        photo=page.copy()
        for x,y,v in shots:photo.paste(Image.fromarray(v[k]).resize((315,180),Image.Resampling.LANCZOS),(x,y))
        label(photo,1890,38,f'{k+1:02}  /  17',19,'white',True,'rm')
        frames.append(photo)
    frames[8].save(dest/'cross.png')
    write_video(dest/'cross.mp4',frames,12)
    im=Image.new('RGB',(1440,390+len(sources)*82),'#f3f7fa')
    d=ImageDraw.Draw(im)
    fg='#143348';mut='#516977'
    def say(x,y,v,n=17,c=fg,b=False,anchor='lm'):
        label(im,x,y,v,n,c,b,anchor)
    say(32,44,'R14     /     改变白车参照和改色方向后，车内净增红怎样变化',30,fg,True)
    say(32,94,'第一位为白车 CFG，第二位为亮红与白车的差分方向。O 使用原句，N 同时删去差分两端或白车参照里的树林描述。',18,mut)
    for j,(head,caption) in enumerate(zip(['OO','ON','NO','NN'],['两侧原句','只改方向','只改白车','两侧短句'])):
        x=213+299*j
        say(x+139,150,head+'    '+caption,20,fg,True,'mm')
        d.line((x,174,x+277,174),fill='#a8b8c6',width=2)
    for i,s in enumerate(sources+['平均']):
        y=191+i*82
        say(33,y+34,s,19,fg,True)
        for j,a in enumerate(ORDER):
            x=213+j*299
            g=float(vals[s,a]['G']) if i<len(sources) else np.mean([float(vals[r,a]['G']) for r in sources])
            color='#176657' if g>=0 else '#a24618'
            d.rounded_rectangle((x,y,x+277,y+67),radius=7,fill=('#dbebe6' if g>=0 else '#f7e1d6'))
            say(x+138,y+34,f'{g:+.4f}',22,color,True,'mm')
    say(32,im.height-73,'颜色按变化方向区分。G 是相对各自白车重建的红度差，正值也可能未达到编辑强度或重建门槛。',18,mut)
    say(32,im.height-34,'七段输入来自不同街景序列，同一噪声种子。配套报告同时列出相对源片的变化和两种文字条件的交互。',17,mut)
    im.save(dest/'effects.png')
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--partial',action='store_true')
    make(cli.parse_args().partial)
