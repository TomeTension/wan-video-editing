"""R9 static and moving comparison from lossless arrays. Primary dose only."""
from assess9 import *
from PIL import Image,ImageDraw
from figures import label
from video_io import write_video

VIS=BASE/'visuals'
INK='#16334b';COOL='#0a6357';WARM='#ad4515';GRAY='#53697d'
def render():
    VIS.mkdir(exist_ok=True)
    data=rows(T/'pairs.csv',ref='source')
    vids=rows(T/'videos.csv',ref='source')
    def pick(s,h,a):
        z,=[x for x in data if x['scene']==s and x['h']==h and x['a']==a and x['ctrl']==('RU' if a in ('RM','RX') else 'BU') and float(x['q'])==1]
        return z
    im=Image.new('RGB',(1490,858),'#f3f7fa')
    d=ImageDraw.Draw(im)
    def text(x,y,txt,n=18,c=INK,bold=False,anchor='lm'):
        label(im,x,y,txt,n,c,bold,anchor)
    text(30,39,'R9     /     改变早段历史、后段用词或门控分量',31,INK,True)
    text(30,87,'格内为相对于各自无门控组的车外色偏 B 变化。负值更好。浅灰格未通过增红配对，不能作等强比较。',19,GRAY)
    specs=[('B','BM'),('B','RM'),('R','BM'),('R','RM'),('W','BM'),('W','RM'),('B','C'),('B','H')]
    for j,group in enumerate(('早段亮红','早段普通红','早段只重建白车','早段亮红，分量门控')):
        x=202+j*312
        text(x+150,151,group,21,INK,True,'mm')
        d.line((x,172,x+298,172),fill='#9eb2c3',width=2)
    for j,(h,a) in enumerate(specs):
        x=202+j*156
        text(x+71,202,dict(BM='亮红后段',RM='普通红后段',C='仅普通红 c',H='仅差分 h')[a],17,GRAY,False,'mm')
        for i,s in enumerate(SCENES):
            y=228+i*118
            if j==0:text(27,y+52,s,20,INK,True)
            z=pick(s,h,a)
            ok=z['matched']=='True';delta=float(z['B_rel'])
            d.rounded_rectangle((x,y,x+143,y+102),radius=10,fill=('#d6eee7' if delta<0 else '#ffe2d1') if ok else '#e4eaf0')
            text(x+71,y+36,f'{delta:+.2%}',22,(COOL if delta<0 else WARM) if ok else GRAY,True,'mm')
            ga,gb=float(z['Ga']),float(z['Gb'])
            text(x+71,y+73,'ΔG %+.3f'%(ga-gb),15,GRAY,False,'mm')
    text(30,736,'每行用同一触发步和亮红路径的门控图，倍率为 1。前三组按后段词比较 BM 对 BU、RM 对 RU。末组均以 BU 为参考。',18,INK)
    text(30,779,'G 为相对白车重建的车内净增红。若重建合格、两侧均增红且 G 至少 0.05，增红比例偏差不超过 5% 时着色。',17,GRAY)
    text(30,818,'参考图像为源片。每个场景仅一个噪声种子，颜色显示配对和变化方向，不代表统计显著性。',17,GRAY)
    im.save(VIS/'history.png')
    canvas=Image.new('RGB',(1936,1096),'#102634')
    cols=[('source','原始输入'),('BU','亮红基线'),('BM','全部门控'),('C','仅普通红 c'),('H','仅差分 h'),('RU','后段普通红')]
    label(canvas,28,41,'R9     /     早段亮红，后段固定倍率     ·     种子 42',28,'white',True,'lm')
    bank=[]
    for j,(a,name) in enumerate(cols):
        x=26+j*316
        label(canvas,x,99,(a+'   ' if j else '')+name,19,'#b3e8df' if a=='H' else '#deedf6',True,'lm')
        for i,s in enumerate(SCENES):
            y=131+i*240
            if j==0:clip=load(OLD/s/'src.npy');v=s
            else:
                clip=load(file(s,'B',a,1))
                u,=[z for z in vids if z['h']=='B' and z['arm']==a and z['scene']==s and float(z['q'])==1]
                v='G %.3f     B %.4f'%(float(u['G']),float(u['B']))
            bank.append((x,y,clip))
            label(canvas,x,y+201,v,18,'#e0e7ec',False,'lm')
    frames=[]
    for i in range(17):
        im=canvas.copy()
        for x,y,clip in bank:im.paste(Image.fromarray(clip[i]).resize((308,176),Image.Resampling.LANCZOS),(x,y))
        label(im,1905,42,f'{i+1:02} / 17',20,'white',True,'rm')
        frames.append(im)
    frames[8].save(VIS/'components.png')
    write_video(VIS/'components.mp4',frames,12)
if __name__=='__main__':render()
