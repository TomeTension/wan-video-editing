from score17 import *
from figures import label
from PIL import Image,ImageDraw
from scipy.ndimage import binary_dilation,binary_erosion
from video_io import write_video
DEST=ROOT/'visuals'
CREDIT='KITTI © Geiger, Lenz & Urtasun    ·    MOTS © Voigtlaender et al.    ·    Cropped and edited    ·    CC BY-NC-SA 3.0'
def mark(s):
    x=load(OLD/'inputs'/s/'src.npy').copy()
    ids=np.load(OLD/'inputs'/s/'labels.npy')
    for obj,col in zip(NAMES[s],[[39,255,197],[255,140,18]]):
        for i,k in enumerate(ids==obj):
            x[i][binary_dilation(k)^binary_erosion(k)]=col
    return x
def panel(tab,name,caption,arms,words):
    page=Image.new('RGB',(len(arms)*316+26,1170),'#102b3a')
    def title(x,y,v,n=16,c='white',b=False):
        label(page,x,y,v,n,c,b,'lm')
    title(22,34,caption,24,'white',True)
    title(22,73,'青色轮廓是 A，橙色是 B。下面两列数字分别为 A、B 相对直接编解码的净增红。',17,'#bbdae8')
    seq=[]
    for j,a in enumerate(arms):
        px=20+j*316
        title(px,120,words[j],18,'#95eed9' if a in ('Full','Swap') else 'white',True)
        for i,s in enumerate(SCENES):
            y=145+i*196
            if a=='input':
                x=mark(s)
                line=s+'      A #'+str(NAMES[s][0])+'     B #'+str(NAMES[s][1])
            else:
                x=rgb(s,a)
                m=tab[s,a]
                line='A %+.3f      B %+.3f'%(float(m['G_A']),float(m['G_B']))
            seq.append((px,y,x))
            title(px,y+175,line,15)
    title(20,1146,CREDIT,14,'#b6d2de')
    frames=[]
    for k in range(17):
        photo=page.copy()
        for x,y,z in seq:
            photo.paste(Image.fromarray(z[k]).resize((280,160),Image.Resampling.LANCZOS),(x,y))
        label(photo,page.width-23,35,f'{k+1:02}  /  17',18,'white',True,'rm')
        frames.append(photo)
    frames[4].save(DEST/(name+'.png'))
    write_video(DEST/(name+'.mp4'),frames,12)
def plot(tab,binding):
    im=Image.new('RGB',(1430,756),'#f6f9fb')
    fg='#18394d';mut='#476578'
    def t(x,y,v,n=18,c=fg,bold=False,a='lm'):label(im,x,y,v,n,c,bold,a)
    draw=ImageDraw.Draw(im)
    t(32,45,'R17    /    指令从 A 换到 B，改色位置跟着变了吗？',30,fg,True)
    t(32,97,'前四列为指定 A、B 时两辆车各自的净增红。正的 Binding 表示平均响应跟随指令，还需查看两个方向能否都有效。',18,mut)
    for i,name in enumerate(['片源','选 A 时的 A','选 A 时的 B','选 B 时的 A','选 B 时的 B','Binding','仅文本 Binding']):
        t(82 if i==0 else 222+(i-1)*197,151,name,17,fg,True,'mm')
    for i,s in enumerate(SCENES+['平均']):
        y=187+77*i+(8 if i==5 else 0)
        t(43,y+32,s,20,fg,True)
        vals=[]
        for k in ([s] if i!=5 else SCENES):
            q=[float(tab[k,a]['G_'+v]) for a in ('Full','Swap') for v in ('A','B')]
            vals.append(q+[float(binding[k,kind]['Binding']) for kind in ('gated','text')])
        for j,v in enumerate(np.mean(vals,axis=0)):
            x=130+j*197
            fill='#dcece7' if v>0 else '#f7e0ce'
            draw.rounded_rectangle((x,y,x+183,y+61),7,fill=fill if j>=4 else '#e6edf3')
            t(x+91,y+30,f'{v:+.4f}',21,'#176450' if j>=4 and v>0 else '#a24517' if j>=4 else fg,i==5,'mm')
    t(33,688,'Binding = ½ × [ 选 A 时的 (A − B) + 选 B 时的 (B − A) ]。所有增红量使用同一 VAE 参照。',17,mut)
    t(33,727,'配对样本是五段街景。种子 42。各行等权，B 在 k09 中途离开画面。',17,mut)
    im.save(DEST/'binding.png')
if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    tab={(r['scene'],r['arm']):r for r in rows(T/'videos.csv')}
    binding={(r['scene'],r['kind']):r for r in rows(T/'binding.csv')}
    plot(tab,binding)
    panel(tab,'requests','R17    /    同一画面，两条改色指令',
          ['input','TextA','TextB','Full','Swap'],['原视频','仅文本选 A','仅文本选 B','完整方法选 A','完整方法选 B'])
    panel(tab,'ablations','R17    /    固定选 A，拆分空间约束和强度补偿',
          ['input','A','B','C','D','Full'],['原视频','共同改色方向','只加归属图','归属图与强度补偿','归属图与残差约束','两项同时开启'])
    panel(tab,'controls','R17    /    固定选 A，交换权重和驱动信号',
          ['input','Full','Shift','Ponly','Position','Instance'],['原视频','完整方法','平移半幅','按共同能量排序','按左右位置排序','实例专属方向'])
