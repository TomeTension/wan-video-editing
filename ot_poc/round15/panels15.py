from score15 import *
from signals import rows
from figures import label, colors, HEAT
from PIL import Image,ImageDraw
from scipy.ndimage import binary_erosion,binary_dilation
VIS=ROOT/'visuals'

def panels():
    VIS.mkdir(exist_ok=True)
    data=rows(T/'selectivity.csv')
    def val(mode,s,w,mp='M'):
        return next(float(r['auc']) for r in data if (r['pool'],r['scene'],r['mode'],r['requested'],r['map'])==('pair',s,mode,w,mp))
    fig=Image.new('RGB',(1440,738),'#f3f7fa')
    draw=ImageDraw.Draw(fig)
    fg='#153347';sub='#466477'
    def t(x,y,v,n=19,c=fg,b=False,a='lm'):label(fig,x,y,v,n,c,b,a)
    t(34,44,'R15    /    只看两辆车的像素，哪种分数能认出被指定的车？',29,fg,True)
    t(34,94,'AUROC 越高越好。0.5 对应随机排序。每行是一段视频，五个时刻按可见像素汇总。',19,sub)
    cols=[('main','A','legacy','原空间图 A'),('main','A','energy','同状态能量 A'),('main','A','M','归属图 A'),
          ('reverse','B','M','改写后找 B'),('mirror','A','M','镜像后找 A'),('balanced','A','M','颜色词配平 A'),('main','A','position','仅按左右找 A')]
    for j,(m,w,mp,name) in enumerate(cols):
        x=131+184*j
        t(x+84,151,name,18,fg,True,'mm')
        vals=[val(m,s,w,mp) for s in MULTI]
        for i,(s,v) in enumerate(zip(MULTI+['平均'],vals+[np.mean(vals)])):
            y=186+73*i
            if i==5:y+=12
            if not j:t(35,y+30,s,20,fg,True)
            color='#ad4b18' if v<.5 else '#116957'
            draw.rounded_rectangle((x,y,x+167,y+58),7,'#fae2d5' if v<.5 else '#dbeee9')
            t(x+83,y+28,f'{v:.3f}',22,color,i==5,'mm')
    t(34,667,'橙色低于 0.5。左右对照只按文字方位给横坐标排序，未识别车身。镜像组将画面、噪声和方位词一起翻转。',17,sub)
    t(34,705,'同一视频的各列共享种子 42。改写后找 B 使用全新条件预测。全体邻车、边界样本和逐车结果见报告。',17,sub)
    fig.save(VIS/'auc.png')
    canvas=Image.new('RGB',(1584,1262),'#102b39')
    def text(x,y,v,n=17,c='white',b=False):label(canvas,x,y,v,n,c,b,'lm')
    text(24,37,'R15    /    两车归属图与输入标注    ·    视频第 0 帧，种子 42',26,'white',True)
    text(24,82,'青色轮廓为 A，橙色为 B。分数图全画面使用同一 0–1 色阶，亮黄权重最高。轮廓只在计算完成后叠加。',18,'#c0dae4')
    for j,h in enumerate(['原画面','原空间图','归属 A','同组归属 B','改写后找 B']):
        text(24+310*j,131,h,18,'white',True)
    for i,s in enumerate(MULTI):
        lab=np.load(R11/'inputs'/s/'labels.npy')[0]
        im=np.load(R11/'inputs'/s/'src.npy')[0]
        with np.load(T/'maps'/f'main_{s}.npz') as base,np.load(T/'maps'/f'reverse_{s}.npz') as swap:
            items=[im]+[colors(u[0].repeat(8,0).repeat(8,1),HEAT) for u in (base['legacy'],base['MA'],base['MB'],swap['MB'])]
        for j,raw in enumerate(items):
            for idx,col in zip(IDS[s],[[28,255,209],[255,149,35]]):
                k=lab==idx
                raw[binary_dilation(k)^binary_erosion(k)]=col
            canvas.paste(Image.fromarray(raw).resize((296,169),Image.Resampling.LANCZOS),(24+310*j,155+213*i))
        text(24,345+213*i,s+'     A #'+str(IDS[s][0])+'    B #'+str(IDS[s][1]),16,'#caedf4')
    text(24,1233,'KITTI © Geiger, Lenz & Urtasun    ·    MOTS © Voigtlaender et al.    ·    Cropped and annotated    ·    CC BY-NC-SA 3.0',15,'#c0dae4')
    canvas.save(VIS/'maps.png')
if __name__=='__main__':panels()
