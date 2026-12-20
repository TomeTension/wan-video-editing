"""Request panels, paired success charts and numeric response diagnostics for the report."""
from score18 import *
from figures import label
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion,binary_dilation
from video_io import write_video
DEST=R/'visuals'
CREDIT='KITTI © Geiger, Lenz & Urtasun    ·    MOTS © Voigtlaender et al.    ·    Cropped and edited    ·    CC BY-NC-SA 3.0'
FG='#13324b';SUB='#456178';SEA='#117565';RUST='#ab451e';BG='#f4f7f8'
WORDS={'B0':'直接文字','B1':'原空间图','B2':'方位抑制','B3':'反事实抑制','B4':'方位重分配','B5':'反事实重分配',
       'B6':'错位重分配','C1':'2 倍对比','C2':'4 倍对比','C3':'2 倍等范数','C4':'4 倍等范数'}
def mark(s):
    x=load(folder(s)/'src.npy').copy()
    ids=np.load(folder(s)/'labels.npy')
    for obj,col in zip(NAME[s],[[39,255,197],[255,140,18]]):
        for i,q in enumerate(ids==obj):
            x[i][binary_dilation(q)^binary_erosion(q)]=col
    return x
def showcase(scenes,arms,cat,filename,caption,snapshot=4):
    w=280;dx=298;dy=207
    n=1+len(arms)*2
    height=196+dy*len(scenes)
    sheet=Image.new('RGB',(dx*n+18,height+height%2),'#112a40')
    def t(x,y,v,n=16,c='white',b=False):label(sheet,x,y,v,n,c,b,'lm')
    t(20,32,'R18    /    '+caption,25,'white',True)
    t(20,71,'青色轮廓表示 A，橙色表示 B。数字依次为 A 和 B 相对同一重建的净增红，绿色文字表示该条请求联合成功。',17,'#c4dce7')
    rows_by={(x['scene'],x['arm']):x for x in rows(T/cat/'videos.csv')}
    columns=['input']+[k+r for k in arms for r in 'AB']
    tracks=[]
    for j,a in enumerate(columns):
        x=18+j*dx
        if not j:title='原片与评估轮廓'
        else:title=a[:-1]+'  '+WORDS[a[:-1]]+'    ·    选 '+a[-1]
        t(x,116,title,18,'white' if j==0 else '#90e9cf' if a[-1]=='A' else '#ffcf8e',True)
        for i,s in enumerate(scenes):
            y=142+i*dy
            if j==0:
                v=mark(s);line=f'{s}      A #{NAME[s][0]}    B #{NAME[s][1]}'
                c='#c9ddea'
            else:
                v=rgb(s,a);meta=rows_by[s,a]
                line='A %+.3f      B %+.3f'%(float(meta['G_A']),float(meta['G_B']))
                c='#88f8c4' if meta['joint']=='True' else '#eaeef3'
                if meta['joint']=='True':line+='   通过'
            t(x,y+179,line,16,c)
            tracks.append((x,y,v))
    t(18,sheet.height-23,CREDIT,14,'#b8cfe1')
    panels=[]
    for i in range(17):
        board=sheet.copy()
        label(board,board.width-23,32,f'{i+1:02d}  /  17',18,'white',True,'rm')
        for x,y,v in tracks:
            board.paste(Image.fromarray(v[i]).resize((280,160),Image.Resampling.LANCZOS),(x,y))
        panels.append(board)
    panels[snapshot].save(DEST/(filename+'.png'))
    write_video(DEST/(filename+'.mp4'),panels,12)
def overview():
    canvas=Image.new('RGB',(1630,1250),BG)
    draw=ImageDraw.Draw(canvas)
    def t(x,y,v,n=19,col=FG,b=False,a='lm'):label(canvas,x,y,v,n,col,b,a)
    t(38,47,'R18    /    指令切换与双向改色',34,FG,True)
    t(38,99,'每行是 5 段视频的等权平均或计数。双向成功要求同段的两个请求都通过增红、邻车领先量和背景保真门槛。',21,SUB)
    headings=['方法','K','平均 |U|','最弱领先','较弱增红','邻车偏色','PSNR','单向通过','双向通过']
    xs=[40,420,567,717,879,1040,1186,1345,1512]
    for name,title,top in [('development','原五段   /   各方法使用同一批源片和提示词',162),('holdout','新五段   /   沿用原五段选定的方案',875)]:
        t(39,top,title,23,SEA,True)
        for j,h in enumerate(headings):t(xs[j],top+48,h,18,SUB,True,'mm' if j else 'lm')
        for i,row in enumerate(rows(T/name/'totals.csv')):
            y=top+96+51*i
            k=row['mode']
            draw.rounded_rectangle((26,y-23,1604,y+23),6,fill='#e2ebf1' if k=='B0' else 'white')
            t(40,y,k+'     '+WORDS[k],20,FG,True)
            for j,f in enumerate(('K','absU','WorstBinding','Gmin','foil_abs_G','PSNR','joint','both'),1):
                x=float(row[f]);s=f'{x:.4f}'
                if f=='PSNR':s=f'{x:.2f}'
                if j>=7:s=f'{int(x)} / '+('10' if j==7 else '5')
                c=FG if j not in (3,4,8) else SEA if x>0 else RUST
                t(xs[j],y,s,20,c,j in (3,4,8),'mm')
    t(38,1165,'最弱领先为逐片 K − |U|。较弱增红为同一片两次目标净增红的较小值。邻车偏色按配对车辆逐像素取相对重建的红度绝对差。',18,SUB)
    t(38,1205,'PSNR 为目标区域外相对原片的平均峰值信噪比，单位 dB。单向通过按请求计，双向通过按视频计。',18,SUB)
    canvas.save(DEST/'overview.png')
def plot_pairs():
    page=Image.new('RGB',(1640,1100),BG)
    dr=ImageDraw.Draw(page)
    def t(x,y,v,n=18,c=FG,b=False,a='lm'):label(page,x,y,v,n,c,b,a)
    t(33,44,'R18    /    逐片比较双向编辑的两道门槛',30,FG,True)
    t(33,96,'每格中，左为最弱目标相对配对车的领先量，右为较弱目标的净增红。绿色代表两条都通过全部条件，橙色代表仅一条通过。',19,SUB)
    arms=read(R/'locked.json')['arms']
    for j,k in enumerate(arms):t(389+455*j,156,k+'    '+WORDS[k],22,FG,True,'mm')
    for j,(cat,scenes) in enumerate([('development',D['sources']),('holdout',HOLDS)]):
        base=213+420*j
        t(38,base,'原五段' if j==0 else '新五段',20,SEA,True)
        table={(x['scene'],x['mode']):x for x in rows(T/cat/'pairs.csv')}
        for i,s in enumerate(scenes):
            y=base+51+69*i
            t(38,y,s,21,FG,True)
            for h,k in enumerate(arms):
                v=table[s,k]
                x=389+h*455
                n=int(v['joint'])
                dr.rounded_rectangle((x-217,y-30,x+217,y+30),8,fill=['#e1eaf0','#ffedd9','#c1f1db'][n])
                for offset,key,border in [(-123,'WorstBinding',.02),(18,'Gmin',.05)]:
                    a=float(v[key]);t(x+offset,y,f'{a:+.4f}',21,SEA if a>=border else RUST,True,'mm')
                t(x+148,y,str(n)+' / 2',19,FG,False,'mm')
    t(38,1058,'数值门槛依次为 0.02 和 0.05。另需检查各请求相对原片增红为正、目标外 PSNR 至少 15 dB，并领先其他主要车辆。',18,SUB)
    page.save(DEST/'pairs.png')
if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    arms=read(R/'locked.json')['arms']
    showcase(D['sources'],arms,'development','development','原五段，两种入选方案与直接文字驱动')
    showcase(D['sources'],['B4','B5','B6'],'development','competition','原五段，方位、反事实与错位竞争重分配')
    showcase(D['sources'],['C1','C2','C3','C4'],'development','contrast','原五段，直接和等范数实例对比')
    if '--development' not in sys.argv:
        showcase(HOLDS,arms,'holdout','holdout','独立五段，未经逐片调整的双向复核',8)
        overview()
        plot_pairs()
