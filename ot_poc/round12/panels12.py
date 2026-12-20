from analyze12 import *
from PIL import Image,ImageDraw
from figures import label
from video_io import write_video
VIS=BASE/'visuals'
def render():
    VIS.mkdir(exist_ok=True)
    scores=rows(T/'videos.csv',ref='source')
    v={(u['scene'],u['arm']):u for u in scores}
    for fn,cols,texts in [('geometry',['BU','BM','H','A','D','X'],['基线','全门控','差分门控','只换幅度','只换方向','移位对照']),
                          ('alternatives',['BU','BM','H','F25','P3','RU125'],['基线','全门控','差分门控','保留四分之一','三步探测','普通红 ×1.25'])]:
        page=Image.new('RGB',(1920,1270),'#122937')
        def t(x,y,txt,n=18,c='white',b=False):label(page,x,y,txt,n,c,b,'lm')
        t(26,37,'R12     /     种子 43     ·     车内净增红 G 和车外绝对红度误差 B',26,'white',True)
        items=[]
        for j,(a,title) in enumerate(zip(cols,texts)):
            x=26+j*313
            t(x,90,a+'   '+title,19,'#b8eee6' if j>1 else 'white',True)
            for i,s in enumerate(SCENES):
                y=120+i*228
                items.append((x,y,load(path(s,a))))
                r=v[s,a]
                t(x,y+194,(s+'   ' if j==0 else '')+'G %.3f    B %.4f'%(float(r['G']),float(r['B'])),16)
        frames=[]
        for i in range(17):
            page2=page.copy()
            for x,y,clip in items:page2.paste(Image.fromarray(clip[i]).resize((301,172),Image.Resampling.LANCZOS),(x,y))
            label(page2,1890,39,f'{i+1:02} / 17',19,'white',True,'rm')
            frames.append(page2)
        frames[8].save(VIS/(fn+'.png'))
        write_video(VIS/(fn+'.mp4'),frames,12)
if __name__=='__main__':render()
