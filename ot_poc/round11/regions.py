"""Build target-independent diagnostics from the official MOTS IDs, after crop selection."""
from public import *
from scipy.ndimage import binary_dilation, binary_erosion
def build():
    sheet=Image.new("RGB",(4*300,7*181),'#132834')
    d=ImageDraw.Draw(sheet)
    with zipfile.ZipFile(ARCHIVE) as z:
        names=motspng(z)
        for j,p in enumerate(sorted(DATA.glob('k??'))):
            c=read(p/'source.json');s=c['seq']
            roi=np.load(p/'roi.npy');rgb=np.load(p/'src.npy')
            labels=[]
            for i,t in enumerate(range(c['start'],c['start']+17)):
                a=crop(c,label(z,names[s,t])).astype('uint16')
                b=np.asarray(Image.fromarray(a).resize((448,256),Image.Resampling.NEAREST))
                np.testing.assert_array_equal(roi[i],b==c['obj'])
                labels.append(b)
            ids=np.stack(labels)
            np.save(p/'labels.npy',ids,allow_pickle=False)
            other=((ids//1000)==1)&~roi
            print(p.name,c['obj'],c['start'],c['left'],c['width'],round(float(roi.mean()),4),round(float(other.mean()),4))
            for l,i in enumerate((0,5,11,16)):
                im=rgb[i].copy()
                for area,color in [(other[i],[255,168,28]),(roi[i],[17,252,190])]:
                    im[binary_dilation(area)^binary_erosion(area)]=color
                x,y=l*300,j*181
                sheet.paste(Image.fromarray(im).resize((298,170),Image.Resampling.LANCZOS),(x,y))
                d.rectangle((x,y,x+127,y+16),fill='#132834')
                d.text((x+4,y+1),f'{p.name}   #{c["obj"]}    f{c["start"]+i:03}',fill='#edffff')
    sheet.save(ROOT/'targets.png')
if __name__=='__main__':build()
