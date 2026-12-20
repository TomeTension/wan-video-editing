"""Evaluation-only polygons traced on input frames 0,8,16, fixed before looking at edits."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion
ROOT=Path(__file__).resolve().parent/"validation"

SHAPES={
    "s101": ([(16,188),(23,162),(39,152),(91,143),(132,139),(183,111),(214,99),
              (248,91),(293,87),(339,89),(377,100),(406,101),(402,117),(421,138),
              (427,163),(436,177),(436,201),(430,214),(412,220),(331,222),(19,222)],
             [(46,173,123,246),(329,172,406,246)]),
    "s102": ([(81,165),(85,149),(101,129),(114,120),(143,111),(177,89),(216,71),(235,67),
              (302,66),(357,74),(356,80),(372,101),(379,119),(386,145),(384,167),(376,171),
              (342,175),(258,189),(247,193),(202,201),(163,207),(135,202),(85,190),(88,183)],
             [(207,156,256,219),(344,138,378,191)]),
    "s103": ([(216,106),(219,93),(215,86),(217,83),(227,83),(231,78),(240,74),(271,73),(282,74),
              (290,82),(303,81),(306,87),(300,92),(304,106),(302,130),(290,131),(283,127),
              (235,128),(230,132),(218,131)],[])
}


def transform(points,i):
    # Rear-view car moves towards the left. Box coordinates measured on input only.
    a,b,c,d=[np.interp(i,[0,8,16],t) for t in ((215,192,165),(73,67,57),(306,296,273),(132,134,132))]
    return [(round(a+(x-215)/91*(c-a)),round(b+(y-73)/59*(d-b))) for x,y in points]


def main():
    names=["s101","s102","s103","car-turn","car-shadow"]
    sheet=Image.new("RGB",(448*3,256*len(names)))
    for j,name in enumerate(names):
        folder=ROOT/name
        src=np.load(folder/"src.npy")
        if name in SHAPES:
            m=[]
            poly,wheels=SHAPES[name]
            for i in range(len(src)):
                im=Image.new("L",(448,256),0)
                draw=ImageDraw.Draw(im)
                draw.polygon(transform(poly,i) if name=="s103" else poly,fill=255)
                for e in wheels: draw.ellipse(e,fill=255)
                m.append(np.asarray(im)>0)
            roi=np.stack(m)
            path=folder/"roi.npy"
            if path.exists(): np.testing.assert_array_equal(roi,np.load(path))
            else: np.save(path,roi,allow_pickle=False)
        else: roi=np.load(folder/"roi.npy")
        print(name,round(float(roi.mean()),5))
        for k,i in enumerate([0,8,16]):
            im=src[i].copy()
            im[roi[i]^binary_erosion(roi[i],iterations=2)]=[255,72,60]
            sheet.paste(Image.fromarray(im),(448*k,256*j))
    sheet.save(ROOT/"outlines.png")


if __name__=="__main__":
    main()
