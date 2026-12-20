"""Rebuild numerical appendices without inference or selecting new parameters."""
from score18 import *
FMT=lambda x:f'{float(x):.4f}'
def table(titles,values):
    return '\n'.join(['| '+' | '.join(titles)+' |','| --- |'+' ---: |'*(len(titles)-1)]+[
       '| '+' | '.join(map(str,line))+' |' for line in values])
def bench(dest):
    return table(['分支','单向','双向','W 达标片','Gmin 达标片','K','平均绝对偏差','W','Gmin','目标外 PSNR','邻车绝对偏色'],
         [[r['mode'],r['joint']+'/10',r['both']+'/5',r['both_margin']+'/5',r['both_drive']+'/5',
           *[FMT(r[k]) for k in ('K','absU','WorstBinding','Gmin')],f"{float(r['PSNR']):.2f}",FMT(r['foil_abs_G'])] for r in rows(dest/'totals.csv')])
def matrix_table(dest,mode):
    return table(['片段','gAA','gBA','gAB','gBB','K','U','W','Gmin','通过请求'],
        [[x['scene'],*[FMT(x[k]) for k in ('gAA','gBA','gAB','gBB','K','U','WorstBinding','Gmin')],
            ''.join(t for t in 'AB' if x['joint_'+t]=='True') or '无'] for x in rows(dest/'pairs.csv',mode=mode)])
def effects_table(dest):
    return table(['分支','Δ目标 G','−Δ对车 G','ΔK','Δ平均绝对偏差','ΔW','ΔGmin','ΔPSNR','新增通过','丢失通过','领先提高但目标未增'],
        [[v['mode'],*[FMT(v[k]) for k in ('delta_G','minus_delta_foil','delta_K','delta_absU','delta_W','delta_Gmin','delta_PSNR')],
          v['improved'],v['lost'],v['margin_only']] for v in rows(dest/'effects.csv')])
def color_table(dest):
    return table(['分支','目标 R','目标 G','对车 R','对车 G','对车绝对红度变化','对车 RGB 变化','对车 G ≤ −0.05','严格单向','严格双向','目标外 SSIM'],
        [[v['mode'],*[FMT(v[k]) for k in ('R','G','foil_R','foil_G','foil_abs_G','foil_RGB_VAE')],
           v['foil_neg'],v['neutral_success'],v['guarded_both'],FMT(v['SSIM'])] for v in rows(dest/'totals.csv')])
def part(dest,head):
    d=read(dest/'summary.json')
    lines=['## '+head,bench(dest),'### K 的变化来自哪一辆车',
      '相对 B0，ΔK 等于目标增红变化减去竞争车的增红变化。平均绝对偏差为逐片 |U| 的均值。末三列按 10 条请求计数。',
      effects_table(dest),'### 竞争车颜色与保真',
      '对车为配对车辆。绝对红度和 RGB 逐像素取相对重建的绝对变化再平均，RGB 除以 255。严格单向在原联合门槛上增加 |对车 G| < 0.05。严格双向要求同片两条都满足。',
      color_table(dest),'### 成片响应矩阵',
      '每行依次列出选 A 时 A、B 的净增红，选 B 时 A、B 的净增红。均值采用四位小数，门槛计算保留全精度。']
    for k in d['arms']:
        lines.extend(['#### '+k,matrix_table(dest,k)])
    return lines
if __name__=='__main__':
    lines=['# R18　逐片结果与配对变化',
           '[返回详细报告](README.md)　·　[原五段明细](report/development/videos.csv)　·　[新五段明细](report/holdout/videos.csv)',
           'W 是两次请求目标对竞争车的较小领先量，Gmin 是两次请求目标净增红的较小值，两者达标线依次为 0.02 与 0.05。单向按请求计数，双向按片计数。']
    for name,title in [('development','原五段'),('holdout','独立五段')]:
        lines.extend(part(T/name,title))
    (R/'TABLES.md').write_text('\n\n'.join(lines)+'\n',encoding='utf8')
