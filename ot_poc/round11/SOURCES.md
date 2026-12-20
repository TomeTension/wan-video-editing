# R11　片源与处理记录

仅用于本地非商业研究。图像来自 [KITTI Tracking](https://www.cvlibs.net/datasets/kitti/eval_tracking.php) 训练集左彩色相机，按 [KITTI 主页](https://www.cvlibs.net/datasets/kitti/) 的要求署名 Andreas Geiger、Philip Lenz、Raquel Urtasun，CVPR 2012，The KITTI Vision Benchmark Suite。车辆轮廓来自 [KITTI MOTS](https://www.vision.rwth-aachen.de/page/mots)，署名 Paul Voigtlaender、Michael Krause、Aljoša Ošep、Jonathon Luiten、Berin Balachandar Gnana Sekar、Andreas Geiger、Bastian Leibe，CVPR 2019，MOTS: Multi-Object Tracking and Segmentation。两组数据及本目录中对它们裁剪、缩放、标记或模型编辑后的派生媒体沿用 [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/)。仅在项目本地保留数据。复用媒体请同时保留来源、署名、修改说明和许可。

## 选择流程

在 R11 推理前确定[七段及车身类别](selection.json)。标注的 8,008 帧中只考虑实例编号 1000–1999 的车辆。每帧有效可见像素至少 4,500，不紧贴原图边界，连续 17 帧可放入固定裁幅。每个实例选中位可见面积最大的窗口，重合时取最早者。得到 12 个序列的 42 条轨迹。按[输入中帧](kitti/screen.png)和目标车局部观察车色，每个序列只选一条浅色车，优先白车。按输入人工筛选会偏向大而完整的目标，不能视为随机抽样。车色为视觉判断，数据集未标记漆色。未要求车辆一定在运动，部分为拍摄车经过停放车辆。

| 记录 | 序列 | 实例 | 连续帧，含两端 | 裁幅左边界和宽度 | 目标占比 | 观察 |
| --- | --- | --- | --- | --- | ---: | --- |
| k00 | 0000 | 1005 | 121–137 | 559，656 | 5.85% | 阴影中的银色车 |
| k09 | 0009 | 1030 | 136–152 | 299，656 | 3.13% | 白车，邻车从画面中经过 |
| k11 | 0011 | 1004 | 0–16 | 586，656 | 8.07% | 白车，部分遮挡，另有红车 |
| k15 | 0015 | 1002 | 53–69 | 0，648 | 7.00% | 阴影中的浅银色车，路口 |
| k18 | 0018 | 1002 | 268–284 | 0，654 | 13.92% | 浅银车，强光高亮 |
| k19 | 0019 | 1042 | 384–400 | 0，654 | 7.52% | 银车，行人及骑车人遮挡 |
| k20 | 0020 | 1010 | 127–143 | 0，658 | 4.97% | 白或银色，强光下颜色不确定，多车同向 |

所有帧共用按轨迹包围框中点选取的横向裁幅，保留原始高度，再以 Lanczos 缩至 448 × 256，标签用最近邻。选择片段与确定固定裁幅用过标注。生成器对目标位置没有额外输入，只读裁剪后的 RGB 与固定文字。评估使用源帧的目标可见区域，编辑时的车辆位移会影响分数。背景另报非目标车辆和无标注区域。编号 10000 的忽略区域不计入无标注区域。没有借助输出重选目标、删片或自动追踪编辑后的位置。

![每段四帧，青色为指定车辆，橙色为其他已标注车辆](targets.png)

## 数据复核

[public.py](public.py) 从 RWTH 读取 PNG 标注压缩包，SHA-256 为 `1d4f68713a061a40b0cd46ebc2fe57874b39fe48c7b74bdd02e1538b41c0c2dc`。对 KITTI 图像大包只按范围读取目录和需要的图像，校验 zip CRC。各 `inputs/k*/source.json` 包含 17 个图像及标注文件的指纹、范围和成片数组摘要。可离线重复最后两步。

```powershell
.\.venv\Scripts\python.exe -B .\ot_poc\round11\public.py scan
.\.venv\Scripts\python.exe -B .\ot_poc\round11\public.py sample --per-sequence 12
.\.venv\Scripts\python.exe -B .\ot_poc\round11\public.py fetch
.\.venv\Scripts\python.exe -B .\ot_poc\round11\public.py prep
.\.venv\Scripts\python.exe -B .\ot_poc\round11\regions.py
```
