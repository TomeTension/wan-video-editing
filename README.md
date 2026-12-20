# Wan2.1 VACE 本地视频编辑

在 Windows 上用中文或英文描述目标画面，用矩形或黑白掩码指定编辑范围。推理从本地文件加载权重，无需 API Key。程序只输出所选片段，无音频。

白车变红的 FreeSliders、OT-Sliders 与在线自适应实验见[长期实验记录](ot_poc/EXPERIMENTS.md)和[带目录的离线阅读版](ot_poc/EXPERIMENTS.html)。下方蓝球示例使用局部掩码编辑，评估口径与滑块实验不同。

## 仓库导览

| 用途 | 入口 |
| --- | --- |
| 本地视频编辑和演示 | [编辑器](editor.py) · [推理脚本](edit.py) · [合成示例](demo/source.mp4) · [跟踪掩码](demo/mask.mp4) |
| 实验与评测 | [评测说明](evaluation/README.md) · [R1–R18 长期记录](ot_poc/EXPERIMENTS.md) |
| 双车实例编辑 | [R18 报告](ot_poc/round18/README.md) · [逐片结果](ot_poc/round18/TABLES.md) · [对比图](ot_poc/round18/visuals/overview.png) |
| 关键算法 | [源视频锚定](ot_poc/round16/anchoring.py) · [实例对比与竞争控制](ot_poc/round18/rules.py) |

仓库保存源码、配置、实验记录、数值表和部分图表。模型权重、虚拟环境、编辑器输出、实拍数据及派生视频、大型中间数组和缓存留在本机。下方的安装命令可用于搭建编辑器环境。查阅已有结果无需下载模型。

历史报告保留了本地完整实验目录中的路径。标注、视频和中间数组的部分链接只在完整目录中可用。重跑研究实验需要按各轮说明准备输入、权重和前序缓存，建议使用独立的工作副本，以免已有运行记录干扰断点续跑。实拍片源和使用条件见 [R6](ot_poc/round6/README.md)、[R11](ot_poc/round11/SOURCES.md) 和 [R18](ot_poc/round18/SOURCES.md)。

## 本机实测

本地的 `outputs/comparison.mp4` 展示同一个蓝球替换成红苹果和小南瓜的效果。两次使用相同的原视频、跟踪掩码和随机种子 42，只改变了正向提示词。输入为自制的 512 × 288 像素镜头，17 帧，每秒 12 帧。以下为 RTX 4060 Laptop 8 GB 上的两次实测，含模型加载与导出时间。

| 目标 | 用时 | PyTorch 峰值显存 | 参数记录 | 未合成的模型输出 |
| --- | ---: | ---: | --- | --- |
| 红苹果 | 95.61 秒 | 6022 MiB | `outputs/demo/run.json` | `outputs/demo/raw.mp4` |
| 小南瓜 | 82.67 秒 | 6021 MiB | `outputs/pumpkin/run.json` | `outputs/pumpkin/raw.mp4` |

示例掩码使用渲染时已知的球体位置生成。编辑器绘制的矩形在整段中保持固定，无法自动追踪运动目标。两个生成物体都比原球稍大，苹果提示词中的小绿叶未明显呈现。

## 运行

- 双击 `demo.cmd` 可重跑蓝球换红苹果的示例。输入在 `demo/source.mp4`，逐帧跟随球体的掩码在 `demo/mask.mp4`。可用 `make_demo.py` 重新渲染这两个文件。
- 双击 `start.cmd` 打开本地编辑器。点击“选择视频”，在画面上拖出矩形，再拖动下方滑块确认目标在每一帧里都被覆盖。点击“开始编辑”，进度显示在随附的命令窗口中。
- 如果目标在移动，可加载与原视频空间对齐、时间同步的黑白掩码视频。白色区域重绘，黑色区域保留。也支持单张黑白 PNG 作为固定选区。预览中的黄色标记只用于显示选区。
- 提示词直接描述希望得到的画面。例如“浅色木桌上放着一颗鲜红的苹果，顶部有棕色果柄和一片小绿叶。镜头缓慢向右平移。”遮住旧物体的全部轮廓，给新外形和阴影留一点空间。

每次运行在 `outputs` 下新建一个结果目录。

| 文件 | 内容 |
| --- | --- |
| `comparison.mp4` | 左侧为处理尺寸的输入，右侧为合成结果 |
| `edited.mp4` | 将生成内容贴回选区，边缘做轻微羽化。编码前保留选区外原始像素 |
| `raw.mp4` | 模型输出直接编码，适合评价模型自身的背景保留能力 |
| `preview.png` | 中间帧的左右对比 |
| `run.json` | 提示词、选区、采样参数、设备、耗时与 PyTorch 分配的峰值显存 |

## 命令行

在本目录打开 PowerShell。下例用同一段跟踪掩码更换提示词。

```powershell
.\.venv\Scripts\python.exe edit.py --input demo\source.mp4 --mask demo\mask.mp4 --prompt "浅木桌上放着一只橙色的小南瓜，表面有清晰的纵向纹理，顶部有绿色的梗。镜头缓慢向右移动。"
```

下例只改动矩形内的内容。四个值是相对于画面宽高的左、上、右、下坐标，范围是 0 到 1。

```powershell
.\.venv\Scripts\python.exe edit.py --input demo\source.mp4 --box 0.20 0.08 0.80 0.82 --prompt "浅木桌上放着一个新鲜的黄色柠檬，柔和的阳光，青绿色背景。" --seed 17
```

默认从开头按每秒 12 帧读取 17 帧，输出约 1.42 秒，长边为 512 像素，宽高对齐到 16 的倍数，采样 25 步。输入较短时取可用的最大 4n+1 帧。窗口使用默认设置。命令行可设置 `--start`（秒）、`--frames`（5、9、13、17、21 等）、`--fps`、`--long-edge`、`--steps`、`--cfg` 和 `--seed`。

8 GB 显存下，先用默认设置。若显存不足，关闭占用显存的其他程序，尝试 `--long-edge 384 --frames 9`。程序仅在文本编码阶段逐层将 UMT5 调入显卡，之后释放文本编码器，再加载 BF16 视频模型并分块运行视频自编码器。运行记录的显存数不含桌面、驱动和其他进程。

## 模型与复现

使用 [Wan-AI 官方 Diffusers 权重](https://www.modelscope.cn/models/Wan-AI/Wan2.1-VACE-1.3B-diffusers) 和 [WanVACEPipeline](https://huggingface.co/docs/diffusers/v0.36.0/en/api/pipelines/wan#diffusers.WanVACEPipeline)。[VACE 用户指南](https://github.com/ali-vilab/VACE/blob/main/UserGuide.md)介绍了其他编辑方式。此项目实现的是文本与掩码引导的局部重绘。阿里云的 [wan2.7-videoedit](https://help.aliyun.com/zh/model-studio/wan-video-editing-guide) 属于另一款在线服务。

按本地 safetensors 文件记录的张量形状统计，视频 Transformer 共 2,153,972,032 个参数，包括 734,975,232 个带 vace 前缀的参数。UMT5 文本编码器另有 5,680,910,336 个参数，视频自编码器另有 126,892,531 个参数。模型目录下的 17 个必要文件共约 19.04 GB。

当前环境位于本项目的 `.venv` 中，依赖本机已有的 Python 3.12。移动或更换机器后，若原解释器失效，可安装带 Tk 的 64 位 Python 3.12 并重新创建虚拟环境。以下命令适用于 Windows x64 和支持 CUDA 12.8 的 NVIDIA 驱动，在项目根目录执行。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe download.py --torch --workers 6
.\.venv\Scripts\python.exe -m pip install -r requirements.txt .\.cache\torch-2.9.1+cu128-cp312-cp312-win_amd64.whl
.\.venv\Scripts\python.exe download.py
.\.venv\Scripts\python.exe edit.py
```

`download.py` 从魔搭官方仓库下载所需文件，已经通过 SHA-256 校验的文件会跳过。重复执行可以续传，勿同时运行两个下载进程写入同一个文件。运行示例或编辑自己的视频时无需重新下载。
