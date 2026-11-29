# 技术架构

Videodub 是基于本地模型的英文视频译制流水线。它识别原对白、生成中文配音、替换音轨并输出双语字幕，保留原画面和片长。运行不需要 TRAE 或在线推理服务。

## 1. 处理流程

```text
原视频
  ├─ 视频轨 ────────────────────────────────────┐
  └─ 音轨 → 分离人声与背景音                     │
       ├─ 说话人检测、英文识别与对齐 → 英文时间轴  │
       ├─ 人声片段 → 说话人参考音                 │
       └─ 背景音                                 │
                                                │
英文时间轴 → 中文译稿 → 按时间窗配音 → 混音 → 封装视频
                                         ↓
                             成片读回 → 字幕与质量报告
```

| 命令 | 产物 | 主要代码 |
| --- | --- | --- |
| `prepare` | 原音轨、背景音、参考音、英文句段和时间轴 | [project.py](../videodub/project.py)、[source_words.py](../videodub/source_words.py) |
| `translate` | `segments.json` 的 `zh` 和 `zh_spoken` | [project.py](../videodub/project.py)、[backends.py](../videodub/backends.py) |
| `dub` | 逐组配音、`dubs.json`、可选分组记录 | [synthesis.py](../videodub/synthesis.py)、[grouping.py](../videodub/grouping.py) |
| `export` | `dubbed.mp4`、`en.srt`、`zh.srt` 和成片读回 | [media.py](../videodub/media.py)、[synthesis.py](../videodub/synthesis.py) |
| `verify` / `review` | 技术检查、人工审核状态和报告 | [quality.py](../videodub/quality.py) |

`run` 串起全部阶段。`Line` 保存句段 ID、说话人、原声时间窗和译稿；`Span` 使用整数微秒表示起止时间。中英文通过 ID 和分组记录对应。

## 2. 模型与进程

| 环节 | 模型或工具 | 职责 |
| --- | --- | --- |
| 分轨 | TorchAudio HDemucs | 估计人声，得到背景音和参考音素材 |
| 识别与对齐 | Qwen3-ASR-0.6B、Qwen3-ForcedAligner-0.6B | 识别内容、测量词与发声边界 |
| 说话人检测与评分 | Sherpa-ONNX、pyannote、3D-Speaker ERes2Net | 标记说话人、比较候选声纹 |
| 翻译与缩句 | HY-MT1.5-1.8B、Qwen3-1.7B | 初译、失败重译、缩句及断句规划 |
| 中文配音 | Qwen3-TTS-12Hz-0.6B-Base | 以原说话人参考音生成中文语音 |
| 媒体处理 | FFmpeg、FFprobe | 提取、混音、封装与逐帧检查 |

模型标识和固定版本见 [backends.py](../videodub/backends.py)。这是当前选型，并非全模型横向比较结论。

- **主进程**：调度任务、保存检查点，运行识别、对齐和文本模型。PyTorch 支持 CPU、MPS、CUDA。
- **说话人进程**：在独立 CPU 子进程运行，便于中断原生调用。
- **配音进程**：使用 `runtimes/tts/` 独立环境隔离 Transformers 版本。通过逐行 JSON 和临时音频文件通信，复用模型与参考音提示。

设备、精度和进程选择见 [environment.py](../videodub/environment.py)；并发和实测取舍见[性能说明](performance.md)。

## 3. 时长与内容恢复

1. 按原声时间窗合成并筛选候选，优先使用较低加速倍率，允许范围为 **0.90–1.50**。
2. 偏短语音使用原稿停顿、断句、原声节奏参考或完整文本输入恢复；不自由扩写解释补时间。偏长语音可缩句，并保护数字和术语。
3. 仍无法适配时，整片运行自动合并相邻同说话人段，重新合成整组，必要时继续扩大；`--only` 和分批选择不自动扩大处理范围。
4. 试混音后测量实际 AAC 发声位置，再比较音高、声纹和内容。达到编码帧预算但没有结束标记的候选整条拒绝，不裁掉尾词充当成功。

初译和失败重译只输入当前英文原句及适用术语；跨句小数由程序接续。多音字提示只影响 TTS 输入，记录在配音结果中，不修改字幕。

原始 `segments.json` 保留；`dubbing_groups.json` 记录完整、有序的同说话人分组。英文字幕使用原分段时间窗，中文字幕使用成片中的实测发声位置。

## 4. 缓存与离线运行

| 数据 | 位置 | 复用依据 |
| --- | --- | --- |
| 模型权重 | `.cache/huggingface/` | 模型与固定版本；不同设备共享权重 |
| 分轨和原声时间轴 | 任务中的 `.prepare-cache/`、`prepared/` | 原片、模型和音轨指纹 |
| 译稿与配音 | `segments.json`、`dubs/`、`dubs.json` | 当前稿件、参考音、读音规则和配音策略 |
| 封装与读回 | `render.json`、`readback/` | 成片及当前译制输入的指纹 |

导出封存译稿、配音检查点和分组记录；输入改变后不能复用旧验收。缓存版本升级可使配音重新计算，旧音频文件保留。

环境和模型准备好后，使用 `--offline` 仅读取本地模型。运行入口、续跑和缓存路径配置见[使用指南](workflow.md)。

## 5. 技术检查与听审

- 视频轨原样复制，但仍检查解码帧、相对时码、轨道和容器时长；可变帧率复现见[媒体时码说明](media-timing-repro.md)。
- 对齐按成片实测起止位置判断：P95 不超过100毫秒，最大不超过200毫秒；`--strict` 要求每组不超过100毫秒。
- `draft` 表示技术通过、尚未听审；`passed` 要求技术和人工审核同时通过。声纹、基频和读回指标不能替代语义与听感审核。

完整检查标准见[成片验收](quality.md)，模块职责与开发命令见[开发指南](development.md)。
