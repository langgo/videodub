# 使用指南

[安装与设备](#安装与设备) · [逐步译制](#逐步译制) · [断点与排错](#断点与排错) · [下载与模型缓存](#下载与模型缓存) · [验收成片](#验收成片)

## 安装与设备

先按 [README](../README.md#快速开始) 安装 `uv` 和 FFmpeg。从项目根目录运行命令，主环境和 TTS 环境选择同一设备选项。

| 用途 | `uv` 选项 | Videodub 选项 |
| --- | --- | --- |
| CPU | `--extra cpu` | `--device cpu` |
| Apple Silicon Mac GPU | `--extra mps` | `--device mps` |
| NVIDIA GPU | `--extra cuda` | `--device cuda` |

- **自动选设备**：省略 `--device` 时，Mac 上优先选择可用的 MPS，其次 CUDA，最后 CPU。显式指定 MPS 或 CUDA 时，不会静默回退。
- **CUDA**：需要兼容 CUDA 12.8 的 NVIDIA 驱动，不必另装 CUDA Toolkit。
- **环境检查**：`doctor` 不下载模型；通过检查不代表已完成实机译制验证。

**Mac GPU 示例：**

```sh
uv sync --locked --extra mps
uv sync --project runtimes/tts --locked --extra mps
uv run --locked --extra mps videodub --device mps doctor
uv run --locked --extra mps videodub --device mps models
uv run --locked --extra mps videodub --device mps run ./input.mp4
```

**NVIDIA CUDA 示例：** 将上面的 `mps` 全部替换成 `cuda`，包括两个环境的同步命令。CPU 完整命令见 [快速开始](../README.md#快速开始)。

## 逐步译制

下文命令使用 CPU。Mac GPU 或 CUDA 按上表替换 `--extra` 和 `--device`。`--device` 等全局参数放在子命令前；`--job` 等子命令参数放在后面。

### 1. 准备与翻译

```sh
uv run --locked --extra cpu videodub --device cpu prepare ./english.mp4 --job outputs/english
uv run --locked --extra cpu videodub --device cpu translate --job outputs/english
```

- `prepare` 提取音轨、分离背景、识别英文和时码。知道说话人数时可加 `--speakers 1`（或其他人数）。
- 某个说话人标签的句子全部与别人重叠时（多为检测误分），借用重叠最多的那个说话人的参考音，并在 `source.json` 记为 `borrowed_reference`，听审时留意。
- `run` 和 `prepare` 不传 `--job` 时，用 `outputs/<文件名>`；链接下载默认使用视频标题。
- 保留原视频及其路径。不要将原视频放在同一任务的 `dubbed.mp4`、日志等输出位置。

### 2. 校对译稿与读音

打开任务根目录的 `segments.json`。`translate` 只补空白译文，不覆盖已经填写的内容。

| 字段或文件 | 用途 |
| --- | --- |
| `en` | 英文原文 |
| `zh` | 中文字幕 |
| `zh_spoken` | 中文朗读稿，可调整口语表达和长度 |
| `glossary.json` | 翻译术语，例如 `{ "KL divergence": "KL 散度" }` |
| `pronunciations.json` | 只改发给配音模型的文本，不改字幕和朗读稿 |

**多音字覆盖示例：**

```json
{
  "去重": "去虫",
  "行情": null
}
```

- 内置提示包括「去重」读 **qù chóng**、「行情」读 **háng qíng**。提示使用同音汉字，不是拼音输入。
- 键至少两个汉字；替换值需等长。`null` 禁用规则；原词替换为自身可保护更长短语。最长匹配优先，不重复套用规则。
- 改完译稿或读音后重新运行 `dub`。实际使用的读音提示可查配音记录中的 `tts_input` 和 `pronunciation_hits`。
- 数值保护会核对小数、负号、顺序和重复项，支持「点四」「0.4」「40%」等同值写法。小数译错时，工具先用明确的数值写法重译；识别到的对数乘积与加减关系会整体保护。
- 数值错误无法在翻译阶段恢复时，保留原句，在配音阶段从同一段原音频重新识别和重译。报告会标注恢复过的句子；英文识别和译文仍应校对。
- 长度改写只处理中文稿；英译中及失败重译交给专用翻译模型。更新恢复策略后，旧的未达标最佳候选会自动重试一次，原音频保留；重复相同命令不会反复消耗同一失败。
- 已有过短和过长候选时，根据实测时长选择更靠近目标的一端继续改写；扩写过头会自动转为缩写。后续改写保留原始中文事实作依据，不继承扩写添加的额外推论。
- 少量时长差还可通过朗读断句恢复：只添加逗号或分号，核对原字词、数值、术语和多音字提示不变，再在生成音频已有的自然气口处适配停顿。
- 普通配音候选全部失败时，工具会自动再试一组同稿、同原声参考的完整文本候选，继续检查内容、语速和混音边界；合格结果记在 `dubs.json`，不需要手工指定失败句。
- `run` 还会复核选中配音的干净音频。持续高差异时，自动试 2 个完整文本候选；内容、声纹、源音高、轮廓、语速及混音边界同时通过才替换。结果记在 `clarity.json`，旧音频保留，相同尝试不重复运行。
- 纯字母、逐位小数或口述整数的句子（如「B, C,」「E, and then E.」「a, a, then」「seventy one.」）不送翻译模型，直接按字面转成「B、C。」「E，然后是 E。」「A、A，然后」「71。」（朗读「七十一」）。

### 3. 配音与导出

```sh
uv run --locked --extra cpu videodub --device cpu dub --job outputs/english
uv run --locked --extra cpu videodub --device cpu export --job outputs/english
```

- `dub --only u00001` 只处理指定句；`--batch-size 24` 分批处理，不能与 `--only` 同用。
- `--strict` 会重新核验已缓存的“最佳候选”，通过后复用新的严格结果；失败时保留原音频。正常出片仍会检查语速和对齐，产出了 MP4 不代表质量达标。
- 独立数字和字母只尝试保留原值的读法或中性前缀。含小数的句子采用原句翻译，避免混入邻句的数字；`1.956` 与「一点九五六」在读回比较中视为同一数值。
- 初译和失败重译只把当前英文原句及适用术语送入翻译模型，避免翻译邻句；跨句小数由程序接续。长度调整由改写模型处理；两个文本模型按需切换，减少同时驻留的内存。
- 必要时调整参考音的语速提示（0.65–1.35 倍），保留原声纹；生成的中文仍须通过 0.90–1.50 倍语速、音色和音高回归检查。
- 有缺句或过期配音时，`export` 不会跳过它们。先看 `dubs.json`，修正译稿后再配音。
- 配音优先选择较低加速倍率，必要时最高 **1.50 倍**。仍超速时，自动合并相邻同说话人段重新合成，必要时继续扩大配音组；不同说话人不合并。原始稿件仍在 `segments.json`，配音组在 `dubbing_groups.json`，英文字幕保留原分段，中文字幕按组的实际发声时间生成。
- 时长恢复会使用自然停顿、缩短朗读稿和按原文重译。偏短语音不自由扩写事实，改用原稿断句、停顿或完整文本输入恢复。仍未达到技术标准时保留草稿和失败原因；`--strict` 采用逐组100ms对齐标准。修改某个原始句子后，对应配音组会重新生成。
- 整片运行时，偏短且上述恢复仍无法补足的组也会合并相邻同说话人段，重新合成原稿，避免为了补时长添加结论。

## 断点与排错

| 情况 | 怎么处理 |
| --- | --- |
| 想暂停任务 | 按 `Ctrl+C`，等进程退出后用同一条命令续跑。已写入的检查点保留。 |
| 句子显示「需返工」 | 只在合成不出可用语音时出现。程序已先尝试补停顿、改写和按英文原句重译；已补救过且条件不变的失败不会反复计算，详情见 `dubs.json`。 |
| 报告里有「最佳候选」 | 该句所有严格尝试都未达标，成片用的是最接近的候选。`--retry-failed` 会重试这些候选；只有通过原门槛的新配音才会替代旧音频。 |
| 看不到百分比 | 分轨或检测说话人时可能没有总量。长操作约每 10 秒追加一行耗时；不切屏、不清屏。 |
| 想看原始报错 | 打开 `logs/runtime.log`；也可在子命令前加 `--verbose`。`Setting pad_token_id` 本身不是错误。 |
| `doctor` 报设备不可用 | CUDA 检查 NVIDIA 驱动；MPS 请在支持的 Mac 本机终端运行，也可改用 CPU。 |
| 源音频早于第一帧 | 当前不直接封装这种输入；工具不会悄悄裁掉前置音频。 |

**看懂配音计数：** `本轮` 是这次要处理的句子，`就绪` 包含复用的配音，`需返工` 是未通过检查的句子，`最佳候选` 是按最接近候选放置、需要在报告里复核的句子。预计剩余排除缓存命中，仅供参考。

### 复用草稿与保留版本

配音、译稿和其他中间文件都在任务目录。未产生替代视频就失败时保留上一次交付；新视频读回失败时保留新草稿，并清理不适用的旧字幕。

```sh
# 草稿已封装，且脚本和配音检查点未变：重新读回
uv run --locked --extra cpu videodub --device cpu export --job outputs/english --resume-from outputs/english

# 额外保留本次尝试；归档目录会生成 v001、v002 等
uv run --locked --extra cpu videodub --device cpu --iterations-dir outputs/english/versions export --job outputs/english
```

默认只保存当前结果。启用归档时，`verify` 仍检查任务根目录的当前成片。

**旧作业升级：**

- 提示英文时间轴需复核时，先对同一源片运行 `prepare`（`run` 已包含）。
- 时间轴或参考音有变化时，按提示换新 `--job` 重建；原译稿不覆盖。旧配音缓存可能失效。
- 缺少配音检查点指纹的旧成片仍可播放，但须重新导出才能验收。

### 修正背景里的英文残留

已有完整源词时间轴时，可以生成一个独立的背景候选作业，不覆盖原任务：

```sh
uv run --locked --extra cpu videodub --device cpu background --job outputs/english --rnnoise-model /path/to/std.rnnn --output outputs/english-new-bed
```

二选一：`--rnnoise-model` 需要支持 `arnndn` 的 FFmpeg 和有权使用的 [RNNoise 模型](https://github.com/richardpl/arnndn-models)；`--speech` 接收按原声样本对齐的 48 kHz 立体声 PCM16 WAV。完成后在新作业中重新配音、导出和听审。

## 下载与模型缓存

### 从链接下载

本地视频不需要 yt-dlp 或 Deno。处理单个 HTTPS 视频链接时，先安装 Deno，再加 `--extra download`。

```sh
uv run --locked --extra cpu --extra download videodub --device cpu doctor --download
uv run --locked --extra download videodub fetch 'https://example.com/video' --job outputs/english
```

- 用有权限下载的真实地址替换示例。`fetch` 只下载，原片保存在任务目录的 `source.mp4`；可用同一任务目录继续 `prepare`。
- 想直接下载并译制，用 `uv run --locked --extra cpu --extra download videodub --device cpu run 'https://example.com/video'`。
- 默认不读取浏览器登录态。仅对直接的 YouTube 单视频链接、明确使用 `--cookies-from-browser chrome` 等选项时读取，不导出 Cookie 文件。

### 复用缓存与离线运行

- 默认模型路径是当前目录下的 `.cache/huggingface`。换路径时，把 `--model-cache` 放在子命令前，下载和后续命令都用同一路径。
- CPU、MPS、CUDA 共享权重；切换设备会重新生成不能复用的配音，做对照时建议另用 `--job`。
- TTS 环境默认在 `runtimes/tts/.venv`；也可用 `--tts-python` 指定解释器。`models` 的日志位于模型缓存里的 `logs/runtime.log`。

安装环境并下载模型后，可离线译制本地视频：

```sh
uv run --offline --locked --extra cpu videodub --offline --device cpu run ./input.mp4
```

该命令也适用于 PowerShell，无需手工设置环境变量。uv 的 `--offline` 禁止包管理器联网，videodub 的 `--offline` 只允许读取本地模型，并对配音子进程生效；本地缺少模型时明确提示，不自动联网下载。CPU 配音并发选法见[性能实测](performance.md#怎么选设备和并发)。

## 验收成片

```sh
uv run --locked --extra cpu videodub --device cpu verify --job outputs/english
uv run --locked --extra cpu videodub --device cpu review-template --job outputs/english > outputs/english/review.pending.json
# 对照验收标准听审，将填写后的审核单另存为 review.completed.json。
uv run --locked --extra cpu videodub --device cpu review --job outputs/english --review-json outputs/english/review.completed.json
```

PowerShell 5.1 请把 `review-template` 的输出通过 `| Set-Content -Encoding utf8 outputs/english/review.pending.json` 保存，不用 `>`。

退出码与交付标准见[成片验收](quality.md)。修改脚本、视频或字幕后必须重新核对，旧审核不再适用。
