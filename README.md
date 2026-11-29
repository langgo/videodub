# Videodub

**把英文视频转成中文配音视频，同时导出英文和中文字幕。**

Videodub 是一款基于 PyTorch 的本地命令行工具，适合处理教程、演讲和访谈。它保留原画面和片长，按原对白的时间窗配音，尽量保留说话人的音色和节奏，不重绘口型。

- **本地处理**：模型下载后可离线运行，视频和译稿不上传到推理服务。
- **自动恢复**：失败句由工具重译、调整朗读长度和断句，再核验实际发声位置。
- **适配时长**：必要时允许加速到1.5倍；仍超速，或偏短且停顿无法补足时，合并相邻同说话人段，重新生成整组配音。
- **逐句返工**：可以修改译文、术语和多音字读法，再重录受影响的句子。
- **断点续跑**：复用已完成的分轨、译稿和有效配音，不必从头开始。

## 快速开始

### 1. 安装工具

需要 `uv`、`ffmpeg` 和 `ffprobe`。`uv` 按仓库配置选择 Python 3.13，无需手动激活环境。

| 平台 | 安装命令 | 推理验证 |
| --- | --- | --- |
| Apple Silicon Mac | `brew install uv ffmpeg` | CPU、MPS 已生成测试成片 |
| Windows x64 | `winget install --id astral-sh.uv -e` 和 `winget install --id Gyan.FFmpeg -e` | CPU、CUDA 依赖已锁定，尚待实机译制验证 |

Windows 安装后重新打开 PowerShell，让 `PATH` 生效。

### 2. 准备环境和模型

在项目根目录执行。以下用 **CPU** 示范；Mac GPU 或 NVIDIA GPU 见[设备配置](docs/workflow.md#安装与设备)。

```sh
uv sync --locked --extra cpu
uv sync --project runtimes/tts --locked --extra cpu
uv run --locked --extra cpu videodub --device cpu doctor
uv run --locked --extra cpu videodub --device cpu models
```

主程序与配音环境要分别同步。首次下载模型需要联网；模型权重实测约 **14 GB**，下载缓存、运行环境和音视频产物另占空间。

### 3. 翻译视频

把 `input.mp4` 换成你的英文视频路径。也可以先试[项目样片或本机合成短片](examples/README.md)。

```sh
uv run --offline --locked --extra cpu videodub --offline --device cpu run ./input.mp4
```

环境和模型准备好后，此命令完全离线运行。前一个 `--offline` 禁止 uv 联网，后一个只允许 videodub 使用本地模型。

单人视频可加 `--speakers 1`；不指定则自动检测。需要直接从链接下载，见[下载与模型缓存](docs/workflow.md#下载与模型缓存)。

## 输出文件

默认保存到 `outputs/<视频文件名>/`，例如 `input.mp4` 对应 `outputs/input/`。可用 `--job` 指定目录；同名不同源的视频请使用不同目录。

| 文件 | 内容 |
| --- | --- |
| `dubbed.mp4` | 中文配音视频 |
| `en.srt`、`zh.srt` | 分别对齐原声和中文配音的字幕 |
| `REPORT.md`、`quality.json` | 质量状态与检查结果 |
| `segments.json`、`dubs.json` | 可编辑译稿、配音进度与失败原因 |
| `logs/runtime.log` | 模型诊断和错误详情 |

终端逐行追加进度，不清屏。中断后，等进程退出再用原命令续跑。`draft` 表示技术检查通过，**尚未完成整片人工听审**。

## 工作原理

1. **识别**：分离原音轨，识别英文、说话人和对白时间窗。
2. **配音**：翻译对白，以原声为参考合成中文，筛选符合原时间窗的候选。
3. **导出**：混合配音与背景音，复制原视频轨，从导出音轨重新测量中文字幕时间。

## 更多文档

| 想做什么 | 去哪里看 |
| --- | --- |
| 配置设备、改译稿、纠正读音、续跑或排错 | [使用指南](docs/workflow.md) |
| 了解处理流程、模型选型和对齐机制 | [技术架构](docs/architecture.md) |
| 核对字幕、对齐和听感，确认能否交付 | [成片验收](docs/quality.md) |
| 比较 CPU 与 MPS、选择配音并发 | [性能实测](docs/performance.md) |
| 运行测试、更新依赖、打包源码 | [开发指南](docs/development.md) |

## 许可与素材

源码采用 [MIT 许可证](LICENSE)。模型、依赖和示例素材遵循各自的许可；模型权重单独下载，不随源码包分发。
