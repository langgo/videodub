# 开发指南

第一次读代码，先看[技术架构](architecture.md)，了解各阶段的输入、产物和进程边界。

## 建议阅读顺序

代码中的中文模块说明、函数文档和关键分支注释沿以下路径组织。先读入口和数据契约，再看候选细节。

| 顺序 | 文件与入口 | 重点理解 |
| --- | --- | --- |
| 1 | [timeline.py](../videodub/timeline.py)：`Span`、`Cue`；[project.py](../videodub/project.py)：`Line` | 微秒、时间原点、原稿和朗读稿的区别 |
| 2 | [cli.py](../videodub/cli.py)：`main` → `_dispatch` → `_generation` | 一条 `run` 命令怎样串起阶段和交付记录 |
| 3 | [project.py](../videodub/project.py)：`prepare`、`translate`；[source_words.py](../videodub/source_words.py)：`scan_source_words` | 音轨、源词时间轴、参考音和检查点 |
| 4 | [backends.py](../videodub/backends.py)：`LocalModels` | 本地模型接口、懒加载、权重与特征缓存 |
| 5 | [synthesis.py](../videodub/synthesis.py)：`DubbingResult` → `_fit` → `_render_line` → `dub` | PCM帧、候选选择、失败恢复、缓存键与生成种子 |
| 6 | [grouping.py](../videodub/grouping.py)：`group_lines`、`run_automerge` | 怎样扩大时间窗，同时保留原稿和英文字幕 |
| 7 | [tts_process.py](../videodub/tts_process.py)：`VoicePool`；[tts_worker.py](../videodub/tts_worker.py)：`main` | 串行管道、并发候选、编码步数与进程回收 |
| 8 | [synthesis.py](../videodub/synthesis.py)：`ExportInputs`、`export`；[media.py](../videodub/media.py)：`mux` | 输入快照、视频时基、混音与成片读回 |
| 9 | [quality.py](../videodub/quality.py)：`audit`、`review`；[progress.py](../videodub/progress.py)：`ProgressSession` | 草稿/通过状态、指纹绑定和日志作用域 |

阅读配音恢复时可对照 `tests/test_synthesis.py` 和 `tests/test_grouping.py`；阅读文本保护时可对照 `tests/test_readback_text.py`，用具体输入理解失败分支。

## 代码地图

| 文件或目录 | 职责 |
| --- | --- |
| `videodub/cli.py`、`environment.py`、`progress.py` | 命令、设备选择、进度与日志 |
| `videodub/project.py`、`source_words.py`、`backends.py` | 任务、原声时间轴、模型与翻译 |
| `videodub/synthesis.py`、`pronunciation.py`、`prosody.py` | 配音、读音与候选评估 |
| `videodub/grouping.py` | 相邻同说话人配音组合并、原稿保留和合并记录 |
| `videodub/diarize_worker.py`、`tts_worker.py` | 独立进程中的说话人检测与 TTS |
| `videodub/media.py`、`timeline.py`、`mix_preview.py` | 混音、时间轴与封装 |
| `videodub/outputs.py`、`iteration.py`、`quality.py` | 当前结果、版本归档与验收 |
| `runtimes/tts/`、`tests/` | 独立 TTS 环境、回归测试 |

## 运行测试

安装 `uv`、`ffmpeg` 和 `ffprobe` 后，在项目根目录执行：

```sh
uv run --locked --extra test python -m unittest discover -s tests -v
```

- 回归测试不下载模型或使用 GPU。POSIX 系统安装 `tmux` 后会额外覆盖真实终端的逐行输出与中断，否则跳过该项。
- 测试媒体时间轴见[可变帧率复现](media-timing-repro.md)；真实模型推理请用[合成短片](../examples/README.md)。
- Windows CPU、CUDA 需分别实机验证；锁定依赖或通过 `doctor` 不能替代译制测试。

## 更新依赖

主环境和 TTS 环境需要不同的 Transformers 版本，各自维护 `pyproject.toml` 与 `uv.lock`。日常安装用 `--locked`；改动依赖后更新对应锁文件。

```sh
uv lock
uv lock --project runtimes/tts
uv lock --check
uv lock --project runtimes/tts --check
```

- `environment.py` 统一选择设备与精度：CPU、MPS 用 `float32`；CUDA 按硬件选择 `bfloat16` 或 `float16`。
- FFmpeg 与 Sherpa-ONNX 在 CPU 上运行；说话人检测和配音使用独立工作进程。
- `doctor` 在两个环境中验证基本张量运算，不加载模型权重。

## 生成源码包

```sh
uv run --locked python scripts/package_source.py dist/videodub-source.zip
unzip -l dist/videodub-source.zip
```

- ZIP 只收录指定的源码、文档、测试和依赖文件，不跟随符号链接，不覆盖已有 ZIP。
- 示例目录只收录说明和来源记录，视频素材留在本地示例目录或按来源链接下载。
- 不包含 `.cache/`、`.venv/`、`outputs/`、`work/`、`iterations/`、样片媒体和本地实验。不要直接压缩整个工作区。
- 将 ZIP 解包到新目录，按 [README](../README.md#快速开始) 验证安装。发布前检查源码许可证、第三方条款及素材授权；打包不会上传任何文件。

## 提交范围

- 提交源码、测试、文档、两份 `uv.lock`、配置以及示例文件和来源信息。
- 模型缓存、虚拟环境、任务输出、版本归档和开发实验由 `.gitignore` 排除。
- 文本文件统一使用 LF；示例音视频保持二进制内容，避免换行转换影响文件指纹。
