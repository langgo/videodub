# 示例视频

先按 [快速开始](../README.md#快速开始) 准备环境和模型。下面的命令从项目根目录执行。

## 选择素材

| 素材 | 用途 |
| --- | --- |
| 自己的英文 MP4 | 最快开始，直接把路径传给 `run`。 |
| KL Divergence 英文样片 | 约 13 分 48 秒，用于较长任务和断点续跑。 |
| Covering 10 points 英文短片 | 约 38 秒，用于快速试用。 |
| 本机合成短片 | 不依赖网盘或视频网站，用于检查安装和导出链路。 |

## KL Divergence 样片

- **来源**：[Luis Serrano Academy 的英文原片](https://youtu.be/sjgZxuCm_8Q)
- **本地路径**：`examples/kl-divergence/kl-divergence.mp4`，约 35 MiB。
- **源码 ZIP**：不包含样片。请放入你有权使用的原片，或选择下方合成短片。

```sh
uv run --locked --extra cpu videodub --device cpu run examples/kl-divergence/kl-divergence.mp4 --speakers 1
```

结果在 `outputs/kl-divergence/`。比较不同设备时使用不同的 `--job`，设备参数见[使用指南](../docs/workflow.md#安装与设备)。样片与人物声音的权利不随项目源码转授。

## Covering 10 points 短片

- **来源**：[3Blue1Brown 的 YouTube Shorts](https://www.youtube.com/shorts/QLu_ZsRc_G0)
- **本地路径**：`examples/covering-10-points/covering-10-points.mp4`，约 1.6 MiB。

```sh
uv run --offline --locked --extra cpu videodub --offline --device cpu run examples/covering-10-points/covering-10-points.mp4
```

结果在 `outputs/covering-10-points/`。源码 ZIP 不包含视频，需自行准备原片。

## macOS：合成短片

需安装系统英文语音 Samantha。没有该声音时，用 `say -v '?'` 查看可用的英文语音，或换成自己的清晰英文 MP4。

```sh
mkdir -p work
demo=$(mktemp -d "$PWD/work/demo.XXXXXX")
say -v Samantha -r 155 -o "$demo/english.aiff" \
  'Hello, and welcome to this short example. Today we will compare two different probability distributions.'
ffmpeg -nostdin -v error -f lavfi -i 'color=c=0x29426a:s=480x270:r=25' \
  -i "$demo/english.aiff" -af 'aresample=48000,adelay=350:all=1,apad=pad_dur=0.6' \
  -shortest -c:v libx264 -pix_fmt yuv420p -c:a aac -ar 48000 -ac 2 "$demo/demo-mac.mp4"
uv run --locked --extra cpu videodub --device cpu run "$demo/demo-mac.mp4" --speakers 1
```

## Windows：合成短片

使用 Windows PowerShell 和系统英文语音。系统语音不可用时，可直接使用自己的英文 MP4。

```powershell
$demo = Join-Path work ("demo-win-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force $demo | Out-Null
Add-Type -AssemblyName System.Speech
$wav = Join-Path (Get-Location) "$demo/english.wav"
$video = Join-Path $demo "demo-win.mp4"
$speech = New-Object System.Speech.Synthesis.SpeechSynthesizer
$voice = $speech.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.TwoLetterISOLanguageName -eq 'en' } | Select-Object -First 1
if (-not $voice) { throw '未找到可用的英文语音，请安装英文语音或换用本地视频。' }
$speech.SelectVoice($voice.VoiceInfo.Name)
$speech.SetOutputToWaveFile($wav)
$speech.Speak("Hello. Today we will compare two different probability distributions.")
$speech.Dispose()
ffmpeg -nostdin -v error -f lavfi -i "color=c=0x29426a:s=480x270:r=25" -i $wav -af "aresample=48000,adelay=350:all=1,apad=pad_dur=0.6" -shortest -c:v libx264 -pix_fmt yuv420p -c:a aac -ar 48000 -ac 2 $video
uv run --locked --extra cpu videodub --device cpu run $video --speakers 1
```

合成示例的结果分别在 `outputs/demo-mac/` 和 `outputs/demo-win/`。它们只检查链路，不代表真实视频的听感；失败时请看[断点与排错](../docs/workflow.md#断点与排错)。
