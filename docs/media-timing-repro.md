# 可变帧率封装复现

**画面逐帧相同，不代表视频等长。** 用 FFmpeg 8.1 生成 22 帧的 H.264 合成视频，视频时基为 `1/90000`，原音轨有起始偏移。

## 对照结果

| 产物 | 视频轨时长（时基单位） | 容器时长 | 相对 PTS 与帧哈希 |
| --- | ---: | ---: | --- |
| 原片 | 180000 | 2.000000 秒 | 基线 |
| 直接复制视频流、替换音频 | 183600 | 2.040000 秒 | 与原片一致 |
| 保留 PTS/DTS 并限制尾部包长 | 180000 | 2.000000 秒 | 与原片一致 |

- 最后一帧在 `176400` 开始、持续 `3600`，应在 `180000` 结束。
- 一个名义包长为 `10800` 的包使默认封装把视频轨写到了 `183600`。
- 不能只写 `setts=duration=…`：它会改变 B 帧时码。需要同时保留 `pts=PTS:dts=DTS`。

## 复现命令

脚本只在临时目录生成媒体。`180000` 仅适用于本例；通用流程应读取源轨与时基，并复核导出结果。

```bash
set -e
scratch=$(mktemp -d)
cd "$scratch"
ffmpeg -v error -f lavfi -i 'testsrc2=duration=2:size=160x90:rate=25' \
  -itsoffset 0.280 -f lavfi -i 'sine=frequency=510:sample_rate=48000:duration=1.2' \
  -vf "select='not(mod(n,3))+not(mod(n,7))'" -fps_mode vfr \
  -c:v libx264 -video_track_timescale 90000 -c:a aac source.mp4
ffmpeg -v error -i source.mp4 -f lavfi -i 'sine=frequency=630:sample_rate=48000:duration=2' \
  -map 0:v:0 -map 1:a:0 -c:v copy -video_track_timescale 90000 -c:a aac default.mp4
ffmpeg -v error -i source.mp4 -f lavfi -i 'sine=frequency=630:sample_rate=48000:duration=2' \
  -map 0:v:0 -map 1:a:0 -c:v copy -video_track_timescale 90000 \
  -bsf:v 'setts=pts=PTS:dts=DTS:duration=min(DURATION\,180000-PTS)' -c:a aac bounded.mp4
for stem in source default bounded; do
  printf '\n%s\n' "$stem"
  ffprobe -v error -select_streams v:0 \
    -show_entries stream=time_base,start_pts,duration_ts,nb_frames:format=duration \
    -of compact "$stem.mp4" | tee "$stem.duration"
  ffprobe -v error -select_streams v:0 -show_frames \
    -show_entries frame=pts,duration -of csv "$stem.mp4" > "$stem.pts"
  ffmpeg -v error -i "$stem.mp4" -map 0:v:0 -fps_mode passthrough -f framemd5 "$stem.hashes"
done
cmp source.pts default.pts
cmp source.hashes default.hashes
! cmp -s source.duration default.duration
cmp source.duration bounded.duration
cmp source.pts bounded.pts
cmp source.hashes bounded.hashes
```
