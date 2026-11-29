"""命令行调度层：参数解析、阶段顺序、进度和交付状态。

学习时从 main → _dispatch → _generation 阅读。
本模块组织流程，模型推理在 backends，配音恢复在 synthesis/grouping。
"""

from argparse import ArgumentParser, Namespace
from dataclasses import asdict
from pathlib import Path
import json
import os
import sys

from .backends import LocalModels
from .background import fork_background
from .environment import DEVICES, doctor, resolve_device, voice_worker_count
from .iteration import Iteration
from .outputs import CurrentOutput, default_job
from .project import (
    BROWSER_NAMES, check_source, digest, fetch, load_lines, load_source,
    prepare, read_json, save_lines, translate, validate_download_options, write_json,
)
from .quality import audit, review, review_template
from .synthesis import DubbingError, ExportInputs, MAX_TEMPO, dub, export, validate_resume
from .progress import ProgressSession, done, error_summary, message, phase, progress
from .clarity import recover_clarity
from .grouping import load_dubbing_lines, resolve_only, run_automerge


def _models(args: Namespace, *, speakers: int = -1) -> LocalModels:
    """根据命令参数创建模型适配器；权重加载由适配器按需执行。"""
    return LocalModels(args.model_cache, speakers=speakers, device=args.device, tts_python=args.tts_python,
                       tts_workers=args.tts_workers)


def _dub_job(args: Namespace, *, require_complete=False, **kwargs):
    """执行配音并回收工作进程。

    整片任务允许自动合段；指定 only/batch_size 时不扩大处理范围。
    require_complete 用于 run：配音完整后再进行原稿清晰度恢复。
    """
    models = _models(args)
    try:
        # 自动合段可能涉及邻句，因此只在整片运行时启用；局部重录保持选择边界。
        if require_complete or (kwargs.get('only') is None and kwargs.get('batch_size') is None):
            results = run_automerge(args.job, models, retry_failed=getattr(args, 'retry_failed', False),
                                   strict=getattr(args, 'strict', False), max_tempo=MAX_TEMPO)
        else:
            if 'only' in kwargs:
                kwargs['only'] = resolve_only(args.job, kwargs['only'])
            results = dub(load_dubbing_lines(args.job), args.job, models,
                          retry_failed=getattr(args, 'retry_failed', False),
                          strict=getattr(args, 'strict', False), max_tempo=MAX_TEMPO, **kwargs)
        checkpoint = read_json(args.job / "dubs.json")
        if require_complete and checkpoint["issues"]:
            raise DubbingError(checkpoint["issues"], remaining=True)
        if require_complete:
            recover_clarity(args.job, models)
        return results
    finally:
        close = getattr(models, "close", None)
        if close is not None:
            close()


def _translate_job(job: Path, models: LocalModels) -> None:
    """加载可选术语表，把译文写回任务；已经填写的译稿由 translate 保留。"""
    load_source(job)
    glossary_path = job / "glossary.json"
    glossary = read_json(glossary_path) if glossary_path.exists() else {}
    if any(not key.strip() or not isinstance(value, str) or not value.strip() for key, value in glossary.items()):
        raise ValueError("glossary.json must map English terms to non-empty Mandarin terms")
    save_lines(job, translate(load_lines(job), models, glossary=glossary))


def _generation(args: Namespace) -> int:
    """组织 run/export 的交付生命周期。

    先验证源片和恢复输入，再创建尝试记录；依次准备、翻译、配音、导出、复核。
    捕获的产物与输入快照一起写入记录，异常时保留已完成检查点。
    """
    source = args.source if args.command == "run" else None
    archived = args.iterations_dir is not None
    # 先完成不改任务的校验，避免无效输入影响已有交付记录。
    if source is not None:
        if "://" in source:
            validate_download_options(source, args.cookies_from_browser)
        elif args.cookies_from_browser is not None:
            raise ValueError("--cookies-from-browser requires a direct YouTube video URL")
        check_source(args.job, source)
    if getattr(args, "resume_from", None) is not None:
        validate_resume(args.job, args.resume_from)
    archive = Iteration.create(args.iterations_dir, args.job, args.command, source) if archived else None
    attempt = CurrentOutput.create(args.job, args.command, source)
    message(f"任务目录：{attempt.path}")
    if archive is not None:
        message(f"本次版本目录：{archive.path}")

    inputs = None

    def capture(path: Path) -> None:
        attempt.capture(path)
        # 视频首次发布时同时记录封存输入，不能用后来改过的稿件描述旧视频。
        if path.name == "dubbed.mp4" and inputs is not None and "segments.json" not in attempt.artifacts:
            for name, content in inputs.files():
                attempt.capture_input(name, content)
                if archive is not None:
                    archive.capture_input(name, content)
        if archive is not None:
            archive.capture(path)

    def finish(status: str, *, errors: tuple[str, ...] = (), findings: tuple[dict, ...] = ()) -> None:
        attempt.finish(status, errors=errors, findings=findings)
        if archive is not None:
            archive.phase = attempt.phase
            archive.finish(status, errors=errors, findings=findings)

    try:
        # 业务主线：下载（可选）→ 准备 → 翻译 → 配音 → 导出 → 技术复核。
        downloaded = args.command == "run" and "://" in source
        steps = 6 if downloaded else 5
        offset = 1 if downloaded else 0
        if args.command == "run":
            if "://" in source:
                phase("下载原视频", 1, steps)
                local = fetch(source, args.job, cookies_from_browser=args.cookies_from_browser)
            else:
                local = Path(source)
            attempt.phase = "prepare"
            phase("准备音轨与英文时间轴", 1 + offset, steps)
            local.resolve(strict=True)
            models = _models(args, speakers=args.speakers)
            message(f"推理设备：{str(getattr(models, 'device', args.device)).upper()}")
            prepare(local, args.job, models)
            del models
            attempt.phase = "translate"
            phase("中文翻译", 2 + offset, steps)
            _translate_job(args.job, _models(args))
            attempt.phase = "dub"
            phase("中文配音", 3 + offset, steps)
            _dub_job(args, require_complete=True)
        attempt.phase = "export"
        phase("导出视频与字幕", 4 + offset if args.command == "run" else 1, steps if args.command == "run" else 2)
        inputs = ExportInputs.read(args.job)
        # 导出与回调共用同一份输入快照，字幕读回也绑定该版本。
        output = export(args.job, _models(args), inputs=inputs, save_video=capture,
                        resume_from=getattr(args, "resume_from", None), save_readback=capture)
        for name in ("dubbed.mp4", "en.srt", "zh.srt", "alignment.json", "render.json"):
            capture(output / name)
        inputs.check_current(args.job)
        write_json(args.job / "export.json", {"path": ".", "render_sha256": digest(args.job / "render.json")})
        attempt.phase = "verify"
        phase("技术检查", 5 + offset if args.command == "run" else 2, steps if args.command == "run" else 2)
        report = audit(args.job)
        progress(len(report.technical), len(report.technical), unit="项", detail="核对画面、片长、语音位置和字幕")
        capture(args.job / "quality.json")
        finish(report.status, errors=report.errors, findings=report.findings)
        done(failed=report.status == "failed")
        status = {"draft": "技术检查通过，待人工听审", "passed": "验收通过", "failed": "检查未通过"}[report.status]
        message(f"输出目录：{attempt.path}（{status}，详见 REPORT.md）")
        if archive is not None:
            message(f"已归档：{archive.path}")
        # run 的成功表示已生成草稿；人工听审是否通过仍看 report.status。
        return 2 if report.status == "failed" else 0
    except (Exception, KeyboardInterrupt) as exc:
        for name in ("segments.json", "dubs.json"):
            path = args.job / name
            if name not in attempt.artifacts and path.is_file():
                capture(path)
        finish("failed", errors=(str(exc) or "运行被中断",))
        raise


def _dispatch(args: Namespace) -> int:
    """把已经解析的子命令分派到业务函数，返回命令退出码。"""
    if args.command == "doctor":
        return doctor(download=args.download, device=args.device, tts_python=args.tts_python)
    if args.command == "fetch":
        phase("下载原视频")
        output = fetch(args.url, args.job, cookies_from_browser=args.cookies_from_browser)
        done()
        message(f"原视频：{output}")
    elif args.command == "models":
        phase("准备模型")
        _models(args).download(include_tts=not args.without_tts)
        done()
        message(f"模型缓存已就绪：{args.model_cache}")
    elif args.command == "prepare":
        phase("准备音轨与英文时间轴")
        lines = prepare(args.source, args.job, _models(args, speakers=args.speakers))
        done()
        message(f"已准备 {len(lines)} 句英文：{args.job / 'segments.json'}")
    elif args.command == "background":
        phase("生成背景音候选")
        fork_background(args.job, args.output, speech=args.speech, rnnoise_model=args.rnnoise_model)
        done()
        message(f"候选作业：{args.output}（背景待整片听审）")
    elif args.command == "translate":
        phase("中文翻译")
        _translate_job(args.job, _models(args))
        done()
        message(f"待校对双语脚本：{args.job / 'segments.json'}")
    elif args.command == "dub":
        phase("中文配音")
        results = _dub_job(args, only=set(args.only) if args.only else None, batch_size=args.batch_size)
        lines = load_dubbing_lines(args.job)
        checkpoint = read_json(args.job / "dubs.json")
        done(failed=bool(checkpoint['issues']))
        lenient = sum("best_effort" in result.notes for result in results)
        message(f"就绪 {len(results)}/{len(lines)}；未尝试 {len(checkpoint['pending'])}；需返工 {len(checkpoint['issues'])}"
                + (f"；其中 {lenient} 句按最佳候选放置，导出后请在报告中复核" if lenient else ""))
    elif args.command in ("run", "export"):
        return _generation(args)
    elif args.command == "review-template":
        print(json.dumps(review_template(args.job), ensure_ascii=False, indent=2))
    elif args.command in ("verify", "review"):
        report = audit(args.job) if args.command == "verify" else review(args.job, args.review_json)
        CurrentOutput.refresh_quality(args.job, report.status, errors=report.errors, findings=report.findings)
        print(json.dumps(asdict(report), ensure_ascii=False, indent=2))
        return {"passed": 0, "failed": 2, "draft": 3}[report.status]
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI 总入口：参数校验 → 日志作用域 → 分派 → 退出码与环境恢复。"""
    if sys.platform == "win32":
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure") and not stream.isatty():
                stream.reconfigure(encoding="utf-8")
    parser = ArgumentParser(prog="videodub", description="本地英文视频转中文配音与双语字幕。")
    parser.add_argument("--device", choices=DEVICES, default="auto", help="PyTorch 设备：Mac 自动优先 MPS，其它环境优先 CUDA，否则 CPU")
    parser.add_argument("--offline", action="store_true", help="只使用已缓存的本地模型；输入必须是本地视频")
    parser.add_argument("--tts-python", type=Path, help="Qwen3-TTS 独立环境的 Python 路径")
    parser.add_argument("--model-cache", type=Path, default=Path(".cache/huggingface"))
    parser.add_argument("--iterations-dir", type=Path, help="可选：按版本归档每次尝试；默认只保存当前结果")
    parser.add_argument("--verbose", action="store_true", help="同时在终端显示原始诊断日志")
    parser.add_argument("--tts-workers", type=int, help="CPU 配音进程数 1–4；默认按内存选择，MPS/CUDA 使用 1")
    cmds = parser.add_subparsers(dest="command", required=True)
    preflight = cmds.add_parser("doctor", help="检查工具、PyTorch 设备和配音环境，不下载模型")
    preflight.add_argument("--download", action="store_true", help="另检查 URL 下载所需的 yt-dlp 和 Deno")
    start = cmds.add_parser("run", help="从网址或本地文件生成中文视频，默认保存当前结果")
    start.add_argument("source")
    start.add_argument("--job", type=Path, help="任务目录，默认 outputs/<视频名称>")
    start.add_argument("--speakers", type=int, default=-1, help="可选：已知说话人数，默认自动检测")
    start.add_argument("--retry-failed", action="store_true", help="重试失败句和未达标的最佳候选，保留原音频")
    start.add_argument("--strict", action="store_true",
                       help="每句都必须落在时长和对齐阈值内，否则中止；默认按最接近的候选出片并在报告中标记")
    get = cmds.add_parser("fetch", help="用 yt-dlp 下载单个原视频")
    get.add_argument("url")
    get.add_argument("--job", type=Path, help="下载目录，默认 outputs/<视频标题>")
    for cmd in (start, get):
        cmd.add_argument("--cookies-from-browser", choices=BROWSER_NAMES, metavar="BROWSER",
                         help="只在明确指定时使用该浏览器的 YouTube 登录态，不保存 Cookie")
    prep = cmds.add_parser("prepare", help="提取音轨，分离背景，识别并对齐英文")
    prep.add_argument("source", type=Path)
    prep.add_argument("--job", type=Path, help="任务目录，默认 outputs/<视频名称>")
    prep.add_argument("--speakers", type=int, default=-1, help="可选：已知说话人数，默认自动检测")
    bed = cmds.add_parser("background", help="以源词时间窗生成独立候选背景作业")
    bed.add_argument("--job", type=Path, required=True, help="已有原始词时间轴的准备作业")
    bed.add_argument("--output", type=Path, required=True, help="尚未创建的候选作业目录")
    estimate = bed.add_mutually_exclusive_group(required=True)
    estimate.add_argument("--speech", type=Path, help="已和源样本对齐的语音 PCM")
    estimate.add_argument("--rnnoise-model", type=Path, help="本地 RNNoise 模型文件")
    tx = cmds.add_parser("translate", help="翻译未填写的句段，保留人工修改")
    tx.add_argument("--job", type=Path, required=True)
    dubbing = cmds.add_parser("dub", help="按说话人参考音色逐句合成")
    dubbing.add_argument("--job", type=Path, required=True)
    dubbing.add_argument("--retry-failed", action="store_true", help="重试失败句和未达标的最佳候选，保留原音频")
    dubbing.add_argument("--strict", action="store_true", help="时长或对齐不达标时记为失败，不按最佳候选放置")
    selection = dubbing.add_mutually_exclusive_group()
    selection.add_argument("--only", action="append", metavar="ID", help="只重生成指定句，可重复传入")
    selection.add_argument("--batch-size", type=int, metavar="N", help="处理下一组未尝试的句，保留已记录的失败")
    deliver = cmds.add_parser("export", help="导出带中文配音的草稿和实测双语字幕")
    deliver.add_argument("--job", type=Path, required=True)
    deliver.add_argument("--resume-from", type=Path, help="校验并复用同一作业已归档的 MP4，重新读回字幕")
    verify = cmds.add_parser("verify", help="重查成片、字幕与人工审核状态")
    verify.add_argument("--job", type=Path, required=True)
    template = cmds.add_parser("review-template", help="输出绑定当前成片的待填写审核单")
    template.add_argument("--job", type=Path, required=True)
    acceptance = cmds.add_parser("review", help="提交整片审听结论，再次运行质量门禁")
    acceptance.add_argument("--job", type=Path, required=True)
    acceptance.add_argument("--review-json", type=Path, required=True)
    models = cmds.add_parser("models", help="下载本地模型权重")
    models.add_argument("--without-tts", action="store_true")
    args = parser.parse_args(argv)
    session = None
    offline_vars = ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE')
    previous_env = {name: os.environ.get(name) for name in offline_vars} if args.offline else {}
    try:
        if args.offline:
            for name in offline_vars:
                os.environ[name] = '1'
            if args.command == 'fetch' or (args.command == 'run' and '://' in args.source):
                raise ValueError('离线模式需要本地视频；请先下载视频，再使用 --offline run。')
        if args.tts_workers is not None:
            if not 1 <= args.tts_workers <= 4:
                raise ValueError("--tts-workers must be between 1 and 4")
            if args.command in ("run", "dub"):
                voice_worker_count(resolve_device(args.device), args.tts_workers)
        if args.command in ("run", "fetch"):
            source = args.url if args.command == "fetch" else args.source
            if args.command == "fetch" or "://" in source:
                validate_download_options(source, args.cookies_from_browser)
            elif args.cookies_from_browser is not None:
                raise ValueError("--cookies-from-browser requires a direct YouTube video URL")
        if args.command in ("run", "prepare", "fetch") and args.job is None:
            source = args.url if args.command == "fetch" else str(args.source)
            args.job = default_job(source, cookies_from_browser=getattr(args, "cookies_from_browser", None))
        if args.command == "prepare":
            if not args.source.resolve(strict=True).is_file():
                raise ValueError("the source video must be a file")
            CurrentOutput.check_source_path(args.job, args.source)
        elif args.command == "run" and "://" not in args.source:
            CurrentOutput.check_source_path(args.job, Path(args.source))
        if args.command in ("run", "fetch", "prepare", "background", "translate", "dub", "export", "verify", "review"):
            manifest_path = args.job / "source.json"
            if manifest_path.is_file():
                bound_source = read_json(manifest_path).get("source_path")
                if isinstance(bound_source, str):
                    CurrentOutput.check_source_path(args.job, Path(bound_source))
        if args.command in ("run", "fetch", "prepare", "background", "translate", "dub", "export", "models"):
            log_path = (args.model_cache if args.command == "models" else args.job) / CurrentOutput.RUNTIME_LOG
            with ProgressSession(log_path, verbose=args.verbose) as session:
                return _dispatch(args)
        return _dispatch(args)
    except KeyboardInterrupt:
        if session is None:
            message("已中断。", error=True)
        return 130
    except Exception as exc:
        if session is None:
            message("处理失败：" + error_summary(exc), error=True)
        return 1
    finally:
        for name, value in previous_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
