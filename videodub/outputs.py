"""默认任务命名和当前交付文件的管理。

普通运行直接交付到任务根目录；CurrentOutput 记录捕获的产物和指纹。
替代视频尚未生成时，失败尝试需要保留上一次交付。
"""

from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile
import re

from .iteration import Iteration
from .project import digest, read_json, video_title


def task_name(name: str) -> str:
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")
    if not name:
        raise ValueError("the video name cannot be used as a task directory")
    if re.match(r"^(CONIN\$|CONOUT\$|CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³]) *(?:\.|$)", name, re.IGNORECASE):
        name = "_" + name
    # Leave room for filesystem limits while preserving complete UTF-8 characters.
    return name.encode("utf-8")[:240].decode("utf-8", errors="ignore").rstrip(" .")


def default_job(source: str, *, cookies_from_browser: str | None = None) -> Path:
    if "://" in source:
        name = video_title(source, cookies_from_browser=cookies_from_browser)
    else:
        if cookies_from_browser is not None:
            raise ValueError("--cookies-from-browser requires a direct YouTube video URL")
        supplied = Path(source)
        path = supplied.resolve(strict=True)
        if not path.is_file():
            raise ValueError("the source video must be a file")
        name = supplied.stem
    return (Path("outputs") / task_name(name)).absolute()


class CurrentOutput(Iteration):
    """任务根目录的当前交付，复用 Iteration 的记录格式，但不创建版本子目录。"""

    archived = False

    DELIVERABLES = ("dubbed.mp4", "en.srt", "zh.srt", "alignment.json", "render.json", "quality.json")
    RUNTIME_LOG = Path("logs/runtime.log")
    _WRITTEN_FILES = DELIVERABLES + ("source.json", "download.json", "segments.json", "dubs.json",
                                     "prepare-failure.json", "review.json", "attempt.json", "export.json", "REPORT.md")

    @classmethod
    def check_source_path(cls, job: Path, source: Path) -> None:
        """Keep the original media out of files this job writes, including file aliases."""
        source = source.resolve()
        if not source.is_file():
            return
        for name in (*cls._WRITTEN_FILES, cls.RUNTIME_LOG):
            target = job / name
            if target.exists() and target.samefile(source):
                raise ValueError(f"source video conflicts with a task file ({name}); choose a different --job directory")

    @classmethod
    def create(cls, job: Path, command: str, source: str | None = None) -> "CurrentOutput":
        job = job.resolve()
        job.mkdir(parents=True, exist_ok=True)
        result = cls(job, job, command, source)
        result._previous_video = (job / "dubbed.mp4").is_file() and (job / "attempt.json").is_file()
        # A failed attempt without a replacement video must leave the prior result recoverable.
        if not (job / "attempt.json").is_file():
            result.finish("running")
        return result

    def capture(self, path: Path) -> None:
        name = path.name
        fingerprint = digest(path)
        if name in self.artifacts:
            if self.artifacts[name] != fingerprint:
                raise ValueError(f"current artifact changed during capture: {name}")
            return
        ending = self.path / name
        if path.resolve() != ending.resolve():
            with NamedTemporaryFile(dir=self.path, prefix=".artifact-", delete=False) as file:
                temp = Path(file.name)
            try:
                copyfile(path, temp)
                if digest(temp) != fingerprint:
                    raise ValueError(f"current artifact changed during copy: {name}")
                temp.replace(ending)
            finally:
                temp.unlink(missing_ok=True)
        self.artifacts[name] = fingerprint
        if name == "dubbed.mp4":
            # The previous manifest stops describing current files only when video is replaced.
            (self.path / "export.json").unlink(missing_ok=True)

    def finish(self, status: str, *, errors: tuple[str, ...] = (), findings: tuple[dict, ...] = ()) -> None:
        """封存本轮结果；未生成替代视频的失败尝试保留先前交付。"""
        if status != "running":
            if "dubbed.mp4" not in self.artifacts and self._previous_video:
                return
            for name in self.DELIVERABLES:
                if name not in self.artifacts:
                    (self.path / name).unlink(missing_ok=True)
        super().finish(status, errors=errors, findings=findings)

    @classmethod
    def refresh_quality(cls, job: Path, status: str, *, errors: tuple[str, ...] = (),
                        findings: tuple[dict, ...] = ()) -> None:
        """Refresh the current delivery's judgment while preserving its original artifact hashes."""
        job = job.resolve()
        path = job / "attempt.json"
        if not path.is_file():
            return
        record = read_json(path)
        if record["job"] != str(job):
            raise ValueError("current attempt belongs to a different job")
        result = cls(job, job, record["command"], record.get("source"))
        result.started_at = record["started_at"]
        result.phase = "verify"
        result.artifacts = {**record["artifacts"], "quality.json": digest(job / "quality.json")}
        # Reverification changes the judgment, not the files captured by the sealed generation.
        Iteration.finish(result, status, errors=errors, findings=findings)
