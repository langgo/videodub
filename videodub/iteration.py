"""可选的版本归档与尝试记录。

Iteration 保存某一次生成的产物、输入快照和报告；普通运行不依赖版本目录。
CurrentOutput 继承记录逻辑，但将当前交付放在任务根目录。
"""

from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile
import re

from .project import digest, write_json


NEXT_BY_PHASE = {
    "fetch": "核对原片地址、下载权限和可访问性。没有取得指定原片前，测试片不能代替该样片验收。",
    "prepare": "检查原片音轨、分离结果以及说话人区间；定位失败时间码后重新识别。",
    "translate": "对照英文句段，修正译文、术语和中文读法，再继续配音。",
    "dub": "查看 `dubs.json` 中的失败句；修改译文长度或参考音片段，逐句重试，不截断语音。",
    "export": "核对导出失败阶段。复核句段或封装时长；如果已留下视频，把它视为未通过验证的草稿。",
    "verify": "按 `quality.json` 的失败项和时间码分段修复，再生成新版本复验。",
}


class Iteration:
    """可选归档的一次生成尝试，保存产物指纹、输入快照及结束状态。"""
    archived = True

    def __init__(self, path: Path, job: Path, command: str, source: str | None) -> None:
        self.path = path
        self.job = job.resolve()
        self.command = command
        self.source = source
        self.phase = "export" if command == "export" else "fetch"
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.artifacts: dict[str, str] = {}

    @classmethod
    def create(cls, root: Path, job: Path, command: str, source: str | None = None) -> "Iteration":
        root.mkdir(parents=True, exist_ok=True)
        previous = [int(p.name[1:]) for p in root.iterdir() if re.fullmatch(r"v[0-9]{3,}", p.name)]
        number = max(previous, default=0) + 1
        while True:
            path = root / f"v{number:03}"
            try:
                path.mkdir()
                result = cls(path, job, command, source)
                result.finish("running")
                return result
            except FileExistsError:
                number += 1

    def capture(self, path: Path) -> None:
        name = path.name
        ending = self.path / name
        if name in self.artifacts:
            if digest(path) != self.artifacts[name]:
                raise ValueError(f"iteration artifact changed during capture: {name}")
            return
        with NamedTemporaryFile(dir=self.path, prefix=".artifact-", delete=False) as file:
            temp = Path(file.name)
        try:
            copyfile(path, temp)
            fingerprint = digest(temp)
            ending.hardlink_to(temp)
            self.artifacts[name] = fingerprint
        finally:
            temp.unlink(missing_ok=True)

    def capture_input(self, name: str, content: bytes) -> None:
        # A snapshot must never overwrite the user's current script or checkpoint.
        if self.archived:
            with (self.path / name).open("xb") as file:
                file.write(content)
        self.artifacts[name] = sha256(content).hexdigest()

    def finish(self, status: str, *, errors: tuple[str, ...] = (), findings: tuple[dict, ...] = ()) -> None:
        finished = None if status == "running" else datetime.now(timezone.utc).isoformat()
        write_json(self.path / "attempt.json", {"version": self.path.name, "command": self.command,
                    "job": str(self.job), "source": self.source, "status": status, "phase": self.phase,
                    "started_at": self.started_at, "finished_at": finished,
                    "artifacts": self.artifacts, "errors": errors, "findings": findings})
        result = {"running": "运行中", "draft": "已生成，待审", "failed": "未通过或运行失败", "passed": "已通过验收"}[status]
        lines = [f"# {self.path.name} · {self.command}", "", f"- **状态**：{result}。",
                 f"- **阶段**：`{self.phase}`。", f"- **作业**：`{self.job}`。"]
        if self.source:
            lines.append(f"- **输入**：{self.source}")
        if self.artifacts:
            lines.extend(["- **已保存的产物**：", *(f"  - [{name}]({name})" for name in self.artifacts)])
        if "dubbed.mp4" not in self.artifacts:
            lines.append("- **视频**：本次未生成可保存的配音视频。")
        lines.extend(["", "## 当前问题", ""])
        lines.extend(f"- {' '.join(str(error).split())}" for error in errors)
        for issue in findings:
            key = issue.get("key", "pending")
            line_id = issue.get("id") or ", ".join(issue.get("lines", []))
            timing = issue.get("span", {})
            window = (f"（{timing.get('start_us', 0) / 1e6:.3f}–{timing.get('end_us', 0) / 1e6:.3f} s）"
                      if timing else "")
            lines.append(f"- `{key}`：{issue.get('kind', '待检查')} {line_id}{window}".rstrip())
        if not (errors or findings):
            lines.append("- 尚未整片听审；不能把草稿当作达标。" if status == "draft" else
                         "- 暂无已记录的问题。")
        lines.extend(["", "## 后续优化点", ""])
        if status == "draft":
            lines.append("- 整片对照原声听审，按项目中的 `docs/quality.md` 核对口播、音色、语调、背景和字幕；记录具体时间码。")
        elif status == "passed":
            lines.append("- 保留此基线。修改脚本、配音或封装后必须生成新版本并重新验收。" if self.archived else
                         "- 修改脚本、配音或封装后，重新导出并验收当前结果。")
        else:
            lines.append(f"- {NEXT_BY_PHASE[self.phase]}")
        (self.path / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
