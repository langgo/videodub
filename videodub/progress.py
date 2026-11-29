"""逐行进度与作用域日志，保留终端滚动历史。

ProgressSession 保存控制台描述符，把第三方输出导向 runtime.log；
业务进度使用保留的控制台通道，退出时恢复重定向和心跳状态。
"""

from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
from contextvars import ContextVar
from collections import deque
from datetime import datetime
from pathlib import Path
from subprocess import CalledProcessError
from threading import Event, RLock, Thread
from time import monotonic
import logging
import os
import re
import sys
import traceback


_current = ContextVar("videodub_progress", default=None)


def flush_native_stdio():
    import ctypes

    try:
        flush = ctypes.CDLL("ucrtbase" if os.name == "nt" else None).fflush
        flush.argtypes = (ctypes.c_void_p,)
        flush(None)
    except (OSError, AttributeError):
        pass


def _redirect_handler(handler, stream):
    handler.acquire()
    try:
        previous = handler.stream
        flush = vars(handler).get("flush")
        handler.setStream(stream)
        # Transformers binds flush directly to stderr instead of using StreamHandler.flush.
        if getattr(flush, "__self__", None) is previous and getattr(flush, "__name__", None) == "flush":
            handler.flush = stream.flush
    finally:
        handler.release()


class _Console:
    def __init__(self, stream):
        self.stream = stream
        self.encoding = getattr(stream, "encoding", None) or "utf-8"
        self.cancel = Event()
        self.closed = False
        try:
            self.descriptor = os.dup(stream.fileno())
        except (OSError, ValueError, AttributeError):
            self.descriptor = None

    def isatty(self):
        return os.isatty(self.descriptor) if self.descriptor is not None else self.stream.isatty()

    def write(self, text, *, once=False):
        if self.closed or self.cancel.is_set():
            return False
        if self.descriptor is None:
            self.stream.write(text)
            self.stream.flush()
            return True
        if os.name == "nt" and self.isatty():
            # Keep Unicode console output even when CRT descriptors are redirected.
            import ctypes
            import msvcrt
            from ctypes import wintypes

            write = ctypes.WinDLL("kernel32", use_last_error=True).WriteConsoleW
            write.argtypes = (wintypes.HANDLE, wintypes.LPCWSTR, wintypes.DWORD,
                              ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID)
            count = wintypes.DWORD()
            if not write(msvcrt.get_osfhandle(self.descriptor), text,
                         len(text.encode("utf-16-le")) // 2, ctypes.byref(count), None):
                raise OSError(ctypes.get_last_error(), "cannot write to console")
            return True
        blocking = None
        try:
            try:
                blocking = os.get_blocking(self.descriptor)
                os.set_blocking(self.descriptor, False)
            except (OSError, AttributeError):
                # Emergency shutdown must not block on an unsupported pipe.
                if once:
                    return False
            data = memoryview(text.encode(self.encoding, errors="replace"))
            while data and not self.cancel.is_set():
                try:
                    count = os.write(self.descriptor, data[:4096])
                except BlockingIOError:
                    if once or self.cancel.wait(.05):
                        return False
                    continue
                if not count:
                    return False
                data = data[count:]
            return not data
        finally:
            if blocking is not None:
                try:
                    os.set_blocking(self.descriptor, blocking)
                except OSError:
                    pass

    def close(self):
        self.cancel.set()
        if self.descriptor is not None and not self.closed:
            os.close(self.descriptor)
        self.closed = True


def _time(seconds):
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}" if hours else f"{minutes:02}:{seconds:02}"


def issue_reason(text: str) -> str:
    lower = text.casefold()
    if "out of memory" in lower:
        return "模型运行内存不足"
    if "qwen3-tts:" in lower or "配音进程" in text:
        return "配音模型运行失败"
    if "tempo" in lower or "boundary budget" in lower:
        return "语音时长未能适配原对白窗口"
    if "boundary errors" in lower or "alignment" in lower:
        return "语音位置未通过对齐检查"
    if "numeric" in lower or "technical terms" in lower:
        return "改写未能保留数字或术语"
    if "silence" in lower or "invalid audio" in lower:
        return "生成语音无效"
    return "配音候选未通过检查"


def error_summary(error: BaseException) -> str:
    issues = getattr(error, "issues", None)
    if isinstance(issues, dict):
        if getattr(error, "remaining", False):
            return f"仍有 {len(issues)} 句配音需返工；未重复计算原失败记录。请修改译稿，或用 --retry-failed 显式重试。"
        return f"本轮 {len(issues)} 句配音需返工；已就绪的配音和检查点保留，详见 dubs.json。"
    if isinstance(error, KeyboardInterrupt):
        return "已中断，已保存的文件和检查点保留。"
    text = str(error).strip() or type(error).__name__
    if "different source" in text:
        return "任务目录已绑定其它视频，请用 --job 指定新的目录。"
    if "--cookies-from-browser requires" in text:
        return "--cookies-from-browser 只适用于直接 YouTube 视频链接，本地文件无需此参数。"
    if isinstance(error, FileNotFoundError):
        return f"找不到输入或必要文件：{error.filename or text}"
    if isinstance(error, CalledProcessError):
        return f"外部处理命令失败（退出码 {error.returncode}），详细错误已写入运行日志。"
    if "source video must be a file" in text:
        return "输入必须是视频文件，不能是目录。"
    if "dubbing has unresolved" in text or "dubbing is missing" in text:
        return "存在未就绪或过期的配音，请先处理 dubs.json，再导出视频。"
    return " ".join(text.split())[:220]


class ProgressSession:
    """进度与日志的生命周期作用域；第三方噪音写日志，摘要留在原控制台。"""
    def __init__(self, log_path: Path, *, verbose: bool = False):
        self.log_path = log_path.absolute()
        self.verbose = verbose
        self.lock = RLock()
        self.stop = Event()
        self.state = None
        self.last_text = ""
        self.last_emit = 0.0
        self.tail_buffer = ""
        self.thread = None

    def __enter__(self):
        self.stack = ExitStack()
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self.log = self.stack.enter_context(self.log_path.open("a", encoding="utf-8", buffering=1))
            start = self.log.tell()
            original_out, original_err = sys.stdout, sys.stderr
            self.original_error = original_err
            self.console, self.errors = _Console(original_out), _Console(original_err)
            self.stack.callback(self.console.close)
            self.stack.callback(self.errors.close)
            flush_native_stdio()
            for stream in (original_out, original_err):
                stream.flush()
                try:
                    descriptor = stream.fileno()
                    saved = os.dup(descriptor)
                except (OSError, ValueError, AttributeError):
                    continue
                self.stack.callback(os.close, saved)
                self.stack.callback(os.dup2, saved, descriptor)
                os.dup2(self.log.fileno(), descriptor)
            self.stack.enter_context(redirect_stdout(self.log))
            self.stack.enter_context(redirect_stderr(self.log))
            loggers = [logging.getLogger(), *(x for x in logging.Logger.manager.loggerDict.values()
                                              if isinstance(x, logging.Logger))]
            for handler in {h for logger in loggers for h in logger.handlers}:
                if isinstance(handler, logging.StreamHandler) and handler.stream in (original_out, original_err):
                    self.stack.callback(_redirect_handler, handler, handler.stream)
                    _redirect_handler(handler, self.log)
            token = _current.set(self)
            self.stack.callback(_current.reset, token)
            self.reader = self.stack.enter_context(self.log_path.open("r", encoding="utf-8", errors="replace"))
            self.reader.seek(start)
            self._log(f"开始运行 pid={os.getpid()}")
            self.message(f"详细日志：{self.log_path}")
            self.thread = Thread(target=self._heartbeat, name="videodub-progress", daemon=True)
            self.thread.start()
            return self
        except BaseException:
            self.stop.set()
            self.stack.close()
            raise

    def _log(self, text):
        self.log.write(f"{datetime.now().isoformat(timespec='seconds')} [videodub] {text}\n")

    def message(self, text, *, error=False):
        with self.lock:
            (self.errors if error else self.console).write(str(text) + "\n")
            self._log(str(text))

    def phase(self, name, index=1, total=1):
        with self.lock:
            self._finish_phase()
            self.state = {"name": name, "index": index, "steps": total, "started": monotonic(),
                          "current": None, "total": None, "unit": "", "detail": "", "ready": None,
                          "project_total": None, "failed": None, "status": "", "task": None,
                          "task_started": None, "task_finished": None, "detail_started": monotonic(),
                          "rate_samples": deque(maxlen=8), "rate_current": 0, "rate_time": None}
            self.state.update(work_current=0, work_total=None)
            self.last_text = ""
            self._draw(force=True)

    def update(self, current, total, *, unit="", detail="", ready=None, project_total=None, failed=None, warning=False,
               task=None, task_done=False, reused=False, work_total=None, lenient=None):
        with self.lock:
            if self.state is None:
                self.phase("处理任务")
            now = monotonic()
            if work_total is not None:
                self.state["work_total"] = work_total
            if lenient is not None:
                self.state["lenient"] = lenient
            if current > self.state["rate_current"]:
                delta = current - self.state["rate_current"]
                if not reused and self.state["rate_time"] is not None:
                    elapsed = now - self.state["rate_time"]
                    if elapsed > .01:
                        self.state["rate_samples"].append(elapsed / delta)
                if not reused:
                    self.state["work_current"] += delta
                self.state["rate_time"] = None if reused else now
                self.state["rate_current"] = current
            if task is not None and task != self.state["task"]:
                self.state.update(task=task, task_started=now, task_finished=None)
            if task_done and self.state["task"] is not None:
                self.state["task_finished"] = now
            if detail != self.state["detail"]:
                self.state["detail_started"] = now
            self.state.update(current=current, total=total, unit=unit, detail=detail, ready=ready,
                              project_total=project_total, failed=failed)
            self._log(self._text())
            self._draw(force=current in (0, total) or warning or total <= 10)

    def detail(self, text):
        with self.lock:
            if self.state is None:
                self.phase("处理任务")
            previous = self.state["detail"]
            if text != previous:
                self.state["detail_started"] = monotonic()
            self.state["detail"] = text
            self._log(text)
            self._draw(force=self.state["total"] is None)
            return previous

    def _eta(self):
        state = self.state
        if not state["total"] or len(state["rate_samples"]) < 2:
            return "预计剩余：估算中"
        remaining = (state["work_total"] - state["work_current"] if state["work_total"] is not None
                     else state["total"] - state["current"])
        seconds = sum(state["rate_samples"]) / len(state["rate_samples"]) * max(0, remaining)
        return "预计剩余约 " + _time(seconds)

    def _text(self):
        state, now = self.state, monotonic()
        text = f"[{state['index']}/{state['steps']}] {state['name']}"
        if state["total"]:
            text += (" 本轮 " if state["ready"] is not None else " ") + f"{state['current']}/{state['total']}{state['unit']}"
            text += f" ({state['current'] / state['total']:.0%})"
        if state["ready"] is not None:
            text += f" | 就绪 {state['ready']}/{state['project_total']} | 需返工 {state['failed'] or 0}"
            if state.get("lenient"):
                text += f" | 最佳候选 {state['lenient']}"
        text += f" | 用时 {_time(now - state['started'])}"
        if state["status"]:
            return text + f" | {state['status']}"
        if state["task"] is not None:
            end = state['task_finished'] if state['task_finished'] is not None else now
            text += f" | 当前任务 {state['task']} {_time(end - state['task_started'])}"
        if state["detail"]:
            text += " | " + " ".join(state["detail"].split())
            text += f"（操作 {_time(now - state['detail_started'])}）"
        if state["total"] and state["current"] < state["total"]:
            text += f" | {self._eta()}"
        return text

    def _draw(self, *, force=False):
        if self.state is None:
            return
        text, now = self._text(), monotonic()
        if text != self.last_text and (force or now - self.last_emit >= 10):
            self.console.write(text + "\n")
            self.last_text, self.last_emit = text, now

    def _finish_phase(self, *, failed=False):
        if self.state is not None:
            self.state["status"] = "失败" if failed else "处理结束" if self.state["failed"] else "完成"
            self._draw(force=True)
            self._log(self._text())
            self.state = None

    def complete(self, *, failed=False):
        with self.lock:
            self._finish_phase(failed=failed)

    def _tail(self, *, final=False):
        if not self.verbose:
            return
        self.log.flush()
        self.tail_buffer += self.reader.read()
        lines = self.tail_buffer.splitlines(keepends=True)
        self.tail_buffer = ""
        for i, line in enumerate(lines):
            if i == len(lines) - 1 and not line.endswith(("\n", "\r")) and not final:
                self.tail_buffer = line
            elif "[videodub]" not in line:
                self.console.write(re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", line).replace("\r", "\n"))

    def _heartbeat(self):
        while not self.stop.wait(1):
            with self.lock:
                self._draw()
                self._tail()

    def __exit__(self, kind, error, tb):
        acquired = False
        try:
            # 先取消控制台写出并停止心跳，再限时拿锁；中断不能卡在进度渲染上。
            self.stop.set()
            self.console.cancel.set()
            if self.thread is not None:
                self.thread.join(timeout=1)
            acquired = self.lock.acquire(timeout=.25)
            if acquired and not isinstance(error, KeyboardInterrupt):
                self.console.cancel.clear()
                self._finish_phase(failed=error is not None)
            if error is not None:
                traceback.print_exception(kind, error, tb, file=self.log)
                if isinstance(error, CalledProcessError):
                    command = error.cmd[0] if isinstance(error.cmd, (list, tuple)) else str(error.cmd).split()[0]
                    if Path(command).name.lower() not in ("yt-dlp", "yt-dlp.exe"):
                        # stdout may contain raw PCM or other machine data.
                        detail = error.stderr
                        if detail:
                            if isinstance(detail, bytes):
                                detail = detail.decode("utf-8", errors="replace")
                            self.log.write(f"\nCaptured stderr:\n{detail}\n")
                summary = "处理失败：" + error_summary(error)
                self.errors.write(("\n" if isinstance(error, KeyboardInterrupt) else "") + summary + "\n", once=True)
                self.errors.write(f"请查看详细日志：{self.log_path}\n", once=True)
                self._log(summary)
            flush_native_stdio()
            if acquired and not isinstance(error, KeyboardInterrupt):
                self._tail(final=True)
            self.log.flush()
        except BaseException:
            self.stop.set()
            self.console.cancel.set()
            raise
        finally:
            if acquired:
                self.lock.release()
            self.console.cancel.set()
            loggers = [logging.getLogger(), *(x for x in logging.Logger.manager.loggerDict.values()
                                              if isinstance(x, logging.Logger))]
            for handler in {h for logger in loggers for h in logger.handlers}:
                if isinstance(handler, logging.StreamHandler) and handler.stream is self.log:
                    _redirect_handler(handler, self.original_error)
            self.stack.close()
        return False


def message(text, *, error=False):
    session = _current.get()
    if session is not None:
        session.message(text, error=error)
    else:
        print(text, file=sys.stderr if error else sys.stdout, flush=True)


def progress(current, total, **kwargs):
    session = _current.get()
    if session is not None:
        session.update(current, total, **kwargs)


def phase(name, index=1, total=1):
    session = _current.get()
    if session is not None:
        session.phase(name, index, total)


def done(*, failed=False):
    session = _current.get()
    if session is not None:
        session.complete(failed=failed)


@contextmanager
def activity(text):
    """为当前长操作设置可读标签和耗时；没有进度会话时直接执行上下文。"""
    session = _current.get()
    state, previous, previous_started = None, None, None
    if session is not None:
        with session.lock:
            if session.state is None:
                session.phase("处理任务")
            state = session.state
            previous, previous_started = state["detail"], state["detail_started"]
            session.detail(text)
    try:
        yield
    except KeyboardInterrupt:
        if session is not None:
            # Release a heartbeat blocked in a verbose pipe before acquiring
            # its lock to restore the operation, then let session cleanup run.
            session.stop.set()
            session.console.cancel.set()
        raise
    finally:
        if session is not None:
            with session.lock:
                if session.state is state:
                    state.update(detail=previous, detail_started=previous_started)
                    session._draw()
