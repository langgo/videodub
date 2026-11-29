from pathlib import Path
from subprocess import Popen, PIPE, TimeoutExpired
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import re


class VoiceRuntimeError(RuntimeError):
    """The worker environment or protocol failed, rather than a voice-quality candidate."""


class VoiceFrameBudgetError(ValueError):
    """A candidate exhausted the codec frame budget without ending speech."""


MAX_CODEC_FRAMES = 2048
CODEC_EOS_TOKEN = 2150


def frame_budget(window_us: int) -> int:
    """Upper bound on codec frames for one candidate; runaway generations are discarded, never trimmed."""
    if type(window_us) is not int or window_us <= 0:
        raise ValueError("timing window must be a positive integer")
    # Twice the window at 12.5 codec frames per second, plus two seconds of headroom.
    estimate = (window_us * 25 + 999_999) // 1_000_000 + 25
    return max(80, min(MAX_CODEC_FRAMES, estimate))


def retryable_runtime_issue(text: str) -> bool:
    lower = text.casefold()
    return any(value in lower for value in ("out of memory", "cuda unavailable", "mps 不可用", "cuda 不可用",
                                           "缺少 qwen3-tts", "配音进程", "tts python", "runtime unavailable"))


class VoiceProcess:
    def __init__(self, command: list[str]) -> None:
        self.process = Popen(command, stdin=PIPE, stdout=PIPE, text=True, encoding="utf-8")

    def synthesize(self, text: str, reference: Path, ref_text: str, output: Path, seed: int,
                   max_new_tokens: int = MAX_CODEC_FRAMES, *, timing_reference: Path | None = None,
                   non_streaming_mode: bool = False) -> int:
        if type(non_streaming_mode) is not bool:
            raise ValueError("non_streaming_mode must be bool")
        if not 1 <= max_new_tokens <= MAX_CODEC_FRAMES:
            raise ValueError("max_new_tokens must be between 1 and the codec frame cap")
        request = {"text": text, "reference": str(reference.resolve()), "ref_text": ref_text,
                   "output": str(output.resolve()), "seed": seed, "max_new_tokens": int(max_new_tokens)}
        if timing_reference is not None:
            request["timing_reference"] = str(timing_reference.resolve())
        if non_streaming_mode:
            request["non_streaming_mode"] = True
        stream, reply = self.process.stdin, self.process.stdout
        try:
            stream.write(json.dumps(request) + "\n")
            stream.flush()
            line = reply.readline()
        except (BrokenPipeError, OSError) as exc:
            raise VoiceRuntimeError("Qwen3-TTS 配音进程已停止，请检查独立的配音环境。") from exc
        if not line:
            raise VoiceRuntimeError("Qwen3-TTS 配音进程退出，没有返回语音。")
        try:
            result = json.loads(line)
        except ValueError as exc:
            raise VoiceRuntimeError("Qwen3-TTS 配音进程返回无效响应。") from exc
        if result.get("error"):
            error = str(result['error'])
            lowered = error.casefold()
            # Translate the worker's EOS rejection at the protocol boundary, without treating it as audio.
            if re.fullmatch(r"(?:qwen3-tts: )?\d+ frames without end of speech", lowered):
                raise VoiceFrameBudgetError(f"Qwen3-TTS: {error}")
            if "empty or invalid synthesized waveform" in lowered:
                raise ValueError(f"Qwen3-TTS: {error}")
            raise VoiceRuntimeError(f"Qwen3-TTS: {error}")
        rate = result.get("sample_rate")
        if not isinstance(rate, int) or rate <= 0 or not output.is_file():
            raise VoiceRuntimeError("Qwen3-TTS 没有生成有效音频。")
        return rate

    def close(self) -> None:
        try:
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass
            try:
                self.process.wait(timeout=3)
            except TimeoutExpired:
                self.process.kill()
                self.process.wait()
        finally:
            self.process.stdout.close()


class VoicePool:
    """Independent persistent workers, with serial requests on each JSON pipe."""

    def __init__(self, commands: list[list[str]]):
        if not commands:
            raise ValueError("voice pool needs at least one process")
        self.clients = []
        self.executors = []
        self.closed = False
        try:
            for command in commands:
                self.clients.append(VoiceProcess(command))
                self.executors.append(ThreadPoolExecutor(max_workers=1, thread_name_prefix="videodub-voice"))
        except BaseException:
            self.close(cancel=True)
            raise

    def synthesize(self, *args, **kwargs):
        if self.closed:
            raise VoiceRuntimeError("voice pool is closed")
        try:
            return self.executors[0].submit(self.clients[0].synthesize, *args, **kwargs).result()
        except (KeyboardInterrupt, VoiceRuntimeError):
            self.close(cancel=True)
            raise

    @contextmanager
    def prefetch(self, jobs):
        if self.closed:
            raise VoiceRuntimeError("voice pool is closed")
        futures = []
        try:
            for i, (function, args) in enumerate(jobs):
                slot = i % len(self.clients)
                futures.append(self.executors[slot].submit(function, self.clients[slot], *args))
            yield futures
        except (KeyboardInterrupt, VoiceRuntimeError):
            self.close(cancel=True)
            raise
        finally:
            # A caller may reject a candidate early; finish writes before deleting its folder.
            try:
                for future in futures:
                    try:
                        future.result()
                    except Exception:
                        pass
            except KeyboardInterrupt:
                self.close(cancel=True)
                raise

    def close(self, *, cancel=False):
        if self.closed:
            return
        self.closed = True
        for executor in self.executors:
            executor.shutdown(wait=False, cancel_futures=True)
        if cancel:
            for client in self.clients:
                if client.process.poll() is None:
                    client.process.terminate()
        try:
            for client in self.clients:
                client.close()
        finally:
            for executor in self.executors:
                executor.shutdown(wait=True, cancel_futures=True)
