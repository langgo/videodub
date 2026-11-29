"""独立配音环境中的 Qwen3-TTS 工作进程。

从 stdin 读取 JSON，向 stdout 返回 JSON；模型日志必须去 stderr。
模型和参考音提示跨请求复用，波形经临时文件交给主进程。
"""

from contextlib import contextmanager, redirect_stdout
from collections import OrderedDict
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import json
import os
import sys

if __package__:
    from .environment import inference_dtype, resolve_device
    from .progress import flush_native_stdio
else:
    from environment import inference_dtype, resolve_device
    from progress import flush_native_stdio


class VoicePromptCache:
    """缓存参考音编码，按模型、音频内容和参考文字识别同一提示。"""
    def __init__(self, *, max_entries: int = 32):
        if max_entries < 1:
            raise ValueError("prompt cache size must be positive")
        self.max_entries = max_entries
        self.prompts = OrderedDict()

    def get(self, model, reference: Path, ref_text: str):
        digest = sha256()
        with Path(reference).open("rb") as file:
            for block in iter(lambda: file.read(1 << 20), b""):
                digest.update(block)
        key = (id(model), digest.digest(), ref_text)
        if key not in self.prompts:
            import soundfile as sf

            ref, rate = sf.read(reference, dtype="float32", always_2d=True)
            self.prompts[key] = model.create_voice_clone_prompt(ref_audio=(ref.mean(axis=1), rate), ref_text=ref_text)
            if len(self.prompts) > self.max_entries:
                self.prompts.popitem(last=False)
        self.prompts.move_to_end(key)
        # 推理可能修改提示中的对象；每次返回副本，缓存本体保持可复用。
        return deepcopy(self.prompts[key])


def _timed_prompt(original, timing):
    """借用节奏参考的编码，但保留原参考音的说话人向量。"""
    return [replace(styled, ref_spk_embedding=base.ref_spk_embedding)
            for base, styled in zip(original, timing, strict=True)]


@contextmanager
def _native_stdout_to_stderr():
    try:
        descriptor = sys.stdout.fileno()
        saved = os.dup(descriptor)
    except (OSError, ValueError, AttributeError):
        yield
        return
    try:
        sys.stdout.flush()
        os.dup2(sys.stderr.fileno(), descriptor)
        yield
    finally:
        sys.stdout.flush()
        flush_native_stdio()
        os.dup2(saved, descriptor)
        os.close(saved)


def main(model_path: str, device: str) -> None:
    """逐条接收请求，懒加载一次模型，回送 JSON 状态及文件中的波形。"""
    protocol = sys.stdout
    model = None
    prompts = VoicePromptCache()
    for line in sys.stdin:
        try:
            request = json.loads(line)
            non_streaming_mode = request.get("non_streaming_mode", False)
            if type(non_streaming_mode) is not bool:
                raise ValueError("non_streaming_mode must be bool")
            with _native_stdout_to_stderr(), redirect_stdout(sys.stderr):
                # 同时处理 Python print 和原生库 stdout，保护外层 JSON 通信通道。
                import numpy as np
                import torch
                from qwen_tts import Qwen3TTSModel

                if model is None:
                    device = resolve_device(device)
                    dtype = inference_dtype(device)
                    if device == "cpu" and hasattr(torch, "get_num_threads") and hasattr(torch, "set_num_threads"):
                        threads = int(os.environ.get("VIDEODUB_TTS_CPU_THREADS", min(4, torch.get_num_threads())))
                        if not 1 <= threads <= 64:
                            raise ValueError("VIDEODUB_TTS_CPU_THREADS must be between 1 and 64")
                        torch.set_num_threads(threads)
                    model = Qwen3TTSModel.from_pretrained(model_path, device_map={"": device}, dtype=dtype,
                                                          attn_implementation="sdpa")
                torch.manual_seed(request["seed"])
                # 每条请求重设 seed，候选生成不依赖它此前排在哪个进程队列。
                limit = int(request.get("max_new_tokens", 2048))
                # Only a caller that supplies an explicit budget opts into runaway detection.
                # The default 2048 cap keeps the historical behaviour byte-for-byte.
                bounded = "max_new_tokens" in request
                with torch.inference_mode():
                    prompt = prompts.get(model, Path(request["reference"]), request["ref_text"])
                    if "timing_reference" in request:
                        timing = prompts.get(model, Path(request["timing_reference"]), request["ref_text"])
                        prompt = _timed_prompt(prompt, timing)
                    talker = model.model.talker if bounded else None
                    original_generate = talker.generate if bounded else None
                    captured = []

                    def record(*args, **kwargs):
                        result = original_generate(*args, **kwargs)
                        # Qwen passes inputs_embeds without input_ids, so sequences contains
                        # only generated tokens: [batch, new_tokens], not codec codebooks.
                        codes = result.sequences
                        if codes.ndim != 2 or codes.shape[0] != 1 or codes.shape[1] == 0:
                            raise RuntimeError("Qwen3-TTS returned an unexpected generation token shape")
                        eos = model.model.config.talker_config.codec_eos_token_id
                        if codes.shape[1] >= limit and int(codes[0, -1]) != eos:
                            # Reject before decoding incomplete codec frames into audio.
                            raise ValueError(f"Qwen3-TTS: {codes.shape[1]} frames without end of speech")
                        captured.append(True)
                        return result

                    if bounded:
                        # 临时拦截生成结果检查 EOS；finally 恢复原方法，不污染下一请求。
                        talker.generate = record
                    try:
                        options = {"non_streaming_mode": True} if non_streaming_mode else {}
                        waves, rate = model.generate_voice_clone(text=request["text"], language="Chinese",
                                                                voice_clone_prompt=prompt,
                                                                max_new_tokens=limit, **options)
                    finally:
                        if bounded:
                            talker.generate = original_generate
                    if bounded and not captured:
                        raise RuntimeError("Qwen3-TTS did not return generation tokens for validation")
            if len(waves) != 1:
                raise ValueError("expected one synthesized waveform")
            pcm = np.asarray(waves[0], dtype="<f4").reshape(-1)
            if not pcm.size or not np.isfinite(pcm).all():
                raise ValueError("empty or invalid synthesized waveform")
            Path(request["output"]).write_bytes(pcm.tobytes())
            result = {"sample_rate": int(rate)}
        except Exception as exc:
            result = {"error": str(exc) or type(exc).__name__}
        print(json.dumps(result), file=protocol, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
