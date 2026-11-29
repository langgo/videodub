"""本地模型适配层，统一识别、对齐、翻译、配音和声学评分接口。

LocalModels 按需加载模型；磁盘权重缓存与内存模型缓存是两回事。
TTS 通过 tts_process 调用独立 Python 环境，保持依赖版本隔离。
"""

from dataclasses import dataclass
from collections import OrderedDict
from contextlib import contextmanager
from functools import cached_property
from html import escape, unescape
from pathlib import Path
import os
import json
from subprocess import CalledProcessError, DEVNULL, Popen, run
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.request import urlopen
import re
import shutil
import signal
import sys

from .environment import inference_dtype, resolve_device, voice_python, voice_worker_count
from .media import CHANNELS, SAMPLE_RATE, _ffmpeg, _wav_length
from .project import Line, Turn, digest, read_json
from .prosody import PitchProfile, mono_samples, pitch_profile
from .progress import activity, progress
from .source_words import AlignedWord
from .symbols import (clean_translation as _clean_translation, explicit_source_decimals,
                      complete_decimal_prefix, normalized_source_decimals, preserves_decimals,
                      protected_math_source, TranslationQualityError, target_text as _target_text)
from .timeline import Span
from .tts_process import MAX_CODEC_FRAMES, VoicePool, VoiceRuntimeError


@dataclass(frozen=True)
class ModelRevision:
    repo: str
    revision: str


ASR = ModelRevision("Qwen/Qwen3-ASR-0.6B-hf", "7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c")
ALIGNER = ModelRevision("Qwen/Qwen3-ForcedAligner-0.6B-hf", "c07281df297b9905d24a508279258cccf987a064")
TRANSLATOR = ModelRevision("tencent/HY-MT1.5-1.8B", "dbad03788f49709801014c95d481a514c272ca52")
REWRITER = ModelRevision("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
TTS = ModelRevision("Qwen/Qwen3-TTS-12Hz-0.6B-Base", "5d83992436eae1d760afd27aff78a71d676296fc")
SEGMENTATION = ModelRevision("csukuangfj/sherpa-onnx-pyannote-segmentation-3-0", "9403a6902bb58e3d5ae8c7e77c3422de279db2e0")
SEPARATOR = "hdemucs_high_trained.pt"
SEPARATOR_URL = f"https://download.pytorch.org/torchaudio/models/{SEPARATOR}"
SEPARATOR_RATE = 44_100
SEPARATOR_STEMS = ("drums", "bass", "other", "vocals")
EMBEDDING = "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
EMBEDDING_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/" + EMBEDDING

MODEL_NAMES = {ASR.repo: "英语识别", ALIGNER.repo: "语音对齐", TRANSLATOR.repo: "中文翻译",
               REWRITER.repo: "译句改写", TTS.repo: "中文配音"}

REWRITE_STRATEGIES = {
    "shorten": (
        "压缩助词和套话，用简洁的口语动词。",
        "去掉可省略的修饰语、主语和连接词，只保留核心信息。",
        "用并列短句，逐词对应英语关键词。",
        "像字幕一样精炼，用最短的中文口语表达。",
    ),
}
REWRITE_EXAMPLES = {
    "shorten": "英语原句：This is the result we got from the experiment.\n现有中文稿：这就是我们从实验当中得到的结果。（15 字）\n"
               "目标约 10 字的改写：这就是实验得到的结果。",
}


def _offline() -> bool:
    return os.environ.get("HF_HUB_OFFLINE", "").strip().upper() in ("1", "ON", "YES", "TRUE")


def _estimate_vocals(samples, predict, *, width: int, context: int):
    import numpy as np

    if samples.ndim != 2 or not samples.shape[1] or width <= 0 or context < 0:
        raise ValueError("invalid separation input or window")
    measured = np.empty_like(samples)
    total = samples.shape[1]
    for start in range(0, total, width):
        end = min(start + width, total)
        first, last = max(0, start - context), min(total, end + context)
        block = samples[:, first:last]
        output = predict(block)
        if output.shape != block.shape or not np.isfinite(output).all():
            raise ValueError("PyTorch separation returned invalid or misaligned samples")
        measured[:, start:end] = output[:, start - first:end - first]
    return measured


def _write_float_pcm(samples, rate: int, output: Path, *, frames: int | None = None) -> None:
    import numpy as np

    pcm = np.asarray(samples, dtype="<f4")
    if pcm.ndim != 2 or not pcm.size or not np.isfinite(pcm).all():
        raise ValueError("audio is empty or invalid")
    args = ["ffmpeg", "-nostdin", "-v", "error", "-f", "f32le", "-ar", str(rate),
            "-ac", str(pcm.shape[0]), "-i", "-"]
    if frames is not None:
        args += ["-af", f"aresample={SAMPLE_RATE},apad=whole_len={frames},atrim=end_sample={frames}"]
    args += ["-ar", str(SAMPLE_RATE), "-ac", str(CHANNELS), "-c:a", "pcm_s16le", str(output)]
    run(args, input=pcm.T.tobytes(), capture_output=True, check=True)



def _terminology(text: str, glossary: dict[str, str]) -> str:
    applicable = [f"{en} 翻译成 {zh}" for en, zh in glossary.items() if en.casefold() in text.casefold()]
    return "参考术语：\n" + "\n".join(applicable) + "\n\n" if applicable else ""


def _source_values(text: str) -> str:
    values = explicit_source_decimals(text)
    return ('英文原句中的小数（保留数值、正负号、顺序和重复项，不补上下文的数字）：'
            + '、'.join(values) + '。\n') if values else ''


def _plain_translation_prompt(text: str, glossary: dict[str, str]) -> str:
    return (_terminology(text, glossary)
            + '将以下文本翻译为简体中文，注意只需要输出翻译后的结果，不要额外解释：\n\n' + text)


def mandarin_prompt(text: str, *, before: str, after: str, glossary: dict[str, str]) -> str:
    """只把当前原句送入翻译模型；before 仅供程序接续明确的跨句小数。"""
    text = complete_decimal_prefix(text, before)
    # A valid target wrapper does not prove that the model translated this cue:
    # nearby sentences can replace its meaning. Keep context out of the model
    # input; only the bounded decimal-prefix helper may complete split numbers.
    return _plain_translation_prompt(text, glossary)


class LocalModels:
    """把第三方模型差异封装为任务层统一接口。

    同一对象内的 cached_property 按需加载和复用权重；不是全局模型单例。
    磁盘模型缓存、特征缓存与 TTS 子进程提示缓存分别解决不同的重复开销。
    """
    def __init__(self, cache: Path, *, speakers: int = -1, device: str = "auto", tts_python: Path | None = None,
                 tts_workers: int | None = None) -> None:
        if speakers == 0 or speakers < -1:
            raise ValueError("speakers must be -1 (automatic) or a positive number")
        self.cache = cache.resolve()
        self.speakers = speakers
        self.requested_device = device
        self.tts_python = voice_python(tts_python)
        self.requested_tts_workers = tts_workers

    @cached_property
    def device(self) -> str:
        return resolve_device(self.requested_device)

    @cached_property
    def voice_workers(self) -> int:
        return voice_worker_count(self.device, self.requested_tts_workers)

    @property
    def _dtype(self):
        return inference_dtype(self.device)

    @property
    def identity(self) -> str:
        models = (ASR, ALIGNER, SEGMENTATION)
        return f"torch-v1:{self.device};" + ";".join(f"{item.repo}@{item.revision}" for item in models) + f";{SEPARATOR};{EMBEDDING};speakers={self.speakers}"

    def _snapshot(self, model: ModelRevision) -> Path:
        """获取固定模型版本的缓存路径；离线模式只查本地，缺失时不下载。"""
        from huggingface_hub import snapshot_download

        with activity(f"检查{MODEL_NAMES.get(model.repo, model.repo)}模型缓存，缺失时下载"):
            return Path(snapshot_download(model.repo, revision=model.revision, cache_dir=self.cache / "hub",
                                          local_files_only=_offline(),
                                          allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model",
                                                          "*.tiktoken", "*.jinja"], max_workers=4))

    def download(self, *, include_tts: bool = True) -> None:
        specs = (ASR, ALIGNER, TRANSLATOR, TTS, REWRITER) if include_tts else (ASR, ALIGNER, TRANSLATOR)
        total = len(specs) + 3
        progress(0, total, unit="模型", detail="检查模型缓存")
        for i, spec in enumerate(specs, 1):
            self._snapshot(spec)
            progress(i, total, unit="模型", detail=f"{MODEL_NAMES[spec.repo]}权重已就绪")
        self._speaker_paths()
        progress(len(specs) + 2, total, unit="模型", detail="说话人模型已就绪")
        self._separator_weights()
        progress(total, total, unit="模型", detail="所有模型权重已就绪")

    def _separator_weights(self) -> Path:
        import torch

        path = self.cache / "separator" / SEPARATOR
        if not path.is_file():
            if _offline():
                raise ValueError("缺少分轨权重；请先联网运行 videodub models。")
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(SEPARATOR_URL, str(path))
        return path

    def _speaker_paths(self) -> tuple[Path, Path]:
        from huggingface_hub import hf_hub_download

        offline = _offline()
        diar = Path(hf_hub_download(SEGMENTATION.repo, "model.onnx", revision=SEGMENTATION.revision,
                                    cache_dir=self.cache / "hub", local_files_only=offline))
        models = self.cache / "speaker"
        embed = models / EMBEDDING
        if not embed.is_file():
            if offline:
                raise ValueError("缺少说话人声纹权重；请先联网运行 videodub models。")
            models.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=models, prefix=".speaker-", delete=False) as out:
                temp = Path(out.name)
                try:
                    with urlopen(EMBEDDING_URL, timeout=60) as incoming:
                        shutil.copyfileobj(incoming, out)
                    out.close()
                    temp.replace(embed)
                finally:
                    temp.unlink(missing_ok=True)
        return diar, embed

    def diarize(self, audio: Path) -> list[Turn]:
        diar, embed = self._speaker_paths()
        with TemporaryDirectory(prefix="videodub-diarize-") as folder:
            output = Path(folder) / "turns.json"
            command = [sys.executable, "-m", "videodub.diarize_worker", str(audio), str(diar), str(embed),
                       str(self.speakers), str(output)]
            # Sherpa-ONNX can hold the GIL throughout inference. Wait in the CLI instead
            # and reap the worker (and any active FFmpeg decoder) on interruption.
            with Popen(command, stdin=DEVNULL, start_new_session=os.name != "nt") as child:
                try:
                    status = child.wait()
                except KeyboardInterrupt:
                    if os.name == "nt":
                        child.kill()
                    else:
                        try:
                            os.killpg(child.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    child.wait()
                    raise
            if status:
                raise CalledProcessError(status, command)
            return [Turn(item["speaker"], Span(**item["span"])) for item in read_json(output)["turns"]]

    def separate(self, audio: Path, vocals: Path, background: Path) -> None:
        import numpy as np
        import torch
        from torchaudio.models import hdemucs_high

        expected = _wav_length(audio)
        result = run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(audio), "-ar", str(SEPARATOR_RATE),
                      "-ac", "2", "-f", "f32le", "-"], check=True, capture_output=True)
        samples = np.frombuffer(result.stdout, dtype="<f4").reshape(-1, 2).T.copy()
        model = hdemucs_high(sources=list(SEPARATOR_STEMS))
        model.load_state_dict(torch.load(self._separator_weights(), map_location="cpu", weights_only=True))
        model.eval().to(self.device)

        def predict(block):
            signal = torch.from_numpy(block).to(self.device)
            with torch.inference_mode():
                output = model(signal.unsqueeze(0))[0, SEPARATOR_STEMS.index("vocals")]
            return output.float().cpu().numpy()

        speech = _estimate_vocals(samples, predict, width=8 * SEPARATOR_RATE, context=SEPARATOR_RATE)
        _write_float_pcm(speech, SEPARATOR_RATE, vocals, frames=expected)
        _write_float_pcm(samples - speech, SEPARATOR_RATE, background, frames=expected)

    def _load_transformer(self, spec: ModelRevision, factory, processor):
        with activity(f"加载{MODEL_NAMES.get(spec.repo, spec.repo)}模型（{self.device.upper()}）"):
            model_path = str(self._snapshot(spec))
            model = factory.from_pretrained(model_path, dtype=self._dtype, device_map={"": self.device}, trust_remote_code=False)
            return model.eval(), processor.from_pretrained(model_path, trust_remote_code=False)

    @cached_property
    def _asr(self):
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        return self._load_transformer(ASR, AutoModelForMultimodalLM, AutoProcessor)

    @cached_property
    def _aligner(self):
        from transformers import AutoModelForTokenClassification, AutoProcessor

        return self._load_transformer(ALIGNER, AutoModelForTokenClassification, AutoProcessor)

    @property
    def source_asr_batch_size(self) -> int:
        return 4 if self.device == "mps" else 1

    def _transcribe_audio(self, audio, language: str) -> list[str]:
        import torch

        model, processor = self._asr
        inputs = processor.apply_transcription_request(audio=audio, language=language)
        inputs = inputs.to(model.device, model.dtype)
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=512, do_sample=False)
        return [text.strip() for text in processor.decode(output[:, inputs["input_ids"].shape[1]:],
                                                          return_format="transcription_only")]

    def transcribe(self, audio: Path, language: str = "English") -> str:
        return self._transcribe_audio(mono_samples(audio, 16_000), language)[0]

    def transcribe_many(self, clips: list[Path]) -> list[str]:
        if len(clips) <= 1:
            return [self.transcribe(clip) for clip in clips]
        return self._transcribe_audio([mono_samples(clip, 16_000) for clip in clips], "English")

    def _audio_feature(self, kind: str, audio: Path, compute, *parameters):
        # Byte identity also covers a temporary path being rewritten in place.
        # Features are small; bounding this cache avoids retaining every cue in a long video.
        """按音频内容及任务参数缓存特征，文件同名但内容变化时重新计算。"""
        cache = self.__dict__.setdefault('_audio_features', OrderedDict())
        key = (kind, digest(audio), *parameters)
        if key not in cache:
            cache[key] = compute()
            if len(cache) > 128:
                cache.popitem(last=False)
        cache.move_to_end(key)
        return cache[key]

    def align_words(self, audio: Path, text: str, language: str) -> list[AlignedWord]:
        """返回相对传入音频的词级微秒时间；全片窗口偏移由 source_words 等调用方补上。"""
        return list(self._audio_feature('alignment', audio,
                                       lambda: tuple(self._align_words(audio, text, language)), text, language))

    def _align_words(self, audio: Path, text: str, language: str) -> list[AlignedWord]:
        import torch

        if not text.strip():
            raise ValueError("forced alignment requires transcribed text")
        model, processor = self._aligner
        inputs, words = processor.prepare_forced_aligner_inputs(audio=mono_samples(audio, 16_000),
                                                               transcript=text, language=language)
        inputs = inputs.to(model.device, model.dtype)
        with torch.inference_mode():
            output = model(**inputs)
        hits = processor.decode_forced_alignment(logits=output.logits, input_ids=inputs["input_ids"], word_lists=words,
                                                  timestamp_token_id=model.config.timestamp_token_id)[0]
        result = [AlignedWord(item["text"], round(item["start_time"] * 1_000_000), round(item["end_time"] * 1_000_000))
                  for item in hits if item["text"].strip()]
        if not result:
            raise ValueError(f"no {language} speech alignment returned")
        return result

    def align(self, audio: Path, text: str, language: str) -> Span:
        words = self.align_words(audio, text, language)
        return Span(words[0].start_us, words[-1].end_us)

    @cached_property
    def _translator(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._release_text_runtime('_rewriter')
        return self._load_transformer(TRANSLATOR, AutoModelForCausalLM, AutoTokenizer)

    def _release_text_runtime(self, name: str) -> None:
        # 翻译与改写不同时持有权重，降低当前模型对象的常驻内存开销。
        if self.__dict__.pop(name, None) is not None:
            import gc

            gc.collect()

    @staticmethod
    def _decode_text(runtime, prompt: str, max_tokens: int) -> str:
        import torch

        model, tokenizer = runtime
        tokens = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True,
                                               return_tensors="pt", return_dict=True, enable_thinking=False).to(model.device)
        with torch.inference_mode():
            output = model.generate(**tokens, max_new_tokens=max_tokens, do_sample=False, repetition_penalty=1.05)
        return tokenizer.decode(output[0, tokens["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def _generate_text(self, prompt: str) -> str:
        return self._decode_text(self._translator, prompt, 512)

    def _recover_numeric_translation(self, source: str, result: str, glossary: dict[str, str]) -> str:
        expected = explicit_source_decimals(source)
        if expected and re.search(r'\bpoint\s+point\b', source, re.IGNORECASE):
            raise TranslationQualityError('ambiguous decimal in source transcription; needs source audio recovery')
        masked, expressions = protected_math_source(source)
        if expressions:
            prompt = (_terminology(source, glossary) + '将以下英文翻译为简体中文。'
                      '完整保留每个[[VDMATH数字]]标记，顺序和数量不变。只输出完整译文。\n\n' + masked)
            raw = self._generate_text(prompt)
            result = _target_text(raw) or _clean_translation(raw)
            if re.findall(r'\[\[VDMATH\d+\]\]', result) != list(expressions):
                raise TranslationQualityError('translation changed a protected math marker')
            for marker, expression in expressions.items():
                result = result.replace(marker, expression)
            if '[[VDMATH' in result:
                raise TranslationQualityError('translation contains an unknown protected math marker')
        if not preserves_decimals(result, expected):
            # Spoken "point four" is often mistaken for outline item four. Render
            # its unambiguous numeric span, keeping the complete sentence and operators.
            raw = self._generate_text(_plain_translation_prompt(normalized_source_decimals(source), glossary))
            result = _target_text(raw) or _clean_translation(raw)
            if not preserves_decimals(result, expected):
                raise TranslationQualityError(f'translation changes a source decimal after numeric recovery: {expected}')
        return result

    def retranslate_audio_for_window(self, line: Line, audio: Path, target_units: int,
                                    *, glossary: dict[str, str]) -> str:
        from difflib import SequenceMatcher
        import logging

        source = self.transcribe(audio, 'English').strip()
        comparable = lambda text: ' '.join(re.findall(r'[a-z0-9]+', text.casefold()))
        if (not source or SequenceMatcher(None, comparable(line.en), comparable(source)).ratio() < .8
                or not preserves_decimals(normalized_source_decimals(source), explicit_source_decimals(line.en))):
            raise ValueError('source audio recovery changes explicit decimals or too much source text')
        logging.getLogger(__name__).info('%s source audio retranscription: %s', line.id, source)
        return self.translate(source, before='', after='', glossary=glossary)

    def translate(self, text: str, *, before: str, after: str, glossary: dict[str, str]) -> str:
        """单句翻译返回纯中文文本；当前原句与适用术语是模型输入边界。"""
        text = complete_decimal_prefix(text, before)
        prompt = mandarin_prompt(text, before=before, after=after, glossary=glossary)
        raw = self._generate_text(prompt)
        result = _target_text(raw) or _clean_translation(raw)
        if result:
            return self._recover_numeric_translation(text, result, glossary)
        # Reject prompt labels and malformed wrappers before retrying the source.
        prompt = _plain_translation_prompt(text, glossary)
        return self._recover_numeric_translation(text, _clean_translation(self._generate_text(prompt)), glossary)

    @property
    def translation_batch_size(self) -> int:
        return 8

    def translate_many(self, requests: list[dict]) -> list[str]:
        """批量生成后逐行清洗、保护数字，并返回项目接口约定的 target 封装。"""
        import torch
        from transformers import RepetitionPenaltyLogitsProcessor

        if not requests:
            return []
        model, tokenizer = self._translator
        conversations = [[{"role": "user", "content": mandarin_prompt(
            row["text"], before=row["before"], after=row["after"], glossary=row["glossary"])}] for row in requests]
        tokens = tokenizer.apply_chat_template(conversations, tokenize=True, padding=True, add_generation_prompt=True,
                                               return_tensors="pt", return_dict=True, enable_thinking=False,
                                               tokenizer_kwargs={"padding_side": "left"}).to(model.device)
        width = tokens["input_ids"].shape[1]
        left_padding = width - tokens["attention_mask"].sum(dim=1)
        with torch.inference_mode():
            output = model.generate(**tokens, max_new_tokens=512, do_sample=False, repetition_penalty=1.0,
                                    logits_processor=[RepetitionPenaltyLogitsProcessor(1.05, prompt_ignore_length=left_padding)])
        values = [row.strip() for row in tokenizer.batch_decode(output[:, width:], skip_special_tokens=True)]
        for i, request in enumerate(requests):
            source = complete_decimal_prefix(request['text'], request['before'])
            text = _target_text(values[i]) or _clean_translation(values[i])
            text = self._recover_numeric_translation(source, text, request['glossary'])
            # The project batch interface expects wrapped rows; the translation
            # model itself only receives the source, without formatting examples.
            values[i] = '<target>' + escape(text, quote=False) + '</target>'
        return values

    @property
    def voice_identity(self) -> str:
        return f"torch-v1:{self.device};" + ";".join(f"{m.repo}@{m.revision}" for m in (TTS, ASR, ALIGNER, REWRITER))

    @cached_property
    def _rewriter(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._release_text_runtime('_translator')
        return self._load_transformer(REWRITER, AutoModelForCausalLM, AutoTokenizer)

    def rewrite_for_window(self, line: Line, target_units: int, *, direction: str, attempt: int) -> str:
        if direction == 'expand':
            # A small model can fill time by inventing explanations even when
            # the prompt asks it to preserve facts. Return no variant so the
            # caller uses pauses, punctuation and full-text source recovery.
            return ''
        # Greedy decoding repeats itself when only the target number changes, so
        # every attempt uses a different rewriting strategy and a worked example.
        style = REWRITE_STRATEGIES[direction][attempt % len(REWRITE_STRATEGIES[direction])]
        anchored = bool(line.zh.strip() and line.zh.strip() != line.zh_spoken.strip())
        facts = (f'原始中文事实：{line.zh}\n' if anchored else '')
        constraint = ('以原始中文事实为准，删掉现有稿中原始事实未声明的推论或额外结论。'
                      '保留原始事实的每个数字、专业名词和英文字母。' if anchored else
                      '保留现有中文稿的每个事实、数字、专业名词和英文字母；')
        prompt = (f"改写以下中文配音稿，目标约 {target_units} 字（不计标点）。{style}\n"
                  + _source_values(line.en) +
                  "改写后的字数必须少于现有稿。"
                  + constraint + "不要增添事实，不要颠倒因果或肯否关系。"
                  "只输出一行简体中文配音，不要标题、引号、注释或解释。\n"
                  f"示例：\n{REWRITE_EXAMPLES[direction]}\n\n"
                  + facts +
                  f"现有中文稿：{line.zh_spoken}\n"
                  f"目标约 {target_units} 字的改写：")
        return self._decode_dubbing_draft(prompt, target_units)

    def retranslate_for_window(self, line: Line, target_units: int, *, before: str, after: str,
                               glossary: dict[str, str]) -> str:
        # Recover meaning with the translation model. Combining numeric notes,
        # context and a length target caused the small rewriter to output only digits.
        # Duration adaptation happens afterwards, using measured synthesized speech.
        """只从英文原句重译，不以失败中文稿为事实来源。

        保留 target_units 以统一恢复接口；翻译阶段不施加字数目标，时长适配随后处理。
        """
        source = complete_decimal_prefix(line.en, before)
        raw = self._generate_text(_plain_translation_prompt(source, glossary))
        result = (_target_text(raw) or _clean_translation(raw)).strip('“”"')
        return self._recover_numeric_translation(source, result, glossary)

    def _decode_dubbing_draft(self, prompt: str, target_units: int) -> str:
        result = self._decode_text(self._rewriter, prompt, min(256, max(48, target_units * 4 + 24)))
        text = (_target_text(result) or _clean_translation(result)).strip('“”"')
        return text if len(text.splitlines()) == 1 else ""

    def punctuate_for_speech(self, text: str) -> str:
        """让模型选择合法停顿位置的编号，再由程序插逗号，不让模型自由修改词句。"""
        from .readback_text import clause_pause_positions, punctuation_only
        positions = clause_pause_positions(text)
        if not positions:
            return text
        choices = '\n'.join(f'{i + 1}. {text[max(0, p-12):p]} | {text[p:min(len(text), p+12)]}'
                            for i, p in enumerate(positions))
        prompt = ('从以下已给出的中文朗读分界中选择适合稍作停顿的1到3个编号。只输出JSON整数数组，'
                  '例如[1,2]，不要改写原稿，不要输出说明。竖线表示可以加逗号的位置。\n'
                  f'原稿：{text}\n候选：\n{choices}\n编号数组：')
        raw = self._decode_dubbing_draft(prompt, len(text))
        try:
            chosen = json.loads(raw)
        except ValueError:
            chosen = None
        if (not isinstance(chosen, list) or not 1 <= len(chosen) <= 3
                or any(type(i) is not int or not 1 <= i <= len(positions) for i in chosen)):
            chosen = list(range(1, min(3, len(positions)) + 1))
        selected = []
        for p in sorted({positions[i - 1] for i in chosen}):
            if not selected or p - selected[-1] >= 8:
                selected.append(p)
        edited = text
        for p in reversed(selected):
            edited = edited[:p] + '，' + edited[p:]
        if not punctuation_only(text, edited):
            raise ValueError('pause selection changes the original words or numbers')
        return edited

    @cached_property
    def _tts(self):
        if not self.tts_python.is_file():
            raise VoiceRuntimeError("缺少 Qwen3-TTS Python；按 README 同步 runtimes/tts，或传入 --tts-python。")
        worker = Path(__file__).with_name("tts_worker.py")
        # 使用独立环境的解释器执行本项目 worker，而不是导入主环境的 qwen_tts。
        command = [str(self.tts_python), "-u", "-X", "utf8", str(worker), str(self._snapshot(TTS)), self.device]
        return VoicePool([command] * self.voice_workers)

    def synthesize(self, text: str, reference: Path, ref_text: str, output: Path, seed: int,
                   max_new_tokens: int = MAX_CODEC_FRAMES) -> None:
        self._synthesize_with(self._tts, text, reference, ref_text, output, seed, max_new_tokens)

    def synthesize_with_full_text(self, text: str, reference: Path, ref_text: str, output: Path, seed: int,
                                  max_new_tokens: int = MAX_CODEC_FRAMES) -> None:
        """使用同一文本和原声，尝试 Qwen 的完整文本生成模式。"""
        self._synthesize_with(self._tts, text, reference, ref_text, output, seed, max_new_tokens,
                              non_streaming_mode=True)

    def synthesize_with_timing_reference(self, text: str, reference: Path, ref_text: str, output: Path, seed: int,
                                         max_new_tokens: int, *, timing_reference: Path) -> None:
        self._synthesize_with(self._tts, text, reference, ref_text, output, seed, max_new_tokens,
                             timing_reference=timing_reference)

    def _synthesize_with(self, client, text: str, reference: Path, ref_text: str, output: Path, seed: int,
                         max_new_tokens: int = MAX_CODEC_FRAMES, *, timing_reference: Path | None = None,
                         non_streaming_mode: bool = False) -> None:
        """通过工作进程取得原始浮点波形，再转换为任务统一使用的 PCM WAV。"""
        if type(non_streaming_mode) is not bool:
            raise ValueError("non_streaming_mode must be bool")
        import numpy as np

        with TemporaryDirectory(prefix=".torch-voice-", dir=output.parent) as folder:
            raw = Path(folder) / "speech.f32"
            options = {"timing_reference": timing_reference} if timing_reference is not None else {}
            if non_streaming_mode:
                options["non_streaming_mode"] = True
            rate = client.synthesize(text, reference, ref_text, raw, seed, max_new_tokens, **options)
            # worker 写的是单声道浮点原始数据；最后再统一采样率、声道和 PCM16 格式。
            pcm = np.fromfile(raw, dtype="<f4")
            if pcm.size and np.isfinite(pcm).all():
                peak = float(np.max(np.abs(pcm)))
                if peak > 0.95:
                    pcm *= 0.95 / peak
            _write_float_pcm(pcm.reshape(1, -1), rate, output)

    @contextmanager
    def prefetch_synthesis(self, requests):
        if self.voice_workers == 1:
            yield None
            return
        with self._tts.prefetch([(self._synthesize_with, tuple(request)) for request in requests]) as futures:
            yield futures

    def close(self) -> None:
        process = self.__dict__.pop("_tts", None)
        if process is not None:
            process.close()

    @cached_property
    def _embedder(self):
        import sherpa_onnx as sherpa

        _, model = self._speaker_paths()
        return sherpa.SpeakerEmbeddingExtractor(sherpa.SpeakerEmbeddingExtractorConfig(model=str(model), num_threads=2))

    def _embedding(self, audio: Path):
        return self._audio_feature('embedding', audio, lambda: self._compute_embedding(audio), id(self._embedder))

    def _compute_embedding(self, audio: Path):
        from .prosody import mono_samples

        model = self._embedder
        stream = model.create_stream()
        stream.accept_waveform(16_000, mono_samples(audio, 16_000))
        stream.input_finished()
        return model.compute(stream) if model.is_ready(stream) else None

    def voice_similarity(self, ref_audio: Path, candidate: Path) -> float | None:
        import numpy as np

        a, b = self._embedding(ref_audio), self._embedding(candidate)
        if a is None or b is None:
            return None
        magnitude = float(np.linalg.norm(a) * np.linalg.norm(b))
        return float(np.dot(a, b) / magnitude) if magnitude > 0 else None

    def pitch_profile(self, audio: Path) -> PitchProfile | None:
        return self._audio_feature('pitch', audio, lambda: pitch_profile(audio))
