from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

from videodub.tts_process import VoiceFrameBudgetError, VoiceProcess, VoiceRuntimeError, frame_budget


class BudgetTests(TestCase):
    def test_budget_scales_with_window_and_stays_within_upstream_cap(self):
        self.assertEqual(frame_budget(2_640_000), 91)
        self.assertEqual(frame_budget(100_000), 80)
        self.assertEqual(frame_budget(300_000_000), 2048)

    def test_budget_rejects_invalid_windows(self):
        for value in (0, -1, 1.5, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                frame_budget(value)


class VoiceProcessTests(TestCase):
    def test_request_carries_the_frame_budget_and_worker_can_reject_unfinished_speech(self):
        worker = '''
import json, pathlib, sys
for line in sys.stdin:
    request = json.loads(line)
    if request.get("max_new_tokens") != 91:
        print(json.dumps({"error": "budget missing"}), flush=True); continue
    if request["text"] == "runaway":
        print(json.dumps({"error": "Qwen3-TTS: 91 frames without end of speech"}), flush=True); continue
    if request["text"] == "empty":
        print(json.dumps({"error": "empty or invalid synthesized waveform"}), flush=True); continue
    pathlib.Path(request["output"]).write_bytes(b"audio")
    print(json.dumps({"sample_rate": 24000}), flush=True)
'''
        with TemporaryDirectory() as temp:
            output = Path(temp) / "speech.f32"
            child = VoiceProcess([sys.executable, '-u', '-c', worker])
            try:
                self.assertEqual(child.synthesize('ok', Path('ref.wav'), 'reference', output, 1, max_new_tokens=91), 24000)
                self.assertEqual(output.read_bytes(), b"audio")
                output.unlink()
                with self.assertRaisesRegex(VoiceFrameBudgetError, "without end of speech"):
                    child.synthesize('runaway', Path('ref.wav'), 'reference', output, 2, max_new_tokens=91)
                self.assertFalse(output.exists())
                with self.assertRaisesRegex(ValueError, "invalid synthesized waveform") as error:
                    child.synthesize('empty', Path('ref.wav'), 'reference', output, 3, max_new_tokens=91)
                self.assertNotIsInstance(error.exception, VoiceFrameBudgetError)
                self.assertEqual(child.synthesize('ok', Path('ref.wav'), 'reference', output, 4, max_new_tokens=91), 24000)
            finally:
                child.close()

    def test_process_reuses_child_and_passes_unicode_paths(self):
        worker = '''
import json, os, pathlib, sys
for line in sys.stdin:
    request = json.loads(line)
    pathlib.Path(request["output"]).write_text(request["text"] + str(os.getpid()), encoding="utf-8")
    print(json.dumps({"sample_rate": 24000}), flush=True)
'''
        with TemporaryDirectory() as temp:
            output = Path(temp) / "配音.f32"
            child = VoiceProcess([sys.executable, '-u', '-c', worker])
            try:
                self.assertEqual(child.synthesize('测试', Path('参考音.wav'), 'reference', output, 123), 24000)
                first = output.read_text(encoding='utf-8')
                child.synthesize('再次', Path('参考音.wav'), 'reference', output, 456)
                self.assertEqual(output.read_text(encoding='utf-8'), '再次' + first[2:])
            finally:
                child.close()

    def test_worker_failure_is_not_treated_as_audio(self):
        child = VoiceProcess([sys.executable, '-u', '-c', 'import sys; sys.stdin.readline(); print(\'{"error":"bad audio"}\')'])
        try:
            with self.assertRaisesRegex(VoiceRuntimeError, 'bad audio'):
                child.synthesize('x', Path('ref.wav'), 'reference', Path('absent.f32'), 3)
        finally:
            child.close()
