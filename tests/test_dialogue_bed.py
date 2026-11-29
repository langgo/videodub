from array import array
from importlib.util import find_spec
from math import cos, sin, tau
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
import wave

from videodub.dialogue_bed import build_dialogue_bed
from videodub.timeline import Span


def write_mono_pair(path, values):
    with wave.open(str(path), "wb") as out:
        out.setparams((2, 2, 48_000, 0, "NONE", "not compressed"))
        data = array("h")
        for value in values:
            data.extend((value, value))
        out.writeframes(data.tobytes())


def read_left(path):
    with wave.open(str(path), "rb") as audio:
        data = array("h")
        data.frombytes(audio.readframes(audio.getnframes()))
    return data[::2]


def component(signal, hz):
    phase = [tau * hz * i / 48_000 for i in range(len(signal))]
    a = sum(sample * sin(p) for sample, p in zip(signal, phase, strict=True))
    b = sum(sample * cos(p) for sample, p in zip(signal, phase, strict=True))
    return 2 * (a*a + b*b) ** .5 / len(signal)


@skipUnless(find_spec("scipy"), "SciPy is required")
class DialogueBedTests(TestCase):
    def test_keeps_original_outside_word_margins_and_unrelated_background_within_speech(self):
        n = 96_000
        voice = [round(4000 * sin(tau * 220 * i / 48_000)) if 24_000 <= i < 72_000 else 0 for i in range(n)]
        bed = [round(500 * sin(tau * 701 * i / 48_000)) for i in range(n)]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            original, estimate, result = (root / name for name in ("original.wav", "voice.wav", "result.wav"))
            write_mono_pair(original, [a + b for a, b in zip(voice, bed, strict=True)])
            write_mono_pair(estimate, [round(.72 * a) for a in voice])
            evidence = build_dialogue_bed(original, estimate, [Span(500_000, 1_500_000)], result)
            input_samples, output = read_left(original), read_left(result)
        self.assertEqual(len(output), n)
        self.assertEqual(evidence.samples, n)
        self.assertGreater(evidence.untouched_frames, 35_000)
        self.assertEqual(output[:20_000], input_samples[:20_000])
        self.assertEqual(output[78_000:], input_samples[78_000:])
        core = output[36_000:60_000]
        self.assertLess(component(core, 220), 100)
        self.assertGreater(component(core, 701), 380)

    def test_rejects_unaligned_stem_size_without_creating_output(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, invalid, output = (root / name for name in ("source.wav", "invalid.wav", "output.wav"))
            write_mono_pair(source, [500] * 1000)
            write_mono_pair(invalid, [500] * 999)
            with self.assertRaisesRegex(ValueError, "sample"):
                build_dialogue_bed(source, invalid, [Span(0, 1000)], output)
            self.assertFalse(output.exists())
