from array import array
from importlib.util import find_spec
from math import sin, tau
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
import wave

from videodub.prosody import contour_distance, pitch_profile


@skipUnless(which("ffmpeg") and find_spec("numpy"), "FFmpeg and NumPy are required")
class PitchProfileTests(TestCase):
    def store(self, path, frequencies):
        rate = 16_000
        with wave.open(str(path), "wb") as audio:
            audio.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            for hz in frequencies:
                pcm = array("h", (round(8000 * sin(tau * hz * i / rate)) if hz else 0 for i in range(rate)))
                audio.writeframes(pcm.tobytes())
        return path

    def test_opposite_contours_are_distinct_even_with_matching_global_pitch(self):
        with TemporaryDirectory() as tmp:
            rising = pitch_profile(self.store(Path(tmp) / "up.wav", [120, 140, 160, 180, 200]))
            falling = pitch_profile(self.store(Path(tmp) / "down.wav", [200, 180, 160, 140, 120]))
        self.assertAlmostEqual(rising.quantiles_hz[1], falling.quantiles_hz[1], delta=3)
        self.assertLess(rising.contour_st[0], rising.contour_st[-1])
        self.assertGreater(falling.contour_st[0], falling.contour_st[-1])
        self.assertGreater(contour_distance(rising, falling), 4)
        self.assertEqual(contour_distance(rising, rising), 0)

    def test_silence_cannot_produce_a_prosody_score(self):
        with TemporaryDirectory() as tmp:
            self.assertIsNone(pitch_profile(self.store(Path(tmp) / "silent.wav", [0, 0])))
