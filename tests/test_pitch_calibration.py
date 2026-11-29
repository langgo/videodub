from array import array
from importlib.util import find_spec
from math import sin, tau
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
import wave

from videodub.pitch_calibration import calibration_safe, proposal_steps, shift_pitch
from videodub.prosody import PitchProfile, pitch_profile


def profile(hz, shape=(-2.0, -1.0, 0.0, 1.0, 2.0)):
    return PitchProfile((0.9 * hz, hz, 1.1 * hz), shape)


class CalibrationPolicyTests(TestCase):
    def test_only_material_pitch_error_receives_a_bounded_proposal(self):
        self.assertEqual(proposal_steps(profile(180), profile(178)), ())
        self.assertEqual(proposal_steps(profile(308), profile(276)), (0.75, 1.5))
        self.assertEqual(proposal_steps(profile(110), profile(140)), (-0.75, -1.5))
        self.assertEqual(proposal_steps(None, profile(140)), ())

    def test_identity_contour_and_measured_mixed_edges_are_hard_guards(self):
        src, dry, improved = profile(310), profile(275), profile(296)
        self.assertTrue(calibration_safe(src, dry, improved, 0.63, 0.65, (20_000, 20_000), (40_000, 20_000)))
        self.assertFalse(calibration_safe(src, dry, improved, 0.63, 0.57, (20_000, 20_000), (20_000, 20_000)))
        self.assertFalse(calibration_safe(src, dry, improved, 0.63, 0.65, (20_000, 20_000), (110_000, 20_000)))
        self.assertFalse(calibration_safe(src, dry, improved, 0.63, 0.65, (20_000, 20_000), (80_000, 20_000)))
        inverted = profile(296, (2.0, 1.0, 0.0, -1.0, -2.0))
        self.assertFalse(calibration_safe(src, dry, inverted, 0.63, 0.65, (20_000, 20_000), (20_000, 20_000)))
        self.assertFalse(calibration_safe(src, dry, profile(275.5), 0.63, 0.65, (20_000, 20_000), (20_000, 20_000)))


@skipUnless(which("ffmpeg") and find_spec("parselmouth"), "FFmpeg and parselmouth are required")
class PitchShiftTests(TestCase):
    def test_waveform_pitch_moves_without_changing_sample_count(self):
        with TemporaryDirectory() as folder:
            before, after = (Path(folder) / f"{step}.wav" for step in ("before", "after"))
            with wave.open(str(before), "wb") as f:
                f.setparams((2, 2, 48_000, 0, "NONE", "not compressed"))
                samples = array("h")
                for i in range(48_000):
                    value = round(6_000 * sin(tau * 190 * i / 48_000))
                    samples.extend((value, value))
                f.writeframes(samples.tobytes())
            shift_pitch(before, after, 1.5)
            with wave.open(str(after), "rb") as f:
                self.assertEqual((f.getnframes(), f.getframerate(), f.getnchannels()), (48_000, 48_000, 2))
            self.assertGreater(pitch_profile(after).quantiles_hz[1], pitch_profile(before).quantiles_hz[1] * 1.05)
