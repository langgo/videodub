from array import array
from fractions import Fraction
from importlib.util import find_spec
from math import sqrt
from pathlib import Path
from shutil import which
from subprocess import run
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
import wave

from videodub.media import AudioPlacement, extract_audio, mux, probe, render_audio, verify_video
from videodub.timeline import Cue, Span


def wav(path, frames, value):
    with wave.open(str(path), "wb") as sound:
        sound.setparams((2, 2, 48_000, 0, "NONE", "not compressed"))
        sound.writeframes((array("h", [value, value]) * frames).tobytes())
    return path


def pcm(path):
    with wave.open(str(path), "rb") as sound:
        if (sound.getsampwidth(), sound.getnchannels(), sound.getframerate()) != (2, 2, 48_000):
            raise AssertionError("expected 48 kHz stereo PCM16")
        samples = array("h")
        samples.frombytes(sound.readframes(sound.getnframes()))
    return samples[::2]


def ffmpeg(*args):
    return run(["ffmpeg", "-v", "error", "-nostdin", *map(str, args)], check=True, capture_output=True)


class MixBlockTests(TestCase):
    def test_wide_accumulator_only_checks_final_stereo_mix(self):
        from struct import pack
        from videodub.media import _blend_block

        background = array("h", [32000, -32000, 10, -20, -32768, 32767])
        overlays = [(0, array("h", [1000, -1000])), (0, array("h", [-999, 999])),
                    (2, array("h", [22, -14, 0, 0]))]
        libraries = [None]
        if find_spec("numpy"):
            import numpy
            libraries.append(numpy)
        for backend in libraries:
            with self.subTest(backend=backend):
                result = _blend_block(background, iter(overlays), 8192, backend)
                self.assertEqual(result, pack("<6h", 32001, -32001, 32, -34, -32768, 32767))

    def test_both_backends_reject_overflow_in_either_channel(self):
        from videodub.media import _blend_block

        libraries = [None]
        if find_spec("numpy"):
            import numpy
            libraries.append(numpy)
        for backend in libraries:
            for overlay in ([4000, 0], [0, -4000]):
                with self.subTest(backend=backend, overlay=overlay):
                    with self.assertRaisesRegex(ValueError, "clip near sample 8192"):
                        _blend_block(array("h", [30000, -30000]), iter([(0, array("h", overlay))]), 8192, backend)


@skipUnless(which("ffmpeg") and which("ffprobe"), "FFmpeg and FFprobe are required")
class MediaTests(TestCase):
    def test_verification_rejects_a_source_modified_during_frame_checks(self):
        from shutil import copyfile
        from unittest.mock import patch
        from videodub import media

        source = self.root / 'changing-input.mp4'
        target = self.root / 'changing-output.mp4'
        copyfile(self.source, source)
        mux(source, self.replacement, target)
        with source.open('ab') as file:
            file.write(b'\x00\x00\x00\x08free')
        hashes = media._frame_hashes

        def change(path, stream):
            if path == source:
                with source.open('ab') as file:
                    file.write(b'\x00\x00\x00\x08free')
            return hashes(path, stream)

        with patch.object(media, '_frame_hashes', side_effect=change):
            with self.assertRaisesRegex(ValueError, 'changed during verification'):
                verify_video(source, target)

    def test_verification_reuses_identical_bytes_but_rechecks_a_changed_file(self):
        from shutil import copyfile
        from unittest.mock import patch

        source = self.root / 'cache-input.mp4'
        target = self.root / 'cache-output.mp4'
        same = self.root / 'cache-copy.mp4'
        copyfile(self.source, source)
        mux(source, self.replacement, target)
        copyfile(target, same)
        with patch('videodub.media._frame_hashes', side_effect=AssertionError('must decode changed bytes')):
            self.assertTrue(verify_video(source, same).passed)
            with same.open('ab') as output:
                output.write(b'\x00\x00\x00\x08free')  # a valid MP4 metadata box changes the byte identity
            with self.assertRaisesRegex(AssertionError, 'must decode'):
                verify_video(source, same)

    @classmethod
    def setUpClass(cls):
        directory = TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name)
        cls.source = cls.root / "source.mp4"
        cls.replacement = wav(cls.root / "replacement.wav", 96_000, 1024)
        cls.make_video(cls.source, "select='not(mod(n,3))+not(mod(n,7))'")

    @staticmethod
    def make_video(path, filters):
        ffmpeg("-f", "lavfi", "-i", "testsrc2=duration=2:size=160x90:rate=25",
               "-itsoffset", "0.280", "-f", "lavfi", "-i", "sine=frequency=510:sample_rate=48000:duration=1.2",
               "-vf", filters, "-fps_mode", "vfr", "-c:v", "libx264", "-video_track_timescale", 90000,
               "-c:a", "aac", path)

    def test_ffmpeg_refusal_to_overwrite_is_reported_instead_of_keeping_the_stale_file(self):
        from videodub.media import _ffmpeg, _wav_length

        dest = self.root / "overwrite.wav"
        _ffmpeg("-i", self.replacement, "-af", "atempo=2.0", "-c:a", "pcm_s16le", dest)
        first = _wav_length(dest)
        self.assertTrue(47_500 < first < 48_500)
        # This ffmpeg build exits 0 when it refuses to overwrite; the stale file must not pass as new.
        with self.assertRaisesRegex(ValueError, "already exists"):
            _ffmpeg("-i", self.replacement, "-af", "atempo=1.5", "-c:a", "pcm_s16le", dest)
        self.assertEqual(_wav_length(dest), first)

    def test_copy_preserves_vfr_frames_and_both_durations(self):
        target = self.root / "dubbed.mp4"
        source = probe(self.source)
        self.assertEqual(source.video_duration, Fraction(2))
        self.assertEqual(source.frame_count, 22)
        mux(self.source, self.replacement, target)
        self.assertEqual(probe(target).container_duration, Fraction(2))
        self.assertEqual(probe(target).video_duration, Fraction(2))
        report = verify_video(self.source, target)
        self.assertTrue(report.passed)
        self.assertEqual(report.timing.source_container_seconds, "2")
        self.assertEqual(report.timing.output_container_seconds, "2")
        self.assertEqual(report.timing.container_delta_us, 0)
        self.assertEqual(report.timing.audio_end_delta_us, 0)

    def test_mux_preserves_picture_and_audio_timeline_with_positive_pts(self):
        for offset, filters, frame_count in (
            ("5", "null", 50),
            ("5.123", "select='not(mod(n,3))+not(mod(n,7))'", 22),
            ("0", "select='not(mod(n,3))+not(mod(n,7))'", 22),
        ):
            with self.subTest(offset=offset):
                source = self.root / f"offset-{offset}.mp4"
                audio = self.root / f"offset-{offset}.wav"
                target = self.root / f"offset-{offset}-dubbed.mp4"
                decoded = self.root / f"offset-{offset}-decoded.wav"
                ffmpeg("-copyts", "-f", "lavfi", "-i", "testsrc2=duration=2:size=80x48:rate=25",
                       "-itsoffset", "0.280", "-f", "lavfi", "-i",
                       "sine=frequency=510:sample_rate=48000:duration=1.2",
                       "-vf", filters, "-fps_mode", "vfr", "-c:v", "libx264",
                       "-video_track_timescale", 90000, "-c:a", "aac",
                       "-output_ts_offset", offset, source)
                info = probe(source)
                self.assertEqual(info.video_start, Fraction(offset))
                self.assertEqual(info.container_start, Fraction(offset))
                self.assertGreater(info.audio_start, info.video_start)
                self.assertEqual(info.video_duration, Fraction(2))
                self.assertEqual(info.container_duration, Fraction(2))
                self.assertEqual(info.frame_count, frame_count)
                extract_audio(source, audio)
                original = pcm(audio)
                self.assertEqual(len(original), 96_000)
                self.assertEqual(max(map(abs, original[:12_000])), 0)
                self.assertGreater(max(map(abs, original[15_000:20_000])), 500)
                self.assertEqual(max(map(abs, original[74_000:])), 0)

                mux(source, audio, target)

                report = verify_video(source, target)
                self.assertTrue(report.passed, report)
                self.assertEqual(report.source_frames, frame_count)
                self.assertEqual(report.output_frames, frame_count)
                self.assertEqual(report.timing.container_delta_us, 0)
                self.assertEqual(report.timing.audio_start_delta_us, 0)
                self.assertEqual(report.timing.audio_end_delta_us, 0)
                extract_audio(target, decoded)
                restored = pcm(decoded)
                self.assertEqual(len(restored), 96_000)
                # Compare the waveform at its original sample positions. Metadata-only
                # compensation for AAC priming must not move audible content by a frame.
                correlation = sum(a * b for a, b in zip(original, restored)) / sqrt(
                    sum(a * a for a in original) * sum(b * b for b in restored))
                self.assertGreater(correlation, 0.99)

    def test_mux_rejects_pre_picture_audio_without_publishing(self):
        source = self.root / "pre-picture.mp4"
        audio = self.root / "pre-picture.wav"
        target = self.root / "pre-picture-dubbed.mp4"
        ffmpeg("-copyts", "-itsoffset", "0.280", "-f", "lavfi", "-i",
               "testsrc2=duration=1:size=80x48:rate=25", "-f", "lavfi", "-i",
               "sine=sample_rate=48000:duration=1.2", "-c:v", "libx264", "-c:a", "aac", source)
        info = probe(source)
        self.assertGreater(info.video_start - info.container_start, Fraction(1, 1000))
        extract_audio(source, audio)
        with self.assertRaisesRegex(ValueError, "pre-picture interval"):
            mux(source, audio, target)
        self.assertFalse(target.exists())

    def test_matching_frames_do_not_excuse_longer_video_track(self):
        target = self.root / "plain.mp4"
        ffmpeg("-i", self.source, "-i", self.replacement, "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
               "-video_track_timescale", 90000, "-c:a", "aac", target)
        report = verify_video(self.source, target)
        self.assertTrue(report.same_pixels)
        self.assertTrue(report.same_timing)
        self.assertFalse(report.same_track_duration)
        self.assertFalse(report.same_container_duration)
        self.assertEqual(report.timing.container_delta_us, 40_000)
        self.assertFalse(report.passed)

    def test_equal_duration_does_not_excuse_changed_pixels(self):
        target = self.root / "changed.mp4"
        self.make_video(target, "select='not(mod(n,3))+not(mod(n,7))',negate")
        report = verify_video(self.source, target)
        self.assertTrue(report.same_track_duration)
        self.assertFalse(report.same_pixels)
        self.assertFalse(report.passed)

    def test_extract_preserves_delayed_audio_and_fills_tail(self):
        path = self.root / "extracted.wav"
        extract_audio(self.source, path)
        samples = pcm(path)
        self.assertEqual(len(samples), 96_000)
        self.assertEqual(max(map(abs, samples[:12_000])), 0)
        self.assertGreater(max(map(abs, samples[15_000:20_000])), 500)
        self.assertEqual(max(map(abs, samples[74_000:])), 0)

    def test_mix_places_pcm_at_exact_samples_over_background(self):
        path = self.root / "mix.wav"
        bg = wav(self.root / "bg.wav", 48_000, 200)
        voice = wav(self.root / "voice.wav", 4_800, 1_200)
        cue = Cue("a", Span(100_125, 200_125), "中文")
        render_audio([AudioPlacement(cue, voice)], duration_us=1_000_000, background=bg, dest=path)
        samples = pcm(path)
        self.assertEqual(len(samples), 48_000)
        self.assertEqual(list(samples[4_805:4_808]), [200, 1_400, 1_400])
        self.assertEqual(list(samples[9_605:9_608]), [1_400, 200, 200])
        self.assertEqual(samples[-1], 200)

    def test_mix_fails_clipping_without_leaving_a_file(self):
        path = self.root / "clipped.wav"
        bg = wav(self.root / "loud-bg.wav", 9_600, 30_000)
        voice = wav(self.root / "loud-voice.wav", 4_800, 4_000)
        with self.assertRaisesRegex(ValueError, "clip"):
            render_audio([AudioPlacement(Cue("a", Span(0, 100_000), "中文"), voice)],
                         duration_us=200_000, background=bg, dest=path)
        self.assertFalse(path.exists())

    def test_mix_rejects_trimmed_speech_and_cue_overruns(self):
        path = self.root / "invalid-mix.wav"
        voice = wav(self.root / "invalid-voice.wav", 4_800, 100)
        for span in [Span(10_000, 90_000), Span(90_000, 190_000)]:
            with self.subTest(span=span), self.assertRaises(ValueError):
                render_audio([AudioPlacement(Cue("a", span, "中文"), voice)],
                             duration_us=180_000, background=None, dest=path)
        self.assertFalse(path.exists())

    def test_mux_rejects_short_audio_without_publishing(self):
        target = self.root / "short.mp4"
        short = wav(self.root / "short.wav", 48_000, 100)
        with self.assertRaisesRegex(ValueError, "audio"):
            mux(self.source, short, target)
        self.assertFalse(target.exists())

    def test_failed_input_cannot_replace_an_existing_output(self):
        existing = self.root / "existing.wav"
        existing.write_bytes(b"keep me")
        with self.assertRaises(FileExistsError):
            extract_audio(self.source, existing)
        self.assertEqual(existing.read_bytes(), b"keep me")
