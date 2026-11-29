from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from test_media import ffmpeg
from test_project import LocalModels
from test_synthesis import SynthFixture
from videodub.project import prepare, read_json, save_lines, translate, write_json
from videodub.quality import _findings, audit, review, review_template
from videodub.synthesis import dub, export
from videodub.timeline import Span


class PitchReviewTests(TestCase):
    def test_saved_readback_false_alarm_is_normalized_without_erasing_raw_observation(self):
        from videodub.quality import _normalize_readback_issues
        issues = [{'kind': 'dubbed_transcript_mismatch', 'id': 'a', 'suggested': '是点二，点二，点一。',
                   'observed': '是点二点二点一。', 'error_rate': .857},
                  {'kind': 'dubbed_transcript_mismatch', 'id': 'b', 'suggested': '结果是1.956。',
                   'observed': '结果是1956。', 'error_rate': .01}]
        filtered, evidence = _normalize_readback_issues(issues)
        self.assertEqual([item['id'] for item in filtered], ['b'])
        self.assertGreater(filtered[0]['error_rate'], .18)
        self.assertEqual(evidence[0]['observed'], '是点二点二点一。')
        self.assertGreater(evidence[0]['raw_error_rate'], .18)
        self.assertEqual(issues[0]['error_rate'], .857)
    def test_retained_pitch_calibration_is_flagged_at_the_affected_source_window(self):
        span = {"start_us": 1_000_000, "end_us": 2_000_000}
        source = {"id": "line-a", "span": span, "text": "Watch this peak."}
        calibration = {"shift_st": 1.5, "before_median_hz": 276.0, "after_median_hz": 296.0}
        result = _findings({"issues": []}, {"source": [source], "issues": []},
                           {"dubs": [{"id": "line-a", "notes": ["pitch_calibration"],
                                      "pitch_calibration": calibration}]})
        self.assertEqual(result, ({"key": "pitch:line-a", "kind": "guarded_pitch_calibration", "id": "line-a",
                                  "span": span, "calibration": calibration},))


class QualityTests(TestCase):
    def test_good_alignment_does_not_hide_an_excessive_voice_tempo(self):
        from videodub.project import digest

        output = self.render()
        details = read_json(output / 'render.json')
        details['dubs'][0]['tempo'] = 1.60
        write_json(output / 'render.json', details)
        write_json(self.job / 'export.json', {'path': output.relative_to(self.job).as_posix(),
                                            'render_sha256': digest(output / 'render.json')})
        report = audit(self.job)
        self.assertEqual(report.status, 'failed')
        self.assertTrue(any('tempo' in error for error in report.errors))

    def test_allowed_acceleration_up_to_one_point_five_is_not_a_technical_failure(self):
        from videodub.project import digest
        output = self.render()
        details = read_json(output / 'render.json')
        details['dubs'][0]['tempo'] = 1.40
        write_json(output / 'render.json', details)
        write_json(self.job / 'export.json', {'path': output.relative_to(self.job).as_posix(),
                                            'render_sha256': digest(output / 'render.json')})
        report = audit(self.job)
        self.assertTrue(report.technical['speech_alignment'])
        self.assertFalse(any('tempo' in error for error in report.errors))

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.job = self.root / "job"
        src = self.root / "source.mp4"
        ffmpeg("-f", "lavfi", "-i", "testsrc2=duration=3:size=160x90:rate=20",
               "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=3",
               "-c:v", "libx264", "-c:a", "aac", src)
        self.lines = translate(prepare(src, self.job, LocalModels()), LocalModels())
        save_lines(self.job, self.lines)

    def render(self, model=None):
        model = model or SynthFixture()
        dub(self.lines, self.job, model)
        return export(self.job, model)

    def filled_review(self):
        data = review_template(self.job)
        data["reviewer"] = "fixture reviewer"
        data["watched_full_video"] = True
        data["ratings"] = {name: 4 for name in data["ratings"]}
        data["checks"] = {name: True for name in data["checks"]}
        return data

    def submit(self, data):
        path = self.root / "submitted.json"
        write_json(path, data)
        return review(self.job, path)

    def test_unreviewed_technical_pass_is_only_a_draft(self):
        self.render()
        report = audit(self.job)
        self.assertEqual(report.status, "draft")
        self.assertTrue(all(report.technical.values()), report)
        saved = read_json(self.job / "quality.json")
        self.assertEqual((saved["media"]["source_frames"], saved["media"]["output_frames"]), (60, 60))
        self.assertEqual(saved["media"]["timing"]["source_video_seconds"], "3")
        self.assertEqual(saved["media"]["timing"]["output_video_seconds"], "3")
        self.assertEqual(self.submit(self.filled_review()).status, "passed")
        self.assertEqual(audit(self.job).status, "passed")

    def test_single_poor_voice_dimension_blocks_release(self):
        self.render()
        data = self.filled_review()
        data["ratings"].update(timbre=5, prosody=3, naturalness=5)
        result = self.submit(data)
        self.assertEqual(result.status, "failed")
        self.assertTrue(any("prosody" in issue for issue in result.errors))

    def test_adding_five_star_review_for_different_files_fails(self):
        self.render()
        data = self.filled_review()
        data["artifacts"]["zh.srt"] = "0" * 64
        result = self.submit(data)
        self.assertEqual(result.status, "failed")
        self.assertTrue(any("different" in issue for issue in result.errors))

    def test_edited_script_or_subtitles_invalidate_previous_approval(self):
        output = self.render()
        self.assertEqual(self.submit(self.filled_review()).status, "passed")
        (output / "zh.srt").write_text("", encoding="utf-8")
        self.assertEqual(audit(self.job).status, "failed")
        lines = [replace(self.lines[0], zh="我改了翻译。", zh_spoken="我改了翻译。"), self.lines[1]]
        save_lines(self.job, lines)
        result = audit(self.job)
        self.assertEqual(result.status, "failed")
        self.assertTrue(any("script" in issue for issue in result.errors))

    def test_duration_rewrite_is_flagged_at_its_source_window_for_human_review(self):
        class Rewritten(SynthFixture):
            durations = {"我们比较这些分布。": 48_000}

            def transcribe(self, audio, language):
                return "比较。"

        self.render(Rewritten())
        result = audit(self.job)
        self.assertEqual(result.status, "draft")
        note = result.findings[0]
        self.assertEqual(note["kind"], "duration_fitted_translation")
        self.assertEqual(note["span"], {"start_us": 150_000, "end_us": 750_000})
        self.assertEqual(note["chosen_text"], "比较。")
        review = self.filled_review()
        self.assertEqual(self.submit(review).status, "failed")
        review["issue_resolutions"] = {item["key"]: "Checked full meaning at source timecode." for item in result.findings}
        self.assertEqual(self.submit(review).status, "passed")

    def test_manually_approved_alignment_outlier_still_cannot_pass(self):
        class Late(SynthFixture):
            def align(self, audio, text, language):
                if audio.name.startswith("observation-"):
                    return Span(185_000, 690_000)
                return super().align(audio, text, language)

        self.render(Late())
        self.assertEqual(self.submit(self.filled_review()).status, "failed")
        self.assertFalse(audit(self.job).technical["speech_alignment"])
