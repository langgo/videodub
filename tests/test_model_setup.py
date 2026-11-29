from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch, Mock

from videodub.backends import ASR, EMBEDDING, LocalModels, SEPARATOR


class ModelSetupTests(TestCase):
    def test_duration_expansion_cannot_add_explanations_to_fill_the_window(self):
        from videodub.project import Line
        from videodub.timeline import Span
        model = LocalModels(Path('unused'), device='cpu')
        line = Line('a', 's', Span(0, 1_000_000), 'The distributions match.',
                    zh='两个分布相同。', zh_spoken='两个分布相同。')
        with patch.object(model, '_decode_dubbing_draft', return_value='两个分布相同，所以每次结果都准确。'):
            self.assertEqual(model.rewrite_for_window(line, 20, direction='expand', attempt=0), '')

    def test_translation_cannot_copy_a_neighbour_instead_of_the_current_source(self):
        model = LocalModels(Path('unused'), device='cpu')
        source = 'And now to get the KL kale divergence.'
        neighbour = 'Actually, the smallest we can get is the entropy.'
        def decode(prompt):
            return ('<target>实际上，最小值是熵。</target>' if neighbour in prompt else
                    '现在来计算KL散度。')
        with patch.object(model, '_generate_text', side_effect=decode):
            self.assertEqual(model.translate(source, before=neighbour, after='', glossary={}), '现在来计算KL散度。')

    def test_source_only_batch_outputs_are_delivered_without_scalar_retranslation(self):
        import numpy as np
        from contextlib import nullcontext
        from videodub.project import Line, translate
        from videodub.timeline import Span

        class Tokens(dict):
            def to(self, device):
                return self

        class Tokenizer:
            def apply_chat_template(self, conversations, **kwargs):
                self.prompts = [c[0]['content'] for c in conversations]
                return Tokens(input_ids=np.ones((2, 4)), attention_mask=SimpleNamespace(sum=lambda dim: np.full(2, 4)))

            def batch_decode(self, rows, **kwargs):
                return ['最小值是熵。',
                        ('最小值是熵。' if 'The smallest value is entropy.' in self.prompts[1] else '现在计算KL散度。')]

        model = LocalModels(Path('unused'), device='cpu')
        model.__dict__['_translator'] = (SimpleNamespace(device='cpu', generate=lambda **kwargs: np.ones((2, 5))), Tokenizer())
        lines = [Line('a', 's', Span(0, 4_000_000), 'The smallest value is entropy.'),
                 Line('b', 's', Span(4_000_000, 8_000_000), 'Now compute the KL divergence.')]
        torch = SimpleNamespace(inference_mode=nullcontext)
        transformers = SimpleNamespace(RepetitionPenaltyLogitsProcessor=lambda *args, **kwargs: object())
        with patch.dict('sys.modules', {'torch': torch, 'transformers': transformers}), \
                patch.object(model, 'translate', side_effect=AssertionError('valid batch must not retranslate')):
            result = translate(lines, model)
        self.assertEqual([line.zh for line in result], ['最小值是熵。', '现在计算KL散度。'])

    def test_punctuation_model_preserves_all_words_and_numbers(self):
        model = LocalModels(Path('unused'), device='cpu')
        text = '我们获得这个序列的最高概率的方法是使用一个相同分布的骰子进行投掷。'
        punctuated = '我们获得这个序列的最高概率的方法，是使用一个相同分布的骰子，进行投掷。'
        with patch.object(model, '_decode_dubbing_draft', return_value='[1,2]'):
            self.assertEqual(model.punctuate_for_speech(text), punctuated)
        with patch.object(model, '_decode_dubbing_draft', return_value='我们，必须比较这些分布。'):
            self.assertEqual(model.punctuate_for_speech(text), punctuated)

    def test_rewriting_an_expanded_draft_keeps_the_original_chinese_facts_as_reference(self):
        from videodub.project import Line
        from videodub.timeline import Span
        model = LocalModels(Path('unused'), device='cpu')
        line = Line('a', 's', Span(0, 1_000_000), 'The distributions match.',
                    zh='两个分布相同。', zh_spoken='两个分布相同，因此准确率很高。')
        def decode(prompt, target_units):
            self.assertIn('原始中文事实：两个分布相同。', prompt)
            self.assertIn('现有中文稿：两个分布相同，因此准确率很高。', prompt)
            self.assertNotIn(line.en, prompt)
            return '两个分布相同。'
        with patch.object(model, '_decode_dubbing_draft', side_effect=decode):
            self.assertEqual(model.rewrite_for_window(line, 6, direction='shorten', attempt=1), '两个分布相同。')

    def test_length_rewrite_uses_the_chinese_draft_as_its_text_model_input(self):
        from videodub.project import Line
        from videodub.timeline import Span

        model = LocalModels(Path('unused'), device='cpu')
        line = Line('a', 's', Span(0, 1_000_000), 'Now we have logarithm of this product.',
                    zh='现在，我们看到的是这个乘积的对数。', zh_spoken='现在，我们看到的是这个乘积的对数。')
        def decode(prompt, target_units):
            if line.en in prompt:
                return line.zh_spoken
            if line.zh_spoken in prompt:
                return '现在是乘积的对数。'
            raise AssertionError('rewriting must receive the Chinese draft')
        with patch.object(model, '_decode_dubbing_draft', side_effect=decode):
            self.assertEqual(model.rewrite_for_window(line, 10, direction='shorten', attempt=0), '现在是乘积的对数。')

    def test_formula_translation_restores_the_whole_expression_instead_of_translating_its_operators(self):
        model = LocalModels(Path('unused'), device='cpu')
        source = 'We have point four log of point four minus point two log of point two.'
        def generate(prompt):
            return '我们有[[VDMATH0]]。' if '[[VDMATH0]]' in prompt else '我们有0.4的对数减去0.2的对数。'
        with patch.object(model, '_generate_text', side_effect=generate):
            self.assertEqual(model.translate(source, before='', after='', glossary={}),
                             '我们有0.4乘以0.4的对数，减去0.2乘以0.2的对数。')

    def test_formula_translation_rejects_a_lost_or_duplicated_marker(self):
        model = LocalModels(Path('unused'), device='cpu')
        source = 'We have point four log of point four minus point two log of point two.'
        for output in ('我们有0.4和0.4以及0.2和0.2。', '[[VDMATH0]][[VDMATH0]]'):
            with self.subTest(output=output), patch.object(model, '_generate_text', return_value=output):
                with self.assertRaisesRegex(ValueError, 'marker'):
                    model.translate(source, before='', after='', glossary={})

    def test_numeric_retranslation_recovers_decimal_words_without_importing_context(self):
        from videodub.project import Line
        from videodub.timeline import Span

        model = LocalModels(Path('unused'), device='cpu')
        line = Line('a', 's', Span(0, 1_000_000), 'For A we have point four plus point two.')
        def generate(prompt):
            if '0.4 plus 0.2' in prompt and 'Earlier' not in prompt:
                return 'A对应0.4加0.2。'
            return 'A对应4加2。'
        with patch.object(model, '_generate_text', side_effect=generate):
            self.assertEqual(model.retranslate_for_window(line, 12, before='Earlier number is 0.9.', after='', glossary={}),
                             'A对应0.4加0.2。')
            self.assertEqual(model.translate(line.en, before='', after='', glossary={}), 'A对应0.4加0.2。')

    def test_numeric_retranslation_rejects_an_unrecoverable_number_change(self):
        from videodub.project import Line
        from videodub.timeline import Span

        model = LocalModels(Path('unused'), device='cpu')
        line = Line('a', 's', Span(0, 1_000_000), 'The answer is minus one point four seven one.')
        with patch.object(model, '_generate_text', return_value='结果是1.471。'):
            with self.assertRaisesRegex(ValueError, 'decimal'):
                model.retranslate_for_window(line, 12, before='', after='', glossary={})

    def test_retranslation_uses_the_dedicated_translator_and_only_the_source(self):
        from videodub.project import Line
        from videodub.timeline import Span

        model = LocalModels(Path('unused'), device='cpu')
        line = Line('a', 's', Span(0, 1_000_000), 'For the third case we get one point nine five six.')
        with patch.object(model, '_generate_text', return_value='第三种情况是1.956。') as generate, \
                patch.object(model, '_decode_dubbing_draft', side_effect=AssertionError('rewriter is not a translator')):
            value = model.retranslate_for_window(line, 12, before='Earlier result was 1.471.', after='Next case.', glossary={})
        self.assertEqual(value, '第三种情况是1.956。')
        self.assertIn(line.en, generate.call_args.args[0])
        self.assertNotIn('1.471', generate.call_args.args[0])
        self.assertNotIn('Next case.', generate.call_args.args[0])

    def test_numeric_translation_prompt_keeps_the_sentence_and_omits_adjacent_facts(self):
        from videodub.backends import mandarin_prompt

        source = 'For the third case we get one point nine five six.'
        prompt = mandarin_prompt(source, before='Earlier result was 1.471.', after='Next case.', glossary={})
        self.assertIn(source, prompt)
        self.assertNotIn('1.471', prompt)
        self.assertNotIn('<target>', prompt)

    def test_loading_one_text_model_releases_the_other_cached_model(self):
        with TemporaryDirectory() as folder:
            model = LocalModels(Path(folder), device='cpu')
            transformers = SimpleNamespace(AutoModelForCausalLM=object, AutoTokenizer=object)
            with patch.dict('sys.modules', {'transformers': transformers}), \
                    patch.object(model, '_load_transformer', return_value=(object(), object())):
                model._translator
                model._rewriter
                self.assertNotIn('_translator', model.__dict__)
                model._translator
                self.assertNotIn('_rewriter', model.__dict__)

    def test_offline_speaker_models_never_use_github_when_embedding_is_missing(self):
        with TemporaryDirectory() as temp, patch.dict('os.environ', {'HF_HUB_OFFLINE': '1'}):
            root = Path(temp).resolve()
            diar = root / 'cached-segmentation.onnx'
            embed = root / 'speaker' / EMBEDDING
            hub = SimpleNamespace(hf_hub_download=Mock(return_value=diar))
            with patch.dict('sys.modules', {'huggingface_hub': hub}), \
                    patch('videodub.backends.urlopen', side_effect=AssertionError('offline model must not download')) as urlopen:
                runtime = LocalModels(root, device='cpu')
                with self.assertRaisesRegex(ValueError, 'videodub models'):
                    runtime._speaker_paths()
                embed.parent.mkdir(exist_ok=True)
                embed.write_bytes(b'fixture')
                self.assertEqual(runtime._speaker_paths(), (diar, embed))
                self.assertTrue(hub.hf_hub_download.call_args.kwargs['local_files_only'])
                urlopen.assert_not_called()

    def test_offline_snapshot_explicitly_uses_cache_even_if_hub_was_imported(self):
        with TemporaryDirectory() as temp, patch.dict('os.environ', {'HF_HUB_OFFLINE': '1'}):
            root = Path(temp)
            hub = SimpleNamespace(snapshot_download=Mock(return_value=root / 'existing-snapshot'))
            with patch.dict('sys.modules', {'huggingface_hub': hub}):
                self.assertEqual(LocalModels(root, device='cpu')._snapshot(ASR), root / 'existing-snapshot')
            self.assertTrue(hub.snapshot_download.call_args.kwargs['local_files_only'])

    def test_offline_separator_uses_only_weights_from_its_cache(self):
        download = Mock(side_effect=AssertionError("offline model must not download"))
        torch = SimpleNamespace(hub=SimpleNamespace(download_url_to_file=download))
        with TemporaryDirectory() as temp, patch.dict('sys.modules', {'torch': torch}), \
                patch.dict('os.environ', {'HF_HUB_OFFLINE': '1'}):
            runtime = LocalModels(Path(temp), device='cpu')
            with self.assertRaisesRegex(ValueError, 'videodub models'):
                runtime._separator_weights()
            saved = runtime.cache / 'separator' / SEPARATOR
            saved.parent.mkdir()
            saved.write_bytes(b'local')
            self.assertEqual(runtime._separator_weights(), saved)
        download.assert_not_called()
