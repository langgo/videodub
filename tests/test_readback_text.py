from dataclasses import FrozenInstanceError
from importlib.util import find_spec
from unittest import TestCase


class ReadbackTextTests(TestCase):
    def test_punctuation_recovery_can_only_insert_clause_separators(self):
        from videodub.readback_text import punctuation_only
        self.assertTrue(punctuation_only('我们比较这些分布。', '我们，比较这些分布。'))
        for expected, observed in [('结果是-1.23。', '结果是-1，.23。'),
                                   ('结果是负零点二。', '结果是负零，点二。'),
                                   ('折扣为百分之四十。', '折扣为百，分之四十。'),
                                   ('折扣为40%。', '折扣为40，%。'),
                                   ('我们比较。', '我们必须，比较。'),
                                   ('我们，比较。', '我们比较。')]:
            with self.subTest(observed=observed):
                self.assertFalse(punctuation_only(expected, observed))

    def test_trusted_quantity_reference_protects_chinese_prose_decimals(self):
        from videodub.readback_text import compare_readback_variants
        expected = '实验结果是一点九五六，下面继续比较分布。'
        reference = '实验结果是1.956，下面继续比较分布。'
        for observed in ['实验结果是一点九五七，下面继续比较分布。',
                         '实验结果是一九五六，下面继续比较分布。',
                         '实验结果是负一点九五六，下面继续比较分布。']:
            with self.subTest(observed=observed):
                result = compare_readback_variants(expected, observed, quantity_reference=reference)
                self.assertTrue(result.numeric_mismatch)
                self.assertGreater(result.error_rate, .18)
        good = compare_readback_variants(expected, expected, quantity_reference=reference)
        self.assertEqual(good.error_rate, 0)
        self.assertFalse(good.numeric_mismatch)

    def test_trusted_quantity_reference_accepts_percent_equivalence_and_han_reference(self):
        from videodub.readback_text import compare_readback_variants
        expected = '折扣为百分之四十，结果是一点九五六。'
        observed = '折扣为40%，结果是1.956。'
        result = compare_readback_variants(expected, observed, quantity_reference=expected)
        self.assertEqual(result.error_rate, 0)
        self.assertFalse(result.numeric_mismatch)
        bad = compare_readback_variants(expected, '折扣为40%，结果是1.957。', quantity_reference=expected)
        self.assertTrue(bad.numeric_mismatch)

    def compare(self, expected, observed):
        self.assertIsNotNone(find_spec('videodub.readback_text'), 'readback normalization API is missing')
        from videodub.readback_text import compare_readback
        return compare_readback(expected, observed)

    def test_missing_decimal_list_commas_do_not_change_the_reading(self):
        result = self.compare('是点二，点二，点一。', '是点二点二点一。')
        self.assertEqual(result.error_rate, 0)
        self.assertAlmostEqual(result.raw_error_rate, 6 / 7)
        self.assertIsInstance(result.evidence, tuple)
        self.assertTrue(result.evidence)
        self.assertFalse(result.numeric_mismatch)
        with self.assertRaises(FrozenInstanceError):
            result.error_rate = 1

    def test_letter_enum_accepts_only_its_expected_letter_names(self):
        for expected, observed in [('A，A，然后', '哎哎，然后。'), ('是 D。', '是地。'),
                                   ('E，A，D。', '一，哎，地。')]:
            with self.subTest(expected=expected):
                result = self.compare(expected, observed)
                self.assertEqual(result.error_rate, 0)
                self.assertTrue(result.evidence)

    def test_existing_dubbing_letter_prefixes_accept_exact_expected_names(self):
        for prefix in ['也就是', '也就是字母', '这里对应的字母是']:
            with self.subTest(prefix=prefix):
                result = self.compare(prefix + ' D。', prefix + '地。')
                self.assertEqual(result.error_rate, 0)
                self.assertTrue(result.evidence)

    def test_long_letter_prefix_does_not_hide_an_incorrect_label(self):
        for prefix in ['也就是', '也就是字母', '这里对应的字母是']:
            with self.subTest(prefix=prefix):
                result = self.compare(prefix + ' D。', prefix + 'A。')
                self.assertGreater(result.error_rate, .18)
                self.assertEqual(result.evidence[0]['kind'], 'letter_sequence_mismatch')
        self.assertGreater(self.compare('也就是地。', '也就是D。').error_rate, .18)

    def test_mixed_numeric_scripts_cannot_crash_the_comparator(self):
        for observed in ['零0点二。', '0零点二。', '百分之零0点二。']:
            with self.subTest(observed=observed):
                result = self.compare('0.2。', observed)
                self.assertTrue(result.numeric_mismatch)
                self.assertGreater(result.error_rate, .18)

    def test_omitted_hundred_and_thousand_places_remain_ambiguous(self):
        for expected, observed in [('101%。', '百分之一百一。'), ('110%。', '百分之一百一。'),
                                   ('1001%。', '百分之一千一。'), ('1100%。', '百分之一千一。')]:
            with self.subTest(expected=expected, observed=observed):
                result = self.compare(expected, observed)
                self.assertTrue(result.numeric_mismatch)
                self.assertGreater(result.error_rate, .18)
        self.assertEqual(self.compare('101%。', '百分之一百零一。').error_rate, 0)
        self.assertEqual(self.compare('110%。', '百分之一百一十。').error_rate, 0)

    def test_percent_bai_means_unambiguous_one_hundred_percent(self):
        self.assertEqual(self.compare('100%。', '百分之百。').error_rate, 0)

    def test_explicit_prose_decimal_cannot_lose_its_decimal_point(self):
        result = self.compare('第三种情况得到1.956。', '第三种情况得到1956。')
        self.assertEqual(result.raw_error_rate, 0)
        self.assertTrue(result.numeric_mismatch)
        self.assertGreater(result.error_rate, .18)

    def test_small_explicit_decimal_change_is_not_diluted_by_long_prose(self):
        prefix = '第三种情况的计算过程和其他说明完全相同。' * 10
        result = self.compare(prefix + '得到1.956。', prefix + '得到1.957。')
        self.assertLess(result.raw_error_rate, .18)
        self.assertTrue(result.numeric_mismatch)
        self.assertGreater(result.error_rate, .18)

    def test_explicit_prose_decimal_accepts_equivalent_chinese_readback(self):
        for expected, observed in [('结果得到1.956。', '结果得到一点九五六。'),
                                   ('结果得到0.200。', '结果得到零点二。'),
                                   ('结果得到-0.00。', '结果得到负零点零。')]:
            with self.subTest(expected=expected):
                result = self.compare(expected, observed)
                self.assertEqual(result.error_rate, 0)
                self.assertFalse(result.numeric_mismatch)
                self.assertTrue(result.evidence)

    def test_explicit_prose_decimal_keeps_sign_and_negative_zero(self):
        for expected, observed in [('结果得到-1.956。', '结果得到一点九五六。'),
                                   ('结果得到-0.00。', '结果得到零点零。')]:
            with self.subTest(expected=expected):
                result = self.compare(expected, observed)
                self.assertTrue(result.numeric_mismatch)
                self.assertGreater(result.error_rate, .18)

    def test_decimal_readback_cannot_hide_a_chinese_negative_sign(self):
        prefix = '这个计算结果与说明需要保持精确。' * 10
        for reading in ['负1.956', '负 1.956']:
            result = self.compare(prefix + '得到1.956。', prefix + '得到' + reading + '。')
            self.assertTrue(result.numeric_mismatch)
            self.assertGreater(result.error_rate, .18)
        self.assertEqual(self.compare('结果得到-1.956。', '结果得到负1.956。').error_rate, 0)

    def test_mixed_decimal_scripts_in_prose_remain_unknown(self):
        prefix = '这个计算结果与说明需要保持精确。' * 10
        result = self.compare(prefix + '得到1.956。', prefix + '得到零1.956。')
        self.assertTrue(result.numeric_mismatch)
        self.assertGreater(result.error_rate, .18)

    def test_explicit_prose_decimal_sequence_preserves_order_and_count(self):
        expected = '结果先是0.2，再是0.2，最后是0.1。'
        for observed in ['结果先是点二，再是点一，最后是点二。',
                         '结果先是点二，最后是点一。',
                         '结果先是点二，再是点二，最后是点一和点一。']:
            with self.subTest(observed=observed):
                result = self.compare(expected, observed)
                self.assertTrue(result.numeric_mismatch)
                self.assertGreater(result.error_rate, .18)

    def test_percentage_equivalence_cannot_bypass_other_explicit_decimal(self):
        expected = '使用40%的折扣，最终计算结果是1.956。'
        good = self.compare(expected, '使用百分之四十的折扣，最终计算结果是一点九五六。')
        self.assertEqual(good.error_rate, 0)
        bad = self.compare(expected, '使用百分之四十的折扣，最终计算结果是1956。')
        self.assertTrue(bad.numeric_mismatch)
        self.assertGreater(bad.error_rate, .18)

    def test_chinese_prose_does_not_trigger_inferred_decimal_protection(self):
        result = self.compare('大约一点四个人。', '大约一点五个人。')
        self.assertFalse(result.numeric_mismatch)
        self.assertEqual(result.error_rate, result.raw_error_rate)
        self.assertEqual(result.evidence, ())

    def test_letter_names_do_not_apply_inside_prose(self):
        for expected, observed in [('A的概率是一。', '哎的概率是E。'), ('这是地。', '这是D。'),
                                   ('A，D。', '地，哎。'), ('A，A。', '哎。'), ('A，D。', '哎，哎。')]:
            with self.subTest(expected=expected, observed=observed):
                self.assertGreater(self.compare(expected, observed).error_rate, .18)

    def test_long_letter_enum_cannot_hide_one_missing_or_changed_label(self):
        expected = '，'.join(['A'] * 20 + ['D']) + '。'
        for observed in ['哎' * 20, '哎' * 21, '，'.join(['A'] * 20), '，'.join(['A'] * 21)]:
            self.assertGreater(self.compare(expected, observed).error_rate, .18)

    def test_a_latin_word_is_not_a_letter_enumeration(self):
        self.assertGreater(self.compare('DEAD', '地一哎地').error_rate, .18)

    def test_percent_tokens_must_not_hide_a_sign_or_unsupported_suffix(self):
        prefix = '这段说明完全相同。' * 20
        for observed in ['负百分之四十', '百分之四十万', '百分之四十点五点六']:
            result = self.compare(prefix + '40%。', prefix + observed + '。')
            self.assertTrue(result.numeric_mismatch)
            self.assertGreater(result.error_rate, .18)
        self.assertEqual(self.compare('-40%。', '负百分之四十。').error_rate, 0)

    def test_percent_spelling_in_prose_keeps_the_exact_value(self):
        expected = '在评论中的链接里，有这个链接以及一个可以节省40%的折扣码。'
        observed = '在评论中的链接里有这个链接，以及一个可以节省百分之四十的折扣码。'
        result = self.compare(expected, observed)
        self.assertEqual(result.error_rate, 0)
        self.assertGreater(result.raw_error_rate, .18)
        self.assertTrue(result.evidence)

    def test_changed_percent_is_rejected_even_in_long_identical_prose(self):
        prefix = '这里的折扣信息与其他说明完全相同。' * 20
        result = self.compare(prefix + '40%。', prefix + '百分之四十一。')
        self.assertTrue(result.numeric_mismatch)
        self.assertGreater(result.error_rate, .18)

    def test_numeric_list_values_sign_order_and_repetitions_are_protected(self):
        for observed in ['点二，点一，点二。', '点二，点一。', '点二，点二，点一，点一。',
                         '点二，负点二，点一。', '点二，点二，点三。']:
            with self.subTest(observed=observed):
                result = self.compare('点二，点二，点一。', observed)
                self.assertTrue(result.numeric_mismatch)
                self.assertGreater(result.error_rate, .18)

    def test_decimal_point_is_not_erased_into_an_equal_integer(self):
        for expected, observed in [('0.12, 0.3', '0.1, 2.03'), ('1.2。', '12。')]:
            result = self.compare(expected, observed)
            self.assertTrue(result.numeric_mismatch)
            self.assertGreater(result.error_rate, .18)

    def test_tail_zeros_and_percentages_are_mathematically_equal(self):
        for expected, observed in [('0.20，0.100。', '零点二，点一。'),
                                   ('0.4，0.01。', '40%，百分之一。'), ('40%。', '0.4。')]:
            with self.subTest(expected=expected):
                self.assertEqual(self.compare(expected, observed).error_rate, 0)

    def test_negative_zero_keeps_its_sign(self):
        self.assertEqual(self.compare('-0.00，0.2。', '负零点零，点二。').error_rate, 0)
        for expected, observed in [('-0.00，0.2。', '零点零，点二。'), ('-0%。', '0%。')]:
            result = self.compare(expected, observed)
            self.assertTrue(result.numeric_mismatch)
            self.assertGreater(result.error_rate, .18)

    def test_long_decimals_do_not_use_the_decimal_context_precision(self):
        value = '0.' + '1234567890' * 5
        self.assertEqual(self.compare(value + ', 0.2', value + '0, 点二').error_rate, 0)
        changed = value[:-1] + '1'
        result = self.compare(value + ', 0.2', changed + ', 点二')
        self.assertTrue(result.numeric_mismatch)
        self.assertGreater(result.error_rate, .18)

    def test_ambiguous_unpunctuated_quantities_remain_for_review(self):
        result = self.compare('0.2，0.2，0.1。', '零点二零点二零点一。')
        self.assertGreater(result.error_rate, .18)
        self.assertTrue(result.numeric_mismatch)

    def test_malformed_chinese_quantities_cannot_be_repaired_into_values(self):
        for observed in ['一二十，点二。', '1十点二，点二。']:
            result = self.compare('二十，点二。', observed)
            self.assertTrue(result.numeric_mismatch)
            self.assertGreater(result.error_rate, .18)

    def test_different_words_are_never_phonetic_aliases(self):
        for expected, observed in [('骰子', '筛子'), ('七十一。', '其实。'),
                                   ('Serrano Academy', 'Serenity Academy')]:
            with self.subTest(expected=expected):
                self.assertGreater(self.compare(expected, observed).error_rate, .18)

    def test_empty_or_punctuation_only_text_fails(self):
        for expected, observed in [('', ''), ('A', ''), ('', 'A'), ('。', '！')]:
            with self.subTest(expected=expected, observed=observed):
                self.assertEqual(self.compare(expected, observed).error_rate, 1)

    def test_identical_plain_text_keeps_legacy_rate_and_no_evidence(self):
        result = self.compare('这里重新写一遍。', '这里重新写一遍。')
        self.assertEqual(result.error_rate, 0)
        self.assertEqual(result.raw_error_rate, 0)
        self.assertEqual(result.evidence, ())
