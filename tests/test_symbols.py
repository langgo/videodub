from unittest import TestCase

from videodub.symbols import explicit_source_decimals, preserves_decimals, canonical_numbers


class DecimalProtectionTests(TestCase):
    def test_negative_integer_display_and_spoken_forms_keep_the_sign(self):
        from videodub.symbols import number_utterance, preserves_number

        expected = number_utterance('-71')
        self.assertTrue(preserves_number('-71。', expected))
        self.assertTrue(preserves_number('负七十一。', expected))
        self.assertFalse(preserves_number('71。', expected))
        self.assertFalse(preserves_number('1.956。', number_utterance('1956')))

    def test_signed_zero_is_not_collapsed_when_normalizing_decimal_spelling(self):
        self.assertTrue(preserves_decimals('负零点零。', ('-0.00',)))
        self.assertFalse(preserves_decimals('零点零。', ('-0.00',)))
        self.assertFalse(preserves_decimals('负0.0。', ('0.00',)))

    def test_numeric_lists_receive_mandarin_readings_without_adding_prose(self):
        from videodub.symbols import numeric_list_reading

        self.assertEqual(numeric_list_reading('0.2、0.2、0.1。'), '零点二，零点二，零点一。')
        self.assertEqual(numeric_list_reading('two, point two, point one.'), '二，零点二，零点一。')
        self.assertEqual(numeric_list_reading('We have point two, point one.'), '')

    def test_a_split_decimal_uses_only_the_immediately_preceding_point(self):
        from videodub.symbols import complete_decimal_prefix

        self.assertEqual(complete_decimal_prefix('two, point one and point two.', 'We have point four, point'),
                         'point two, point one and point two.')
        self.assertEqual(complete_decimal_prefix('two apples.', 'We have four.'), 'two apples.')
        self.assertEqual(complete_decimal_prefix('two apples.', 'We have a point.'), 'two apples.')

    def test_logarithmic_expression_preserves_coefficients_arguments_and_operators(self):
        from videodub.symbols import protected_math_source

        source, replacements = protected_math_source('Here we have negative point four log of point four, minus point two log of point two, minus point one log of point one.')
        self.assertEqual(source, 'Here we have [[VDMATH0]].')
        self.assertEqual(replacements, {'[[VDMATH0]]': '负0.4乘以0.4的对数，减去0.2乘以0.2的对数，减去0.1乘以0.1的对数'})
        source, replacements = protected_math_source('four logarithm point four plus two logarithm point two, and take the average.')
        self.assertEqual(source, '[[VDMATH0]], and take the average.')
        self.assertEqual(replacements['[[VDMATH0]]'], '4乘以0.4的对数，加上2乘以0.2的对数')
        self.assertEqual(protected_math_source('The logarithm turns products into sums.'),
                         ('The logarithm turns products into sums.', {}))
    def test_decimal_list_keeps_comma_boundaries_and_repeated_values(self):
        self.assertEqual(explicit_source_decimals('two, point one, point one and point two.'),
                         ('0.1', '0.1', '0.2'))
        self.assertEqual(explicit_source_decimals('point four plus point four plus point two.'),
                         ('0.4', '0.4', '0.2'))
        self.assertEqual(explicit_source_decimals('We get one point four.'), ('1.4',))
        self.assertEqual(explicit_source_decimals('Point one: speak slowly.'), ())

    def test_minus_preserves_unary_sign_and_binary_subtraction(self):
        self.assertEqual(explicit_source_decimals('we have minus one point four seven one.'), ('-1.471',))
        self.assertEqual(explicit_source_decimals('point four minus point two.'), ('0.4', '0.2'))
        self.assertEqual(explicit_source_decimals('the answer is -1.471.'), ('-1.471',))
        self.assertTrue(preserves_decimals('结果是负1.471。', ('-1.471',)))
        self.assertFalse(preserves_decimals('结果是1.471。', ('-1.471',)))
        self.assertFalse(preserves_decimals('结果是负1.471。', ('1.471',)))

    def test_equivalent_decimal_spellings_keep_values_and_signs(self):
        for text in ('零点四', '点四', '点4', '.4', '0.40', '40%'):
            with self.subTest(text=text):
                self.assertTrue(preserves_decimals(text, ('0.4',)))
        self.assertTrue(preserves_decimals('负点四', ('-0.4',)))
        self.assertFalse(preserves_decimals('4', ('0.4',)))
        self.assertFalse(preserves_decimals('0.04', ('0.4',)))
        self.assertEqual(canonical_numbers('点四加上点2'), '0.4加上0.2')
        self.assertEqual(canonical_numbers('一点一点来'), '一点一点来')

    def test_dropped_repeated_values_and_reordered_values_are_rejected(self):
        self.assertFalse(preserves_decimals('0.4加0.2', ('0.4', '0.4', '0.2')))
        self.assertFalse(preserves_decimals('0.2加0.4', ('0.4', '0.2')))
        self.assertTrue(preserves_decimals('点4加点4加点2', ('0.4', '0.4', '0.2')))
        self.assertTrue(preserves_decimals('零点一、零点二，零点四。', ('0.1', '0.2', '0.4')))

    def test_numeric_normalization_does_not_rewrite_the_surrounding_sentence(self):
        from videodub.symbols import normalized_source_decimals

        self.assertEqual(normalized_source_decimals('For A we have point four minus point two.'),
                         'For A we have 0.4 minus 0.2.')
        self.assertEqual(normalized_source_decimals('we have minus one point four seven one.'),
                         'we have -1.471.')
        self.assertEqual(normalized_source_decimals('two, point one, point one and point two.'),
                         'two, 0.1, 0.1 and 0.2.')
        self.assertEqual(normalized_source_decimals('Point one: speak slowly.'), 'Point one: speak slowly.')
