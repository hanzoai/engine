import unittest
import native_isa_split_attention_oracle as m

class SplitAttentionTests(unittest.TestCase):
    def test_existing_oracle_suite(self):
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(m.OracleTests)
        result = unittest.TestResult()
        suite.run(result)
        self.assertTrue(result.wasSuccessful(), (result.failures, result.errors))

    def test_single_key(self):
        self.assertEqual(m.merge([m.stripe([5], [[1, 2]])]), [1, 2])

    def test_empty(self):
        with self.assertRaises(ValueError):
            m.merge([])
