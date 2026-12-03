import json
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import native_isa_compare as m

class CompareTests(unittest.TestCase):
    def setUp(self):
        self.request = dict(input_ids=[1, 2], n_gen=4, input_sha256="a", model_sha256="b")
        self.result = dict(prompt_tokens=2, generated_tokens=4, prefill_seconds=0.5,
                           decode_seconds=2, input_sha256="a", model_sha256="b")

    def call(self):
        with patch.object(m.subprocess, "run", return_value=SimpleNamespace(stdout=json.dumps(self.result))) as run:
            result = m.run("adapter --flag", self.request)
            self.assertEqual(json.loads(run.call_args.kwargs["input"]), self.request)
            return result

    def test_rates(self):
        self.assertEqual(self.call(), {"prefill_tps": 4, "decode_tps": 2})

    def test_reject_mismatch(self):
        for key, value in [("input_sha256", "wrong"), ("model_sha256", "wrong"),
                           ("prompt_tokens", 3), ("generated_tokens", 5), ("decode_seconds", 0),
                           ("prefill_seconds", float("nan"))]:
            with self.subTest(key=key), patch.dict(self.result, {key: value}):
                with self.assertRaises(ValueError):
                    self.call()
