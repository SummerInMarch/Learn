"""固定KV布局、拒绝回退、请求隔离和异常重试的真实模型检查。"""
import unittest
from unittest.mock import patch

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from fast_runtime import FastDecoder
from policies import Policy
from speculative import Decoder
from fast_policy import GraphCostPolicy
from policies import Observation


class FastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(823)
        c = Qwen2Config(vocab_size=32, hidden_size=32, intermediate_size=64,
                       num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                       max_position_embeddings=1024, sliding_window=None,
                       eos_token_id=31, bos_token_id=1, pad_token_id=0)
        cls.old = Decoder(Qwen2ForCausalLM(c).eval(), Qwen2ForCausalLM(c).eval(), max_output=128)
        cls.fast = FastDecoder(cls.old, use_graph=False)

    def test_static_vs_dynamic_all_policies(self):
        for ids in ([1], [1, 2, 3, 4], [3, 5] * 50):
            for n in (1, 2, 17, 32):
                ref = self.old.generate(ids, n).token_ids
                for mode in ("direct", "fixed", "cost"):
                    self.assertEqual(ref, self.fast.generate(ids, n, policy=Policy(mode)).token_ids)

    def test_eos_and_budget(self):
        ref = self.old.generate([1, 2, 3], 12)
        for stop in ref.token_ids[:3]:
            expected = self.old.generate([1, 2, 3], 12, eos_ids=[stop])
            actual = self.fast.generate([1, 2, 3], 12, eos_ids=[stop], policy=Policy("fixed", 4))
            self.assertEqual(expected.token_ids, actual.token_ids)
            self.assertEqual(actual.finish_reason, "eos")

    def test_request_isolation_and_reset(self):
        first = self.fast.generate([1, 3, 5], 10).token_ids
        self.fast.generate([7] * 100, 64, policy=Policy("fixed", 8))
        self.assertEqual(first, self.fast.generate([1, 3, 5], 10).token_ids)
        self.assertEqual(self.fast.live_caches, 0)
        self.assertEqual(self.fast.target.cache.length, 0)
        self.assertEqual(self.fast.draft.cache.length, 0)

    def test_failure_reset_and_retry(self):
        with patch.object(self.fast.target, "step", side_effect=RuntimeError("injected")):
            with self.assertRaises(RuntimeError):
                self.fast.generate([1, 2], 12, policy=Policy("fixed"))
        self.assertEqual(self.fast.target.cache.length, 0)
        self.assertEqual(self.fast.draft.cache.length, 0)
        self.assertEqual(len(self.fast.generate([1, 2], 12).token_ids), 12)

    def test_validation(self):
        for ids, n in (([], 2), ([32], 2), ([True], 2), ([1], 0), ([1], 129)):
            with self.assertRaises(ValueError):
                self.fast.generate(ids, n)

    def test_graph_policy_amortizes_startup_and_skips_short_output(self):
        calibration = dict(target={i: 10 if i == 1 else 12 for i in range(1, 10)},
                           draft={1: 2, 2: 3}, draft_prefill={32: 30, 256: 60})
        p = GraphCostPolicy(calibration)
        p.set_context(32, 64)
        self.assertEqual(p.choose(15), 0)
        self.assertGreater(p.choose(63), 0)
        original_cost = p.unit_draft
        p.observe_timed(Observation(4, 4, 5, 100, 12, 113), draft_prefill=True, sync_tokens=100)
        self.assertEqual(p.unit_draft, original_cost)
        for _ in range(15):
            p.observe_timed(Observation(4, 0, 1, 12, 12, 25), sync_tokens=1)
        self.assertEqual(p.choose(50), 0)


if __name__ == "__main__":
    unittest.main()
