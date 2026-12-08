"""强制接受/拒绝边界与真实随机 Qwen2 的缓存对照。"""
import gc
from types import SimpleNamespace
import unittest
import weakref

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from policies import Observation, Policy
from speculative import Decoder, crop_to


class ToyCache:
    def __init__(self):
        self.tokens = []

    def get_seq_length(self):
        return len(self.tokens)

    def crop(self, n):
        if n > 0:
            raise ValueError("只接受相对裁剪")
        if n:
            self.tokens = self.tokens[:n]


class ToyModel(torch.nn.Module):
    def __init__(self, mismatch=False, eos_at=None, fail_at=None):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.config = SimpleNamespace(model_type="qwen2", vocab_size=32, max_position_embeddings=128)
        self.mismatch, self.eos_at, self.fail_at = mismatch, eos_at, fail_at
        self.refs = []

    def forward(self, input_ids, cache=None, use_cache=True, logits_to_keep=1):
        cache = ToyCache() if cache is None else cache
        self.refs.append(weakref.ref(cache))
        logits = []
        for token in input_ids[0].tolist():
            cache.tokens.append(token)
            if self.fail_at == len(cache.tokens):
                raise RuntimeError("injected forward failure")
            predicted = (sum(cache.tokens) * 7 + len(cache.tokens)) % 30
            if self.mismatch and len(cache.tokens) % 3 == 0:
                predicted = (predicted + 1) % 30
            if self.eos_at == len(cache.tokens):
                predicted = 31
            scores = torch.full((32,), -100., device=self.weight.device)
            scores[predicted] = 100.
            logits.append(scores)
        return SimpleNamespace(cache=cache, logits=torch.stack(logits[-logits_to_keep:]).unsqueeze(0))


def toy(mismatch=False, eos_at=None):
    return Decoder(ToyModel(eos_at=eos_at).eval(), ToyModel(mismatch, eos_at).eval(), max_input=64, max_output=64)


class SpeculativeTests(unittest.TestCase):
    def test_all_accepted_bonus_and_caches(self):
        d = toy()
        actual = d.generate([1, 2], 22, policy=Policy("fixed", length=4))
        expected = d.generate([1, 2], 22)
        self.assertEqual(actual.token_ids, expected.token_ids)
        self.assertTrue(all(r["accepted"] == r["proposed"] for r in actual.rounds))
        self.assertTrue(any(r["emitted"] == 5 for r in actual.rounds))
        self.assertEqual(d.live_caches, 0)
        gc.collect()
        self.assertTrue(all(r() is None for r in d.target.refs + d.draft.refs))

    def test_rejections_rollback_and_lengths(self):
        d = toy(True)
        for n in (1, 2, 3, 7, 19, 32):
            ref = d.generate([3, 4, 5], n).token_ids
            for k in (1, 2, 4, 8):
                result = d.generate([3, 4, 5], n, policy=Policy("fixed", k))
                self.assertEqual(ref, result.token_ids)
                total = 4
                for r in result.rounds:
                    total += r["emitted"]
                    self.assertEqual(r["target_cache_length"], total - 1)
                    self.assertLessEqual(r["draft_cache_length"], total - 1)

    def test_eos_first_accepted_and_correction(self):
        for eos_at in (2, 3, 4, 5, 9):
            for mismatch in (False, True):
                d = toy(mismatch, eos_at)
                expected = d.generate([1, 2], 24, eos_ids=[31])
                actual = d.generate([1, 2], 24, eos_ids=[31], policy=Policy("fixed", 4))
                self.assertEqual(actual.token_ids, expected.token_ids)
                self.assertEqual(actual.finish_reason, "eos")
                self.assertEqual(actual.token_ids[-1], 31)
                self.assertEqual(len(actual.token_ready_ms), len(actual.token_ids))

    def test_all_policies_and_no_cross_request_state(self):
        d = toy(True)
        expected = d.generate([2, 3], 45).token_ids
        for name in ("heuristic", "confidence", "cost"):
            actual = d.generate([2, 3], 45, policy=Policy(name))
            self.assertEqual(expected, actual.token_ids)
        p = Policy("cost")
        d.generate([2, 3], 10, policy=p)
        with self.assertRaises(ValueError):
            d.generate([2, 3], 10, policy=p)

    def test_target_forward_exception_releases_and_recovers(self):
        d = toy()
        d.target.fail_at = 6
        with self.assertRaisesRegex(RuntimeError, "injected"):
            d.generate([1, 2], 12, policy=Policy("fixed"))
        self.assertEqual(d.live_caches, 0)
        gc.collect()
        self.assertTrue(all(r() is None for r in d.target.refs + d.draft.refs))
        d.target.fail_at = None
        self.assertEqual(len(d.generate([1, 2], 12).token_ids), 12)

    def test_draft_forward_exception_releases(self):
        d = toy()
        d.draft.fail_at = 4
        with self.assertRaises(RuntimeError):
            d.generate([1, 2], 12, policy=Policy("fixed"))
        gc.collect()
        self.assertTrue(all(r() is None for r in d.target.refs + d.draft.refs))
        self.assertEqual(d.live_caches, 0)

    def test_input_budgets(self):
        d = toy()
        for ids, n in (([], 3), ([32], 3), ([True], 3), ([1] * 65, 3), ([1], 0), ([1], 65)):
            with self.assertRaises(ValueError):
                d.generate(ids, n)
        d.target.config.max_position_embeddings = 4
        with self.assertRaises(ValueError):
            d.generate([1, 2], 3)

    def test_crop_rejects_growth(self):
        c = ToyCache()
        c.tokens = [1, 2, 3]
        crop_to(c, 1)
        self.assertEqual(c.tokens, [1])
        with self.assertRaises(ValueError):
            crop_to(c, 2)

    def test_cost_stops_and_reprobes(self):
        p = Policy("cost")
        for _ in range(3):
            p.observe(Observation(0, 0, 1, 0, 10, 10))
        for _ in range(2):
            p.observe(Observation(2, 0, 1, 20, 12, 33))
        self.assertEqual(p.choose(40), 0)
        for _ in range(5):
            self.assertEqual(p.choose(40), 0)
        self.assertEqual(p.choose(40), 2)
        p.allow_stop = False
        p.observe(Observation(2, 0, 1, 20, 12, 33))
        self.assertGreater(p.choose(40), 0)

    def test_cost_selects_profitable_length(self):
        p = Policy("cost")
        for _ in range(3):
            p.observe(Observation(0, 0, 1, 0, 20, 20))
        for _ in range(2):
            p.observe(Observation(2, 2, 3, 2, 15, 18))
        self.assertGreater(p.choose(40), 0)

    def test_random_qwen_real_cache_against_uncached(self):
        torch.manual_seed(71)
        torch.set_num_threads(1)
        config = Qwen2Config(vocab_size=32, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                             max_position_embeddings=128, sliding_window=None,
                             bos_token_id=1, eos_token_id=31, pad_token_id=0)
        target, draft = Qwen2ForCausalLM(config).eval(), Qwen2ForCausalLM(config).eval()
        d = Decoder(target, draft, max_input=64, max_output=64)
        for prompt in ([1], [1, 3, 5, 7], [2] * 20):
            history, ref = prompt.copy(), []
            with torch.inference_mode():
                for _ in range(21):
                    nxt = target(input_ids=torch.tensor([history]), use_cache=False).logits[0, -1].argmax().item()
                    history.append(nxt)
                    ref.append(nxt)
            self.assertEqual(ref, d.generate(prompt, 21).token_ids)
            for name in ("fixed", "heuristic", "confidence", "cost"):
                self.assertEqual(ref, d.generate(prompt, 21, policy=Policy(name)).token_ids)


if __name__ == "__main__":
    unittest.main()
