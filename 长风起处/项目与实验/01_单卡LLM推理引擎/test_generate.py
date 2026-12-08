"""用随机初始化的微型 Qwen2 检查控制流程，不下载预训练权重。"""
import unittest
from unittest.mock import patch

import torch
from transformers import GenerationConfig, Qwen2Config, Qwen2ForCausalLM

from generate import greedy_decode


class GenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        config = Qwen2Config(
            vocab_size=64, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=128, bos_token_id=1, eos_token_id=None,
            pad_token_id=0, attention_dropout=0.0,
        )
        config._attn_implementation = "sdpa"
        cls.model = Qwen2ForCausalLM(config).eval()
        # 模拟真实 Qwen 权重附带的默认惩罚，参考对照必须显式覆盖它。
        cls.model.generation_config.repetition_penalty = 1.1

    def test_matches_framework_and_full_prefix_recompute(self):
        for length in (1, 5, 11):
            with self.subTest(prompt_length=length):
                prompt = torch.arange(2, length + 2).reshape(1, -1)
                actual = greedy_decode(self.model, prompt, 8)
                with torch.inference_mode():
                    reference = self.model.generate(
                        input_ids=prompt, attention_mask=torch.ones_like(prompt),
                        generation_config=GenerationConfig(
                            max_new_tokens=8, do_sample=False,
                            repetition_penalty=1.0,
                            eos_token_id=None, pad_token_id=0, bos_token_id=1,
                        ),
                    )[:, length:]
                    full = prompt.clone()
                    for _ in range(8):
                        output = self.model(full, use_cache=False)
                        token = output.logits[:, -1, :].argmax(-1, keepdim=True)
                        full = torch.cat([full, token], dim=1)
                self.assertTrue(torch.equal(actual, reference))
                self.assertTrue(torch.equal(actual, full[:, length:]))

    def test_prefill_then_single_token_and_fresh_request_cache(self):
        prompt = torch.tensor([[2, 3, 4, 5, 6]])
        observations = []
        forward = self.model.forward

        def record(**kwargs):
            cache = kwargs["cache"]
            observations.append((kwargs["input_ids"].shape[1],
                                 0 if cache is None else cache.get_seq_length()))
            return forward(**kwargs)

        with patch.object(self.model, "forward", side_effect=record):
            first = greedy_decode(self.model, prompt, 3)
            second = greedy_decode(self.model, prompt, 3)
        self.assertEqual(observations, [(5, 0), (1, 5), (1, 6)] * 2)
        self.assertTrue(torch.equal(first, second))

    def test_eos_including_multiple_stop_ids(self):
        prompt = torch.tensor([[2, 3, 4]])
        first = greedy_decode(self.model, prompt, 1)
        stop_id = first.item()
        actual = greedy_decode(self.model, prompt, 8, [(stop_id + 1) % 64, stop_id])
        self.assertTrue(torch.equal(actual, first))

    def test_rejects_unsupported_inputs(self):
        for prompt, count in [(torch.tensor([[2]]), 0),
                              (torch.tensor([[2], [3]]), 2),
                              (torch.empty((1, 0), dtype=torch.long), 2),
                              (torch.tensor([[2]]), 129)]:
            with self.subTest(shape=tuple(prompt.shape), count=count):
                with self.assertRaises(ValueError):
                    greedy_decode(self.model, prompt, count)


if __name__ == "__main__":
    unittest.main()
