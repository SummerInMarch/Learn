"""无需下载权重的调度、KV 合拆与失败回收回归检查。"""
import unittest
from unittest.mock import patch
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from engine import Engine
from generate import greedy_decode


class EngineTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        config=Qwen2Config(vocab_size=64,hidden_size=32,intermediate_size=64,
                          num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,
                          max_position_embeddings=128,eos_token_id=None,pad_token_id=0)
        config._attn_implementation='sdpa'
        self.model=Qwen2ForCausalLM(config).eval()

    def test_padded_batches_and_refill_match_single_requests(self):
        sequences=[[2],[3,4,5,6,7],[8,9],[10,11,12]]
        counts=[1,6,3,4]
        expected=[greedy_decode(self.model,torch.tensor([seq]),n,()).tolist()[0] for seq,n in zip(sequences,counts)]
        for policy in ['serial','static','continuous']:
            with self.subTest(policy=policy):
                engine=Engine(self.model,policy=policy,max_batch=2)
                jobs=[engine.submit(seq,n) for seq,n in zip(sequences,counts)]
                engine.run()
                self.assertEqual([r.tokens for r in jobs],expected)
                self.assertTrue(all(not r.cache and r.reason=='length' for r in jobs))
                if policy=='continuous':
                    # 第三请求在第二请求完成前开始，且真实 decode 合批。
                    self.assertLess(jobs[2].started,jobs[1].ended)
                    self.assertTrue(any(e['phase']=='decode' and e['batch']==2 for e in engine.events))
                if policy=='static':
                    self.assertGreaterEqual(jobs[2].started,jobs[1].ended)

    def test_failure_releases_every_request_and_allows_retry(self):
        engine=Engine(self.model,max_batch=2)
        jobs=[engine.submit([2,3],3) for _ in range(3)]
        with patch.object(self.model,'forward',side_effect=RuntimeError('injected')):
            with self.assertRaises(RuntimeError):
                engine.tick()
        self.assertFalse(engine.active or engine.waiting)
        self.assertTrue(all(r.reason=='error' and not r.cache for r in jobs))
        fresh=engine.submit([2],1)
        engine.run()
        self.assertEqual(fresh.reason,'length')

    def test_limits_cancel_and_first_token_eos(self):
        engine=Engine(self.model,max_queue=1,max_input=16,max_output=16)
        for ids,count in [([],1),([2],True),([64],1),([2]*17,1),([2],17)]:
            with self.assertRaises(ValueError):
                engine.submit(ids,count)
        first=greedy_decode(self.model,torch.tensor([[2]]),1).item()
        r=engine.submit([2],8,eos_ids=[first])
        with self.assertRaises(OverflowError):
            engine.submit([3],1)
        engine.run()
        self.assertEqual(r.tokens,[first])
        self.assertEqual(r.reason,'eos')
        r=engine.submit([3],8)
        engine.tick()
        r.cancelled=True
        engine.run()
        self.assertEqual(r.reason,'cancelled')
        self.assertFalse(r.cache)


if __name__=='__main__':
    unittest.main()
