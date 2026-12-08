"""Check lookup proposal and exact target verification, including forced branches."""
import unittest
from types import SimpleNamespace
import torch
from transformers import Qwen2Config,Qwen2ForCausalLM
from lookup_decode import LookupDecoder,propose

class Cache:
 def __init__(self):self.length=0
 def get_seq_length(self):return self.length
 def crop(self,delta):self.length+=delta

class CyclicModel(torch.nn.Module):
 def __init__(self):
  super().__init__();self.weight=torch.nn.Parameter(torch.zeros(1))
  self.config=SimpleNamespace(model_type='qwen2',use_sliding_window=False,vocab_size=17,max_position_embeddings=2048)
 def forward(self,input_ids,cache=None,**kwargs):
  cache=Cache() if cache is None else cache;cache.length+=input_ids.shape[1]
  logits=torch.full((*input_ids.shape,17),-100.,device=input_ids.device)
  logits.scatter_(-1,(input_ids%4+1).unsqueeze(-1),100.)
  return SimpleNamespace(logits=logits,cache=cache)

class LookupTests(unittest.TestCase):
 def setUp(self):self.decoder=LookupDecoder(CyclicModel().eval())
 def test_proposal_uses_observed_history(self):
  self.assertEqual(propose([1,2,3,4,5,6,1,2,3,4],4),[5,6,1,2])
  self.assertEqual(propose([1,2,3,4],8),[])
 def test_full_accept_and_budget(self):
  for count in [1,2,7,17,64]:
   ids=[1,2,3,4]*4
   a=self.decoder.generate(ids,count);b=self.decoder.generate(ids,count,lookup=False)
   self.assertEqual(a['token_ids'],b['token_ids'])
   self.assertEqual(a['cache_length'],len(ids)+count-1)
   if count>8:self.assertGreater(a['accepted'],0);self.assertLess(a['target_forwards'],count)
 def test_rejection_and_eos(self):
  ids=[1,2,3,4,8,9,10,1,2,3,4]
  for eos in [(),(1,),(3,)]:
   a=self.decoder.generate(ids,32,eos);b=self.decoder.generate(ids,32,eos,lookup=False)
   self.assertEqual(a['token_ids'],b['token_ids'])
 def test_random_real_qwen_cache(self):
  torch.manual_seed(12)
  model=Qwen2ForCausalLM(Qwen2Config(vocab_size=32,hidden_size=32,intermediate_size=64,
        num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=128,
        use_sliding_window=False,sliding_window=None)).eval()
  decoder=LookupDecoder(model)
  for ids in [[3,4,5,6]*3,[2,7,8,9]]:
   self.assertEqual(decoder.generate(ids,19)['token_ids'],decoder.generate(ids,19,lookup=False)['token_ids'])
 def test_invalid_input(self):
  for ids,count in [([],4),([99],4),([1,2],0),([1,2],129)]:
   with self.assertRaises(ValueError):self.decoder.generate(ids,count)

if __name__=='__main__':unittest.main(verbosity=2)
