"""New-kernel checks: vector alignment, head reuse, graph-owned logical length."""
import json,unittest
import torch
from attention import decode_attention,load_extension,reference_attention
from common import ROOT,errors
from triton_attention import triton_decode

RECORDS=[]
class V2Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):load_extension();torch.manual_seed(20261204)
 def check(self,b,hq,hk,t,d,offset=False):
  dtype=torch.float16
  def random_view(shape):
   if offset:
    backing=torch.randn(__import__('math').prod(shape)+1,device='cuda',dtype=dtype)
    return backing[1:].view(shape)
   return torch.randn(shape,device='cuda',dtype=dtype)
  q=random_view((b,hq,1,d));k=random_view((b,hk,t,d));v=random_view(tuple(k.shape))
  expected=reference_attention(q,k,v)
  for name in ['vectorsingle','vector128','vector256','triton128','triton256','tensor128']:
   actual=decode_attention(q,k,v,strategy=name)
   torch.testing.assert_close(actual.double(),expected,atol=0.002,rtol=0.002)
   RECORDS.append({'shape':[b,hq,hk,t,d],'method':name,'offset':offset,**errors(actual,expected)})
 def test_tail_and_group_shapes(self):
  for shape in [(1,14,2,1,64),(1,14,2,129,64),(2,16,4,513,128),(1,16,2,2049,256),
                (4,8,8,255,64),(1,32,1,1025,64),(2,6,2,777,128)]:self.check(*shape)
 def test_unaligned_pointer(self):self.check(2,14,2,131,64,offset=True)
 def test_dynamic_length_and_poisoned_tail(self):
  q=torch.randn(1,14,1,64,device='cuda',dtype=torch.float16)
  k=torch.randn(1,2,1024,64,device='cuda',dtype=q.dtype);v=torch.randn_like(k)
  length=torch.tensor(1,device='cuda',dtype=torch.long)
  original_k=k.clone();original_v=v.clone()
  for visible in [1,31,127,128,129,513,1023]:
   k.copy_(original_k);v.copy_(original_v)
   k[:,:,visible:]=float('nan');v[:,:,visible:]=float('nan')
   length.fill_(visible)
   expected=reference_attention(q,k[:,:,:visible],v[:,:,:visible])
   for tensor in [False,True]:
    actual=triton_decode(q,k,v,length=length,chunk=128,tensor_cores=tensor)
    torch.testing.assert_close(actual.double(),expected,atol=0.002,rtol=0.002)
   actual=torch.ops.gqa_decode_p3.cached(q,k,v,length,256,0.125)
   torch.testing.assert_close(actual.double(),expected,atol=0.002,rtol=0.002)
 def test_replay_reads_new_logical_length(self):
  q=torch.randn(1,14,1,64,device='cuda',dtype=torch.float16)
  k=torch.randn(1,2,1024,64,device='cuda',dtype=q.dtype);v=torch.randn_like(k)
  length=torch.tensor(127,device='cuda',dtype=torch.long)
  for _ in range(3):triton_decode(q,k,v,length=length,chunk=128,tensor_cores=True)
  graph=torch.cuda.CUDAGraph()
  with torch.cuda.graph(graph):output=triton_decode(q,k,v,length=length,chunk=128,tensor_cores=True)
  for visible in [513,31,1024,1]:
   length.fill_(visible);graph.replay();torch.cuda.synchronize()
   torch.testing.assert_close(output.double(),reference_attention(q,k[:,:,:visible],v[:,:,:visible]),atol=0.002,rtol=0.002)
 def test_invalid_triton_inputs(self):
  q=torch.randn(1,14,1,64,device='cuda',dtype=torch.float16)
  k=torch.randn(1,2,129,64,device='cuda',dtype=q.dtype)
  for fn in [lambda:triton_decode(q.float(),k,k),lambda:triton_decode(q[:,:13],k,k),
             lambda:triton_decode(q,k,k,chunk=17),lambda:triton_decode(q,k,k,length=torch.tensor(1))]:
   with self.assertRaises(ValueError):fn()

if __name__=='__main__':
 from test_attention import AttentionTests,RECORDS as LEGACY_RECORDS
 suite=unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromTestCase(AttentionTests),
                          unittest.defaultTestLoader.loadTestsFromTestCase(V2Tests)])
 result=unittest.TextTestRunner(verbosity=2).run(suite)
 path=ROOT/'results/v2/correctness.json'
 path.write_text(json.dumps({'passed':result.wasSuccessful(),'tests':result.testsRun,
                 'comparisons':RECORDS,'legacy_comparisons':LEGACY_RECORDS},indent=2),encoding='utf-8')
 raise SystemExit(0 if result.wasSuccessful() else 1)
