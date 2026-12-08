"""GPU correctness and API-boundary tests, against independent FP64 math."""
import unittest

import torch

from attention import decode_attention, load_extension, reference_attention, row_operation
from common import STRATEGIES, environment, errors, save_json

RECORDS = []


class AttentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        load_extension()
        torch.manual_seed(20261203)

    def check_case(self, batch, hq, hkv, length, dim, dtype, mode='random'):
        q = torch.randn(batch, hq, 1, dim, device='cuda', dtype=dtype)
        k = torch.randn(batch, hkv, length, dim, device='cuda', dtype=dtype)
        v = torch.randn_like(k)
        if mode == 'large':
            q *= 30
            k *= 30
        elif mode == 'uniform':
            q.zero_()
        elif mode == 'strided':
            # Noncontiguous KV views and query head/batch strides stay valid.
            k = torch.stack([k, k], dim=3)[:, :, :, 0, :]
            v = torch.stack([v, v], dim=3)[:, :, :, 1, :]
            q = torch.cat([q, q], dim=1)[:, ::2]
        expected = reference_attention(q, k, v)
        tolerance = 2e-3 if dtype == torch.float16 else (2e-3 if mode == 'large' else 2e-5)
        for strategy in STRATEGIES:
            with self.subTest(shape=list(k.shape), dtype=dtype, mode=mode, strategy=strategy):
                actual = decode_attention(q, k, v, strategy=strategy)
                torch.testing.assert_close(actual.double(), expected, atol=tolerance, rtol=tolerance)
                RECORDS.append({'shape_q': list(q.shape), 'shape_k': list(k.shape),
                                'dtype': str(dtype), 'mode': mode, 'strategy': strategy,
                                **errors(actual, expected)})

    def test_random_and_tail_shapes(self):
        for dtype in [torch.float16, torch.float32]:
            for length in [1, 31, 127, 128, 129, 255, 257, 511, 513, 1025, 2049, 4097, 8192]:
                self.check_case(1, 14, 2, length, 64, dtype)

    def test_gqa_mha_and_mqa(self):
        for batch, hq, hkv, length, dim in [(2, 16, 4, 769, 128), (4, 8, 8, 1025, 64),
                                            (1, 16, 1, 4097, 256), (2, 6, 2, 129, 256)]:
            for dtype in [torch.float16, torch.float32]:
                self.check_case(batch, hq, hkv, length, dim, dtype)

    def test_uniform_logits_and_stability(self):
        for mode in ['uniform', 'large']:
            for dtype in [torch.float16, torch.float32]:
                self.check_case(2, 8, 2, 1025, 128, dtype, mode)

    def test_noncontiguous_outer_strides(self):
        self.check_case(2, 14, 2, 777, 64, torch.float16, 'strided')

    def test_nondefault_stream(self):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            q = torch.randn(1, 8, 1, 64, device='cuda', dtype=torch.float16)
            k = torch.randn(1, 2, 1025, 64, device='cuda', dtype=q.dtype)
            v = k * 0.7
            actual = decode_attention(q, k, v)
            expected = reference_attention(q, k, v)
        stream.synchronize()
        torch.testing.assert_close(actual.double(), expected, atol=2e-3, rtol=2e-3)

    def test_nondefault_scale(self):
        q = torch.randn(1, 8, 1, 64, device='cuda')
        k = torch.randn(1, 2, 129, 64, device='cuda')
        actual = decode_attention(q, k, k, scale=0.31)
        torch.testing.assert_close(actual.double(), reference_attention(q, k, k, scale=0.31), atol=2e-5, rtol=2e-5)

    def test_invalid_inputs(self):
        q = torch.randn(1, 8, 1, 64, device='cuda')
        k = torch.randn(1, 2, 17, 64, device='cuda')
        invalid = [
            lambda: decode_attention(q, k, k.half()),
            lambda: decode_attention(q[:, :7], k, k),
            lambda: decode_attention(q.expand(-1, -1, 2, -1), k, k),
            lambda: decode_attention(q, k[:, :, :0], k[:, :, :0]),
            lambda: decode_attention(q[..., ::2], k[..., ::2], k[..., ::2]),
            lambda: decode_attention(q.requires_grad_(), k, k),
            lambda: decode_attention(q.detach(), k, k, scale=float('nan')),
            lambda: decode_attention(q.detach(), k, k, strategy='bad'),
            lambda: torch.ops.gqa_decode_p3.forward(q.detach(), k, k, 13, 0.125),
        ]
        for operation in invalid:
            with self.subTest(operation=operation):
                with self.assertRaises((RuntimeError, ValueError)):
                    operation()

    def test_preparatory_operations(self):
        for dtype in [torch.float16, torch.float32]:
            for width in [1, 37, 768, 4096]:
                x = torch.randn(7, width, device='cuda', dtype=dtype)
                refs = {'sum': x.float().sum(-1), 'softmax': x.float().softmax(-1),
                        'rmsnorm': x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)}
                for kind, expected in refs.items():
                    torch.testing.assert_close(row_operation(x, kind).float(), expected,
                                               atol=0.01 if kind == 'sum' else 0.002, rtol=0.002)

    def test_adapter_uses_kernel(self):
        from model_adapter import DecodeBackend
        module = torch.nn.Module().eval()
        module.num_key_value_groups = 4
        module.is_causal = True
        backend = DecodeBackend('auto')
        q = torch.randn(1, 8, 1, 64, device='cuda', dtype=torch.float16)
        k = torch.randn(1, 2, 513, 64, device='cuda', dtype=q.dtype)
        actual, _ = backend(module, q, k, k, None, scaling=0.125)
        torch.testing.assert_close(actual.transpose(1, 2).double(), reference_attention(q, k, k), atol=2e-3, rtol=2e-3)
        self.assertEqual(backend.counts['custom_decode'], 1)

    def test_adapter_preserves_mask(self):
        from model_adapter import DecodeBackend
        from transformers.integrations.sdpa_attention import sdpa_attention_forward
        module = torch.nn.Module().eval()
        module.num_key_value_groups = 4
        module.is_causal = True
        backend = DecodeBackend('auto')
        q = torch.randn(2, 8, 1, 64, device='cuda', dtype=torch.float16)
        k = torch.randn(2, 2, 129, 64, device='cuda', dtype=q.dtype)
        mask = torch.zeros(2, 1, 1, 129, device='cuda', dtype=q.dtype)
        mask[..., 64:] = -torch.inf
        actual, _ = backend(module, q, k, k, mask, scaling=0.125)
        expected, _ = sdpa_attention_forward(module, q, k, k, mask, scaling=0.125)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        self.assertEqual(backend.counts['mask'], 1)
        self.assertEqual(backend.counts['custom_decode'], 0)

    def test_adapter_preserves_causal_prefill(self):
        from model_adapter import DecodeBackend
        from transformers.integrations.sdpa_attention import sdpa_attention_forward
        module = torch.nn.Module().eval()
        module.num_key_value_groups = 4
        module.is_causal = True
        backend = DecodeBackend('auto')
        q = torch.randn(1, 8, 17, 64, device='cuda', dtype=torch.float16)
        k = torch.randn(1, 2, 17, 64, device='cuda', dtype=q.dtype)
        actual, _ = backend(module, q, k, k, None, scaling=0.125)
        expected, _ = sdpa_attention_forward(module, q, k, k, None, scaling=0.125)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        self.assertEqual(backend.counts['prefill'], 1)

    def test_registered_mask_backend(self):
        from model_adapter import register_backends
        from transformers import AttentionMaskInterface
        from transformers.masking_utils import sdpa_mask
        register_backends()
        self.assertIs(AttentionMaskInterface()['p3_auto'], sdpa_mask)


if __name__ == '__main__':
    with torch.inference_mode(False):
        result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(AttentionTests))
    save_json('correctness.json', {'passed': result.wasSuccessful(), 'tests': result.testsRun,
                                  'comparisons': RECORDS, 'environment': environment()})
    raise SystemExit(0 if result.wasSuccessful() else 1)
