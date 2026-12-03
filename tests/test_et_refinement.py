"""CPU regression checks for BraTS ET gating, including empty and full selections."""
import unittest

import torch

from model_segmamba.et_refinement import ETRefinement, candidate_inputs, candidate_mask


class ETRefinementTests(unittest.TestCase):
    def test_geometry_and_tumor_margin(self):
        logits = torch.zeros(2, 4, 5, 5, 5)
        logits[:, 0] = 4
        logits[0, 3, 0, 0, 0] = 8
        logits[0, 1, 4, 4, 4] = 6
        logits[0, 3, 4, 4, 4] = 5.99
        logits[1, 3] = 3.99  # Close to background, outside tumor.
        mask = candidate_mask(*candidate_inputs(logits), 1, 0.1)
        expected = torch.zeros_like(mask)
        expected[0, 0, :2, :2, :2] = True
        expected[0, 0, 4, 4, 4] = True
        self.assertTrue(torch.equal(mask, expected))

    def test_identity_and_dense_control(self):
        torch.manual_seed(42)
        decoder = torch.randn(2, 8, 4, 4, 4)
        image = torch.randn(2, 1, 4, 4, 4)
        logits = torch.randn(2, 4, 4, 4, 4, requires_grad=True)
        head = ETRefinement(8, False, 0, 0)
        self.assertTrue(torch.equal(head(decoder, image, logits), logits))
        with torch.no_grad():
            head.classifier[-1].weight.normal_()
        dense = ETRefinement(8, True, 0, 0)
        dense.load_state_dict(head.state_dict())
        mask = candidate_mask(*candidate_inputs(logits), 0, 0)
        result = head(decoder, image, logits)
        expected = torch.where(mask, dense(decoder, image, logits), logits)
        torch.testing.assert_close(result, expected)
        result.sum().backward()
        self.assertGreater(head.t1ce_features.weight.grad.abs().sum().item(), 0)

    def test_empty_candidate_backward(self):
        logits = torch.zeros(1, 4, 3, 3, 3, requires_grad=True)
        head = ETRefinement(8, False, 2, 0.15)
        out = head(torch.ones(1, 8, 3, 3, 3), torch.ones(1, 1, 3, 3, 3), logits)
        torch.testing.assert_close(out, logits)
        out.sum().backward()
        torch.testing.assert_close(logits.grad, torch.ones_like(logits))
