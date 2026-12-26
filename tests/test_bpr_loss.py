"""Numerical checks for the single-negative BPR loss used by the rerun."""

import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from models.BaseModel import GeneralModel  # noqa: E402


class TestBPRLoss(unittest.TestCase):
    def test_single_negative_matches_bpr_without_underflow(self):
        margins = torch.tensor([-2.0, -0.5, 0.0, 3.0], requires_grad=True)
        prediction = torch.stack([margins, torch.zeros_like(margins)], dim=1)
        loss = GeneralModel.loss(None, {'prediction': prediction})
        reference = -F.logsigmoid(margins).mean()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.allclose(loss, reference, atol=1e-6))

        extreme = torch.tensor([-2000.0, 2000.0], requires_grad=True)
        extreme_pred = torch.stack([extreme, torch.zeros_like(extreme)], dim=1)
        extreme_loss = GeneralModel.loss(None, {'prediction': extreme_pred})
        self.assertTrue(torch.isfinite(extreme_loss))
        extreme_loss.backward()
        self.assertTrue(torch.isfinite(extreme.grad).all())

    def test_multi_negative_objective_is_unchanged(self):
        predictions = torch.tensor([[1.0, 0.2, -0.3, 0.4]])
        actual = GeneralModel.loss(None, {'prediction': predictions})
        pos, neg = predictions[:, 0], predictions[:, 1:]
        weights = (neg - neg.max()).softmax(dim=1)
        expected = -((pos[:, None] - neg).sigmoid() * weights).sum(dim=1).log().mean()
        self.assertTrue(torch.allclose(actual, expected))


if __name__ == '__main__':
    unittest.main()
