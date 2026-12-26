"""Deterministic / brute-force checks for the BiSim feature extractor.

Run from the ReChorus1.0 directory:
    python -m unittest discover -s tests -v
"""

import itertools
import math
import sys
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from models.general.BiSim import (  # noqa: E402
    BiSim, SIGNATURE_SENTINEL, build_minhash_signatures,
)


class TinyCorpus:
    """A bipartite graph small enough to enumerate every neighbourhood by hand."""
    n_users, n_items = 6, 6
    train_clicked_set = {
        1: {1, 2, 3},
        2: {1, 2},
        3: {2, 3, 4},
        4: {1, 4},
        # user 5 and item 5 are deliberately isolated (cold-start edge case)
    }


def make_args(**kwargs):
    defaults = dict(
        device=torch.device('cpu'), model_path='', buffer=False,
        num_neg=1, dropout=0, test_all=0,
        sim_l=2, sim_p=4, sim_k=8192, emb_size=8,
        mlp_hidden='[16]', sim_head='mlp', random_seed=7, eval_batch_size=4,
        sim_grad_clip=0.0,
    )
    defaults.update(kwargs)
    return Namespace(**defaults)


def adjacency(corpus):
    adj = {}
    for u, items in corpus.train_clicked_set.items():
        adj[('u', u)] = {('i', v) for v in items}
        for v in items:
            adj.setdefault(('i', v), set()).add(('u', u))
    return adj


def hop_sets(corpus, max_l):
    """N_v^l = union over direct neighbours s of N_s^(l-1), as in the paper."""
    adj = adjacency(corpus)
    labels = [('u', u) for u in range(corpus.n_users)]
    labels += [('i', v) for v in range(corpus.n_items)]
    sets = {}
    for v in labels:
        sets[(v, 1)] = set(adj.get(v, set()))
    for l in range(2, max_l + 1):
        for v in labels:
            nbrs = set()
            for s in adj.get(v, set()):
                nbrs |= sets[(s, l - 1)]
            sets[(v, l)] = nbrs
    return sets


class TestSignatures(unittest.TestCase):
    def test_recursive_signature_equals_minhash_of_true_hop_set(self):
        corpus = TinyCorpus()
        L, K = 3, 17
        rng = np.random.default_rng(2026)
        hu = rng.integers(0, SIGNATURE_SENTINEL, size=(corpus.n_users, K), dtype=np.int32)
        hi = rng.integers(0, SIGNATURE_SENTINEL, size=(corpus.n_items, K), dtype=np.int32)
        item_sig, user_sig = build_minhash_signatures(
            corpus, n_hops=L, n_hashes=K, seed=0, node_hashes=(hu, hi))
        hs = hop_sets(corpus, L)

        for l in range(1, L + 1):
            for kind, sig, count in [('i', item_sig, corpus.n_items), ('u', user_sig, corpus.n_users)]:
                for node in range(count):
                    members = hs[((kind, node), l)]
                    if not members:
                        expected = np.full(K, SIGNATURE_SENTINEL, dtype=np.int32)
                    else:
                        member_kinds = {x[0] for x in members}
                        self.assertEqual(len(member_kinds), 1)
                        if member_kinds == {'u'}:
                            h = hu[[x[1] for x in members]]
                        else:
                            h = hi[[x[1] for x in members]]
                        expected = h.min(axis=0)
                    np.testing.assert_array_equal(sig[l - 1, node], expected)


class TestEstimator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = TinyCorpus()
        cls.model = BiSim(make_args(), cls.corpus).eval()
        cls.hs = hop_sets(cls.corpus, cls.model.sim_l)
        cls.users = torch.tensor([1, 2, 3, 4])
        cls.items = torch.tensor([[1, 2, 3, 4]] * 4)

    @staticmethod
    def multi_jaccard(sets):
        union = set().union(*sets)
        if not union:
            return 0.0
        return len(set.intersection(*sets)) / len(union)

    def exact_feature(self, u, v, l, p, item_side):
        if item_side:
            anchor = ('u', u)
            history = sorted(self.corpus.train_clicked_set.get(u, set()))
            target = ('i', v)
            groups = itertools.combinations(history, p - 1)
            combos = [([target] + [('i', x) for x in group]) for group in groups]
        else:
            history = sorted(adjacency(self.corpus).get(('i', v), set()))
            history = sorted(x[1] for x in history)
            target = ('u', u)
            groups = itertools.combinations(history, p - 1)
            combos = [([target] + [('u', x) for x in group]) for group in groups]
        scores = []
        for combo in combos:
            scores.append(self.multi_jaccard([self.hs[(node, l)] for node in combo]))
        return float(np.mean(scores)) if scores else 0.0

    def test_estimator_matches_exhaustive_multiway_jaccard(self):
        feats = self.model._extract_features(self.users, self.items).numpy()
        L, P = self.model.sim_l, self.model.sim_p
        one_direction = L * (P - 1)
        self.assertEqual(feats.shape, (4, 4, 2 * one_direction))
        for ui, u in enumerate(range(1, 5)):
            for vi, v in enumerate(range(1, 5)):
                for l in range(1, L + 1):
                    for p in range(2, P + 1):
                        off = (l - 1) * (P - 1) + (p - 2)
                        # Monte Carlo error of ~K=8192 permutations is well below 0.03.
                        expected_item = self.exact_feature(u, v, l, p, True)
                        expected_user = self.exact_feature(u, v, l, p, False)
                        self.assertAlmostEqual(feats[ui, vi, off], expected_item, delta=0.03,
                                               msg=f'item-side u={u},v={v},l={l},p={p}')
                        self.assertAlmostEqual(feats[ui, vi, one_direction + off], expected_user,
                                               delta=0.03,
                                               msg=f'user-side u={u},v={v},l={l},p={p}')

    def test_isolated_user_and_item_give_zero_similarity(self):
        feats = self.model._extract_features(
            torch.tensor([5, 1]), torch.tensor([[1, 5], [5, 1]]))
        # u5 has no training history -> all item-side features are zero.
        self.assertTrue(torch.all(feats[0, :, :6] == 0))
        # item5 has no training neighbours -> all user-side features are zero.
        self.assertTrue(torch.all(feats[0, 1, 6:] == 0))
        self.assertTrue(torch.all(feats[1, 0, 6:] == 0))
        self.assertTrue(torch.isfinite(feats).all())


class TestModelContracts(unittest.TestCase):
    def test_forward_loss_and_gradients(self):
        torch.manual_seed(7)
        model = BiSim(make_args(sim_k=32, sim_p=3), TinyCorpus())
        out = model({'user_id': torch.tensor([1, 3]),
                     'item_id': torch.tensor([[1, 4], [2, 1]])})
        self.assertEqual(tuple(out['prediction'].shape), (2, 2))
        loss = model.loss(out)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        trainable = list(model.parameters())
        self.assertTrue(all(p.grad is not None for p in trainable))
        self.assertGreater(sum(p.grad.abs().sum().item() for p in trainable), 0)

    def test_candidate_permutation_equivariance(self):
        model = BiSim(make_args(sim_k=32, sim_p=3), TinyCorpus()).eval()
        with torch.no_grad():
            normal = model({'user_id': torch.tensor([1]),
                            'item_id': torch.tensor([[1, 2]])})['prediction']
            swapped = model({'user_id': torch.tensor([1]),
                             'item_id': torch.tensor([[2, 1]])})['prediction']
        self.assertAlmostEqual(normal[0, 0].item(), swapped[0, 1].item(), places=6)
        self.assertAlmostEqual(normal[0, 1].item(), swapped[0, 0].item(), places=6)

    def test_linear_head_and_eval_feature_cache(self):
        model = BiSim(make_args(sim_k=32, sim_p=3, sim_head='linear'), TinyCorpus()).eval()
        self.assertFalse(hasattr(model, 'user_embedding'))
        data = dict(user_id=np.array([1, 3]), item_id=np.array([1, 2]),
                    neg_items=np.array([[4, 2], [1, 3]]))
        cached = model.build_eval_features(data)
        self.assertEqual(cached.shape, (2, 3, 2 * 2 * 2))
        direct = model._extract_features(
            torch.tensor([1, 3]), torch.tensor([[1, 4, 2], [2, 1, 3]])).numpy()
        np.testing.assert_allclose(cached, direct, atol=1e-6)
        u = torch.tensor([1, 3])
        out = model({'user_id': u, 'item_id': torch.tensor([[1, 4, 2], [2, 1, 3]]),
                     'candidate_features': torch.from_numpy(cached)})
        self.assertEqual(tuple(out['prediction'].shape), (2, 3))


if __name__ == '__main__':
    unittest.main()
