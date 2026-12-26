# -*- coding: UTF-8 -*-
"""Bidirectional multi-hop, multi-way similarity CF (BiSim).

Course reproduction of:
    Li et al., "Revisiting Collaborative Filtering by Unleashing the Power of
    Similarity", SIGIR 2026.

The implementation deliberately keeps the graph statistics outside the learned
network: all signatures and neighbourhoods are computed once from the training
interactions.  The only trainable parameters are a small user embedding and
the prediction head (MLP, or the paper's user-specific linear variant).
"""

import ast

import numpy as np
import torch
import torch.nn as nn

from models.BaseModel import GeneralModel


SIGNATURE_SENTINEL = np.iinfo(np.int32).max


def build_training_adjacency(corpus):
    """Return CSR-style bipartite adjacency lists built from training edges only."""
    n_users, n_items = corpus.n_users, corpus.n_items
    user_items, item_users_lists = [], [[] for _ in range(n_items)]
    user_ptr = np.zeros(n_users + 1, dtype=np.int64)
    for u in range(n_users):
        # Sorting makes the construction deterministic across runs.
        items = sorted(int(v) for v in corpus.train_clicked_set.get(u, set()))
        user_items.extend(items)
        user_ptr[u + 1] = len(user_items)
        for item in items:
            item_users_lists[item].append(u)
    item_ptr = np.zeros(n_items + 1, dtype=np.int64)
    item_users = []
    for item in range(n_items):
        item_users.extend(item_users_lists[item])
        item_ptr[item + 1] = len(item_users)
    return (user_ptr, np.asarray(user_items, dtype=np.int64),
            item_ptr, np.asarray(item_users, dtype=np.int64))


def build_minhash_signatures(corpus, n_hops, n_hashes, seed, node_hashes=None):
    """Build one MinHash signature per node and hop (eqs. in Sec. 3.4.2).

    N_v^(l) is the l-hop neighbourhood of node v.  For a random permutation pi:
        sig(N_v^(l+1))[k] = min_{u in N_v^(1)} sig(N_u^(l))[k].
    The returned arrays have shape [L, number_of_nodes, K].

    ``node_hashes`` is optional and only used by unit tests.  A node with an
    empty neighbourhood gets a reserved sentinel, which never matches a real
    hash value.
    """
    user_ptr, user_items, item_ptr, item_users = build_training_adjacency(corpus)
    rng = np.random.default_rng(seed)
    if node_hashes is None:
        node_hashes = (
            rng.integers(0, SIGNATURE_SENTINEL, size=(corpus.n_users, n_hashes), dtype=np.int32),
            rng.integers(0, SIGNATURE_SENTINEL, size=(corpus.n_items, n_hashes), dtype=np.int32),
        )
    hash_users, hash_items = node_hashes

    def base_signatures(opposite_hashes, ptr, neighbors, n_nodes):
        result = np.full((n_nodes, n_hashes), SIGNATURE_SENTINEL, dtype=np.int32)
        for node in range(n_nodes):
            start, end = int(ptr[node]), int(ptr[node + 1])
            if start < end:
                result[node] = opposite_hashes[neighbors[start:end]].min(axis=0)
        return result

    # Hop 1: min-hash of the direct neighbours' node hashes.
    item_sig = [base_signatures(hash_users, item_ptr, item_users, corpus.n_items)]
    user_sig = [base_signatures(hash_items, user_ptr, user_items, corpus.n_users)]
    for _ in range(1, n_hops):
        # Each side is built from the *previous-hop* signatures of its neighbours.
        next_item = base_signatures(user_sig[-1], item_ptr, item_users, corpus.n_items)
        next_user = base_signatures(item_sig[-1], user_ptr, user_items, corpus.n_users)
        item_sig.append(next_item)
        user_sig.append(next_user)
    return np.stack(item_sig), np.stack(user_sig)


class BiSim(GeneralModel):
    extra_log_args = ['sim_l', 'sim_p', 'sim_k', 'emb_size', 'sim_head']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--sim_l', type=int, default=2,
                            help='Number of neighbourhood hops L.')
        parser.add_argument('--sim_p', type=int, default=4,
                            help='Maximum group size P (p=2..P are used).')
        parser.add_argument('--sim_k', type=int, default=128,
                            help='Number of MinHash coordinates K.')
        parser.add_argument('--emb_size', type=int, default=8,
                            help='Target-user embedding size (paper uses 8).')
        parser.add_argument('--mlp_hidden', type=str, default='[64,32]',
                            help='Hidden widths of the prediction MLP.')
        parser.add_argument('--sim_head', type=str, default='mlp', choices=['mlp', 'linear'],
                            help='mlp: paper nonlinear head; linear: Ours-Lin.')
        parser.add_argument('--sim_grad_clip', type=float, default=0.0,
                            help='Gradient-norm clip for BiSim; 0 disables. Use e.g. 5 on ML1M.')
        return GeneralModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        if self.test_all:
            raise ValueError('BiSim reproduction uses ReChorus sampled top-K eval (test_all=0).')
        if args.sim_l < 1 or args.sim_p < 2 or args.sim_k < 1:
            raise ValueError('Require sim_l>=1, sim_p>=2, sim_k>=1.')
        self.sim_l = args.sim_l
        self.sim_p = args.sim_p
        self.sim_k = args.sim_k
        self.emb_size = args.emb_size
        self.sim_head = args.sim_head
        self.grad_clip_norm = args.sim_grad_clip
        # Accept a literal such as '[64, 32]' without evaluating arbitrary code.
        self.hidden = list(ast.literal_eval(args.mlp_hidden)) if isinstance(args.mlp_hidden, str) else list(args.mlp_hidden)
        self.eval_batch_size = getattr(args, 'eval_batch_size', 256)

        (user_ptr, user_items, item_ptr, item_users) = build_training_adjacency(corpus)
        item_sig, user_sig = build_minhash_signatures(
            corpus, self.sim_l, self.sim_k, seed=args.random_seed)

        # Derived graph statistics: no need to serialise them in the checkpoint.
        for name, arr in [
            ('user_ptr', user_ptr), ('user_items', user_items),
            ('item_ptr', item_ptr), ('item_users', item_users),
        ]:
            self.register_buffer(name, torch.from_numpy(arr), persistent=False)
        self.register_buffer('item_sig', torch.from_numpy(item_sig), persistent=False)
        self.register_buffer('user_sig', torch.from_numpy(user_sig), persistent=False)
        self._define_params()
        self.apply(self.init_weights)

    @property
    def num_features(self):
        return 2 * self.sim_l * (self.sim_p - 1)

    def _define_params(self):
        if self.sim_head == 'linear':
            # Eq. (4) of the paper: a user-specific linear weight vector w_u.
            self.linear_weight = nn.Embedding(self.user_num, self.num_features)
        else:
            self.user_embedding = nn.Embedding(self.user_num, self.emb_size)
            layers, width = [], self.num_features + self.emb_size
            for hidden in self.hidden:
                layers.append(nn.Linear(width, hidden))
                layers.append(nn.ReLU())
                width = hidden
            layers.append(nn.Linear(width, 1))
            self.predictor = nn.Sequential(*layers)

    @staticmethod
    def _falling_factorial_features(counts, degrees, p_max):
        """Convert signature-match counts to aggregated multi-way similarities.

        counts: [B, C, K], integer-valued float tensor, counting matching
        signatures among the anchor's direct training neighbours.
        degrees: [B] or [B, C], number of those direct neighbours.
        For each p:
          mu_p = mean_k prod_{m=0}^{p-2} (n_k - m) / (d - m).
        This is the mean p-way Jaccard over all groups of p-1 neighbours.
        """
        if degrees.dim() == 1:
            degrees = degrees[:, None]
        degrees = degrees[:, :, None]
        counts = counts.float()
        d_float = degrees.to(counts.dtype)
        outputs = []
        for p in range(2, p_max + 1):
            valid = degrees >= (p - 1)
            safe_d = torch.where(valid, d_float, torch.ones_like(d_float))
            ratio = torch.ones_like(counts)
            for m in range(p - 1):
                ratio = ratio * (counts - m).clamp(min=0) / (safe_d - m)
            mu = ratio.mean(dim=-1)
            outputs.append(torch.where(valid[..., 0], mu, torch.zeros_like(mu)))
        return torch.stack(outputs, dim=-1)

    def _gather_ragged_neighbors(self, row_ids, ptr, flat):
        """Gather CSR rows for a tensor of source node ids."""
        start = ptr[row_ids]
        lengths = ptr[row_ids + 1] - start
        total = int(lengths.sum().item())
        if total == 0:
            return flat.new_empty(0)
        token_rows = torch.repeat_interleave(
            torch.arange(row_ids.numel(), device=row_ids.device), lengths, output_size=total)
        first_positions = torch.repeat_interleave(
            torch.cumsum(lengths, dim=0) - lengths, lengths, output_size=total)
        offsets = torch.arange(total, device=row_ids.device) - first_positions
        return flat[start[token_rows] + offsets]

    @torch.no_grad()
    def _extract_features(self, users, items):
        """Compute the 2*L*(P-1) bidirectional features for [B, C] candidates.

        Feature order: all item-side signals (target item vs. groups from the
        user's history), then all user-side signals (target user vs. groups
        from the candidate item's neighbours).  Inside each direction we order
        by l=1..L, then p=2..P.
        """
        batch_size, candidate_num = items.shape
        user_ids = users.unsqueeze(1).expand(-1, candidate_num)
        user_degrees = self.user_ptr[users + 1] - self.user_ptr[users]
        # Histories of the batch users.  They are shared by all candidates.
        history_items = self._gather_ragged_neighbors(users, self.user_ptr, self.user_items)
        history_row_ids = torch.repeat_interleave(
            torch.arange(batch_size, device=users.device), user_degrees,
            output_size=history_items.numel())

        item_feature_groups = []
        user_feature_groups = []
        for hop in range(self.sim_l):
            # ---------- item side: target item vs. groups of user-history items ----------
            item_counts = torch.zeros(
                (batch_size, candidate_num, self.sim_k), dtype=torch.float32, device=users.device)
            hist_item_sig = self.item_sig[hop][history_items]
            for c in range(candidate_num):
                if history_items.numel() == 0:
                    break
                query = self.item_sig[hop][items[:, c]][history_row_ids]
                equal = hist_item_sig == query
                item_counts[:, c].index_add_(0, history_row_ids, equal.float())
            item_feature_groups.append(
                self._falling_factorial_features(item_counts, user_degrees, self.sim_p))

            # ---------- user side: target user vs. groups of item-neighbour users ----------
            user_degrees_for_pair = torch.zeros(
                (batch_size, candidate_num), dtype=torch.long, device=users.device)
            user_counts = torch.zeros(
                (batch_size, candidate_num, self.sim_k), dtype=torch.float32, device=users.device)
            target_user_sig = self.user_sig[hop][user_ids]  # [B, C, K]
            for c in range(candidate_num):
                candidate_items = items[:, c]
                degrees = self.item_ptr[candidate_items + 1] - self.item_ptr[candidate_items]
                user_degrees_for_pair[:, c] = degrees
                neighbors = self._gather_ragged_neighbors(
                    candidate_items, self.item_ptr, self.item_users)
                if neighbors.numel() == 0:
                    continue
                token_rows = torch.repeat_interleave(
                    torch.arange(batch_size, device=users.device), degrees,
                    output_size=neighbors.numel())
                neighbor_sig = self.user_sig[hop][neighbors]
                query = target_user_sig[:, c][token_rows]
                equal = neighbor_sig == query
                user_counts[:, c].index_add_(0, token_rows, equal.float())
            user_feature_groups.append(
                self._falling_factorial_features(user_counts, user_degrees_for_pair, self.sim_p))

        return torch.cat(item_feature_groups + user_feature_groups, dim=-1)

    @torch.no_grad()
    def build_eval_features(self, data):
        """Precompute [N, C, F] features once for the fixed dev/test candidates."""
        users = np.asarray(data['user_id'], dtype=np.int64)
        positives = np.asarray(data['item_id'], dtype=np.int64)[:, None]
        negatives = np.asarray(data['neg_items'], dtype=np.int64)
        candidates = np.concatenate([positives, negatives], axis=1)
        chunks = []
        for start in range(0, len(users), self.eval_batch_size):
            end = start + self.eval_batch_size
            u = torch.as_tensor(users[start:end], dtype=torch.long, device=self.device)
            c = torch.as_tensor(candidates[start:end], dtype=torch.long, device=self.device)
            chunks.append(self._extract_features(u, c).cpu())
        return torch.cat(chunks, dim=0).numpy()

    def forward(self, feed_dict):
        users, items = feed_dict['user_id'], feed_dict['item_id']
        if 'candidate_features' in feed_dict:
            features = feed_dict['candidate_features'].float()
        else:
            features = self._extract_features(users, items)

        if self.sim_head == 'linear':
            weights = self.linear_weight(users).unsqueeze(1)  # [B, 1, F]
            prediction = (features * weights).sum(dim=-1)  # [B, C]
        else:
            user_vector = self.user_embedding(users).unsqueeze(1).expand(-1, items.shape[1], -1)
            prediction = self.predictor(torch.cat([features, user_vector], dim=-1)).squeeze(-1)
        return {'prediction': prediction}

    class Dataset(GeneralModel.Dataset):
        def __init__(self, model, corpus, phase):
            super().__init__(model, corpus, phase)
            self.candidate_features = None
            if phase != 'train':
                self.candidate_features = model.build_eval_features(self.data)

        def _get_feed_dict(self, index):
            feed_dict = super()._get_feed_dict(index)
            if self.candidate_features is not None:
                feed_dict['candidate_features'] = self.candidate_features[index]
            return feed_dict
