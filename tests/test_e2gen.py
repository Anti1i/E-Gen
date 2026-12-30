"""Offline checks on a small client graph and archived per-seed scores."""

import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected

import run_e2gen
import summarize
from core.correction import correct, exact_matches
from core.datasets import assign_node_groups
from core.protocol import isolate, reseed
from core.robust_model import E2GCN, fit, prepare


def client():
    # Nodes 0 and 8 have the same neighbors. Node 9 is isolated.
    pairs = torch.tensor(
        [
            [0, 1],
            [0, 2],
            [1, 2],
            [1, 3],
            [2, 4],
            [2, 5],
            [3, 5],
            [4, 5],
            [6, 3],
            [6, 7],
            [7, 4],
            [8, 1],
            [8, 2],
        ]
    )
    ids = torch.arange(10)
    return assign_node_groups(
        Data(
            x=torch.arange(60).reshape(10, 6).float() / 60,
            y=torch.tensor([0, 0, 1, 1, 1, 0, 0, 1, 0, 1]),
            edge_index=to_undirected(pairs.T),
            train_mask=ids < 6,
            val_mask=(ids >= 6) & (ids < 8),
            test_mask=ids >= 8,
        )
    )


class ProtocolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        reseed(19)
        self.raw = client()
        self.c = isolate(self.raw, 2)

    def test_test_labels_and_evaluation_groups_are_hidden(self):
        other = self.raw.clone()
        other.y[other.test_mask] = 1 - other.y[other.test_mask]
        other = assign_node_groups(other)
        other.weakness_score.fill_(0)
        other.is_deficit.fill_(1)
        alt = isolate(other, 2)
        for key, _ in self.c:
            self.assertTrue(torch.equal(self.c[key], alt[key]), key)
        self.assertTrue((self.raw.y[self.raw.test_mask] >= 0).all())
        self.assertTrue((self.c.y[self.c.test_mask] == -1).all())
        self.assertTrue(self.c.is_deficit.any())
        self.assertFalse(self.c.is_deficit[~self.c.train_mask].any())
        self.assertFalse(self.c.weakness_score[~self.c.train_mask].any())

    def test_correction_uses_only_training_anchors(self):
        z = torch.randn(10, 2)
        weights = [2.5, 0.35, 1, 1]
        with self.assertRaises(ValueError):
            correct(self.raw, z, 2, weights)
        out = correct(self.c, z, 2, weights)
        alt = self.raw.clone()
        alt.y[alt.val_mask] = 1 - alt.y[alt.val_mask]
        alt = isolate(alt, 2)
        torch.testing.assert_close(self.c.weakness_score, alt.weakness_score)
        torch.testing.assert_close(out, correct(alt, z, 2, weights))
        self.assertTrue(torch.isfinite(out).all())

    def test_nonempty_twin_ablation(self):
        z = torch.randn(10, 2)
        weights = [2.5, 0, 0, 0]
        self.assertEqual(exact_matches(self.c)[8:].tolist(), [True, False])
        off = correct(self.c, z, 2, weights, "off")
        reduced = correct(self.c, z, 2, weights, "ignore-exact")
        torch.testing.assert_close(reduced[8], off[8])
        self.assertFalse(torch.allclose(reduced[8], correct(self.c, z, 2, weights)[8]))

    def test_gcn_and_shared_synthetic_head(self):
        model = E2GCN(6, 2, 8, 0.0).eval()
        prepare(self.c, 0.0)
        z, h = model(self.c)
        ref, _ = model.encoder(5 * F.normalize(self.c.x, dim=1), self.c.edge_index)
        torch.testing.assert_close(z, ref, atol=5e-6, rtol=1e-4)
        torch.testing.assert_close(model.head(h), model.syn_forward(h, h.device))

    def test_training_and_paired_ablation(self):
        def split(*args):
            return [self.c.clone()], [self.raw], 2, 6, "example"

        with patch.object(run_e2gen, "prepare_split", split):
            full = run_e2gen.run("Cora", 19, 3)
            raw = run_e2gen.run("Cora", 19, 3, no_correction=True)
            single = run_e2gen.run("Cora", 19, 3, single=True, no_synthetic_loss=True)
        self.assertEqual(full["uncorrected"], raw["metrics"])
        self.assertEqual(full["training"], raw["training"])
        self.assertEqual(list(full["training"]), ["slow", "regular"])
        self.assertEqual(list(single["training"]), ["standard"])
        info = single["training"]["standard"]
        self.assertEqual(info["config"]["syn"], 0)
        self.assertGreater(info["generated"], 0)
        self.assertGreater(info["gate_sum"], 0)
        self.assertEqual(sorted(info["selected_rounds"]), [2, 3])
        with self.assertRaises(ValueError):
            fit([self.c], 2, 6, {}, rounds=1)


class TableTest(unittest.TestCase):
    def test_paired_rankings(self):
        scores, splits = summarize.read_scores()
        self.assertEqual(len(splits), 35)
        self.assertEqual(len(list(summarize.table_rows(scores))), 336)
        self.assertEqual(summarize.rank(scores)[0], (14, 14))
        self.assertEqual(
            [summarize.rank(scores, seed=s)[0] for s in summarize.SEEDS],
            [(14, 13), (14, 14), (14, 12), (14, 14), (13, 13)],
        )
        self.assertEqual(
            summarize.rank(scores, baselines=summarize.BASELINES + (summarize.EXTRA,))[
                0
            ],
            (11, 12),
        )
        self.assertEqual(
            summarize.rank(scores, "E2Gen-raw", seed=34478), ((8, 8), (1, 0))
        )

    def test_protocol_settings(self):
        self.assertEqual(tuple(run_e2gen.RECIPES), summarize.DATASETS)
        self.assertEqual(run_e2gen.SEEDS, summarize.SEEDS)
        self.assertEqual(run_e2gen.WIKI, summarize.WIKI)
        for ds, r in run_e2gen.RECIPES.items():
            self.assertAlmostEqual(sum(r["split"]), 1)
            self.assertEqual(len(r["coeff"]), 4)
            self.assertEqual(len(r["models"]), 2 if ds == "Cora" else 1)


if __name__ == "__main__":
    unittest.main()
