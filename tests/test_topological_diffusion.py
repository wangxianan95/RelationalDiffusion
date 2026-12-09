"""Run with: python -m unittest discover -s tests -v"""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from relational_diffusion.data import (GraphSampler, SubgraphDataset, build_dataset,
                                        negative_pairs, topology)
from relational_diffusion.model import ModelConfig, RelationalDiffusion
from relational_diffusion.train import link_mrr, main, molecular_metric


def config(**kwargs):
    defaults = dict(input_dim=8, node_dim=4, edge_dim=8, heads=2, layers=1,
                    feedforward=16, dropout=0., diffusion_steps=8, rw_steps=3, max_edges=64)
    defaults.update(kwargs)
    return ModelConfig(**defaults)


def raw_graph(size=8, label=0, assays=1):
    src = torch.arange(size)
    edges = torch.stack((torch.cat((src, src)), torch.cat(((src+1) % size, (src-1) % size))))
    return {"x": torch.randn(size, 8), "edge_index": edges, "y": torch.full((assays,), float(label))}


def sample_graph():
    raw = raw_graph()
    return GraphSampler(raw["x"], raw["edge_index"], rw_steps=3, max_edges=64).sample([0])


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_end_to_end_tokenizer_gradients_and_optimizer_updates(self):
        torch.manual_seed(3)
        model = RelationalDiffusion(config())
        before = {k: v.detach().clone() for k, v in model.tokenizer.named_parameters()}
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        loss = model.pretrain_loss([sample_graph(), sample_graph()])
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        parameters = dict(model.tokenizer.named_parameters())
        for name in ["input_projection.weight", "gat.0.lin_src.weight", "gat.1.lin_src.weight",
                     "edge_projection.weight", "rw_projection.weight"]:
            self.assertIsNotNone(parameters[name].grad, name)
            self.assertGreater(float(parameters[name].grad.abs().sum()), 0, name)
        optimizer.step()
        for name in ["input_projection.weight", "edge_projection.weight", "rw_projection.weight"]:
            self.assertFalse(torch.equal(before[name], parameters[name]), name)

    def test_edge_order_equivariance_and_graph_prediction_invariance(self):
        model = RelationalDiffusion(config(), num_classes=2, task="graph").eval()
        graph = sample_graph()
        order = torch.randperm(graph["edge_index"].shape[1])
        permuted = dict(graph, edge_index=graph["edge_index"][:, order], structure=graph["structure"][order])
        with torch.no_grad():
            expected = model.tokenizer(graph)
            actual = model.tokenizer(permuted)
            torch.testing.assert_close(actual, expected[order], atol=1e-6, rtol=1e-5)
            noise = torch.randn(1, 1, 8)
            torch.testing.assert_close(model.predict([graph], result_noise=noise),
                                       model.predict([permuted], result_noise=noise), atol=1e-6, rtol=1e-5)

    def test_node_relabeling_preserves_tokens(self):
        model = RelationalDiffusion(config()).eval()
        graph = sample_graph()
        perm = torch.randperm(len(graph["x"]))
        inverse = torch.argsort(perm)
        changed = dict(graph, x=graph["x"][perm], rwpe=graph["rwpe"][perm],
                       edge_index=inverse[graph["edge_index"]])
        with torch.no_grad():
            torch.testing.assert_close(model.tokenizer(graph), model.tokenizer(changed), atol=1e-6, rtol=1e-5)

    def test_missing_assays_do_not_create_label_targets(self):
        model = RelationalDiffusion(config(), num_classes=2, task="graph", num_assays=3)
        loss = model.task_loss([sample_graph()], torch.tensor([[1., float("nan"), 0.]]))
        loss.backward()
        self.assertEqual(float(model.prompts.grad[1].abs().sum()), 0.)
        self.assertEqual(float(model.results.grad[1].abs().sum()), 0.)
        self.assertGreater(float(model.prompts.grad[0].abs().sum()), 0.)

    def test_exact_diffusion_endpoint_and_padding_loss(self):
        model = RelationalDiffusion(config())
        clean = torch.randn(2, 3, 8)
        restored, _ = model.corrupt(clean, torch.zeros(2, dtype=torch.long))
        torch.testing.assert_close(restored, clean)
        self.assertLess(float(model.alpha_bar[-1]), 1e-3)
        valid = torch.tensor([[1, 0, 0], [1, 1, 0]], dtype=torch.bool)
        output = clean.clone()
        output[~valid] += 100
        self.assertEqual(float(model.reconstruction_loss(output, clean, valid)), 0.)

    def test_isolated_query_has_finite_completion(self):
        graph = GraphSampler(torch.randn(1, 8), torch.empty(2, 0, dtype=torch.long), rw_steps=3).sample([0])
        model = RelationalDiffusion(config(), num_classes=2)
        self.assertTrue(torch.isfinite(model.task_loss([graph], torch.tensor([1.]))))
        self.assertTrue(torch.isfinite(model.eval().predict([graph])).all())


class DataTests(unittest.TestCase):
    def test_rwpe_matches_known_cycle(self):
        edges = torch.tensor([[0, 1], [1, 0]])
        structure, rwpe = topology(edges, 2, 3)
        torch.testing.assert_close(rwpe, torch.tensor([[0., 1., 0.], [0., 1., 0.]]))
        self.assertEqual(tuple(structure.shape), (2, 4))

    def test_query_removed_before_neighborhood_and_topology(self):
        edges = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
        sample = GraphSampler(torch.randn(3, 8), edges, rw_steps=3).sample([0, 1], query=(0, 1))
        global_edges = sample["node_ids"][sample["edge_index"]].t().tolist()
        self.assertNotIn([0, 1], global_edges)
        self.assertNotIn([1, 0], global_edges)
        _, expected = topology(sample["edge_index"], len(sample["x"]), 3)
        torch.testing.assert_close(expected, sample["rwpe"])

    def test_edge_budget_uses_sampling_instead_of_sorted_prefix(self):
        edges = torch.stack((torch.zeros(30, dtype=torch.long), torch.arange(1, 31)))
        graph = GraphSampler(torch.randn(31, 8), edges, seed=19, max_edges=4, rw_steps=3).sample([0])
        destinations = graph["node_ids"][graph["edge_index"][1]].tolist()
        self.assertEqual(len(destinations), 4)
        self.assertNotEqual(sorted(destinations), [1, 2, 3, 4])

    def test_51_candidate_link_protocol_and_no_heldout_message_edges(self):
        x = torch.randn(32, 8)
        edges = torch.stack((torch.arange(32), (torch.arange(32)+1) % 32))
        with tempfile.TemporaryDirectory() as root:
            manifest = build_dataset({"graphs": [{"x": x, "edge_index": edges}], "name": "wn18rr"},
                root, "link", rw_steps=3, negative_count=50)
            positives = torch.unique(edges, dim=1).t().tolist()
            heldout_pairs = set()
            for partition in ("val", "test"):
                groups = {}
                for graph in SubgraphDataset(root, partition):
                    groups.setdefault(graph["group"], []).append(graph)
                for group in groups.values():
                    self.assertEqual(len(group), 51)
                    self.assertEqual(sum(int(g["y"]) for g in group), 1)
                    positive = next(g for g in group if int(g["y"]) == 1)
                    roots = positive["node_ids"][positive["roots"]].tolist()
                    heldout_pairs.add(tuple(roots))
            for partition in ("train", "val", "test", "pretrain"):
                for graph in SubgraphDataset(root, partition):
                    pairs = set(map(tuple, graph["node_ids"][graph["edge_index"]].t().tolist()))
                    self.assertFalse(pairs & heldout_pairs)
                    self.assertFalse(pairs & {(v, u) for u, v in heldout_pairs})
                    query = tuple(graph["node_ids"][graph["roots"]].tolist())
                    self.assertNotIn(query, pairs)
                    self.assertNotIn(query[::-1], pairs)
                    if int(graph["y"]) == 0:
                        self.assertNotIn(list(query), positives)

    def test_grouped_mrr_counts_edge_candidates(self):
        rows = [(9, 0, 0.5, 1)] + [(9, i, 0.1 if i > 2 else 0.8, 0) for i in range(1, 51)]
        self.assertAlmostEqual(link_mrr(rows), 1 / 3)
        with self.assertRaises(ValueError):
            link_mrr(rows[:-1])

    def test_molecular_metrics_ignore_missing_and_use_scores(self):
        y = [[0., float("nan")], [1., 1.], [0., 0.]]
        score = [[.1, .9], [.9, .8], [.2, .2]]
        self.assertAlmostEqual(molecular_metric(y, score, "roc_auc"), 1.)
        self.assertAlmostEqual(molecular_metric(y, score, "ap"), 1.)


class TrainingTests(unittest.TestCase):
    def test_end_to_end_train_checkpoint_transfer_and_all_task_entries(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            node = raw_graph(16)
            node["y"] = torch.arange(16) % 2
            build_dataset({"graphs": [node], "name": "cora"}, root/"node", "node", rw_steps=3, max_edges=64)
            link = {"x": torch.randn(16, 8), "edge_index": torch.stack((torch.arange(16), (torch.arange(16)+1)%16))}
            build_dataset({"graphs": [link]}, root/"link", "link", negative_count=2, rw_steps=3, max_edges=64)
            for name, assays in [("molhiv", 1), ("molpcba", 128)]:
                graphs = [raw_graph(6, i % 2, assays) for i in range(30)]
                if assays > 1:
                    for graph in graphs:
                        graph["y"][3] = float("nan")
                build_dataset({"graphs": graphs, "name": name}, root/name, "graph", rw_steps=3, max_edges=64)
            options = ["--device", "cpu", "--epochs", "1", "--batch-size", "4", "--node-dim", "4",
                       "--edge-dim", "8", "--heads", "2", "--layers", "1", "--feedforward", "16",
                       "--diffusion-steps", "8", "--dropout", "0"]
            main(["pretrain", "--sources", str(root/"node"), "--output", str(root/"pretrain"), *options])
            self.assertTrue((root/"pretrain/best.pt").exists())
            for name in ("node", "link", "molhiv", "molpcba"):
                main(["finetune", "--data", str(root/name), "--pretrained", str(root/"pretrain/best.pt"),
                      "--output", str(root/(name+"_run")), *options])
                result = json.loads((root/(name+"_run")/"metrics.json").read_text())
                self.assertTrue(np.isfinite(result["test"]))
                self.assertTrue(0 <= result["test"] <= 1)
            main(["finetune", "--data", str(root/"node"), "--output", str(root/"seeds"), "--seeds", "1", "2", *options])
            summary = json.loads((root/"seeds/summary.json").read_text())
            self.assertEqual(len(summary["runs"]), 2)


if __name__ == "__main__":
    unittest.main()
