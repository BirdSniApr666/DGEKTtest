import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp
import torch
from torch.utils.data import DataLoader

from KnowledgeTracing.Constant import Constants as C
from KnowledgeTracing.data.personal import PersonalDataset, collate_personal
from KnowledgeTracing.evaluation import eval as kt_eval, pipeline, run
from KnowledgeTracing.hgnn_models.difficulty import (
    _first_attempt_question_difficulty,
    _optimal_1d_k_cutoffs,
    build_first_diff_concat_incidence,
)
from KnowledgeTracing.hgnn_models.hypergraph_utils import generate_factorized_G_from_H


class FirstDiffConcatCAHGTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_first_attempt_difficulty_ignores_retries_and_uses_unseen_prior(self):
        # Student 0 fails q=1 six times then passes q=1, and passes q=2 on first try.
        # Student 1 passes q=1 on first try, fails q=2 three times.
        # q=3 is unseen.
        # First-attempt counts:
        #   q=1: 2 attempts (s0:0, s1:1) -> 1 error
        #   q=2: 2 attempts (s0:1, s1:0) -> 1 error
        #   q=3: 0 attempts
        # Total first attempts = 4, total first errors = 2 -> global_err = 0.5.
        # Notice all-attempt error rate would heavily skew q=1 (6/8=0.75) and q=2 (3/4=0.75)!
        path = self.root / 'train.csv'
        path.write_text(
            '8\n1,1,1,1,1,1,1,2\n1,1,1,1,1,1,1,1\n0,0,0,0,0,0,1,1\n'
            '4\n1,2,2,2\n1,1,1,1\n1,0,0,0\n',
            encoding='utf-8',
        )
        diff, global_err = _first_attempt_question_difficulty(str(path), num_questions=3, smoothing=20)
        self.assertAlmostEqual(global_err, 0.5)
        np.testing.assert_allclose(diff, [0.5, 0.5, 0.5])

        # Verify distinct first-attempt outcomes produce exact Empirical-Bayes scores.
        path2 = self.root / 'train2.csv'
        # Student 0: q1=1 (repeated 5x as 0 later!), q2=0 (repeated 5x as 1 later!)
        path2.write_text(
            '12\n1,1,1,1,1,1,2,2,2,2,2,2\n1,1,1,1,1,1,1,1,1,1,1,1\n1,0,0,0,0,0,0,1,1,1,1,1\n',
            encoding='utf-8',
        )
        diff2, g2 = _first_attempt_question_difficulty(str(path2), num_questions=3, smoothing=2)
        self.assertAlmostEqual(g2, 0.5)
        # q1: (0 + 2*0.5)/(1 + 2) = 1/3; q2: (1 + 2*0.5)/(1 + 2) = 2/3; q3: prior 0.5
        np.testing.assert_allclose(diff2, [1 / 3, 2 / 3, 0.5])

    def test_optimal_1d_k_means_dp_and_multiview_concat_without_duplicates(self):
        # Clear 3 clusters: [0.05, 0.10], [0.50, 0.52], [0.90, 0.95]
        scores = np.array([0.05, 0.10, 0.50, 0.52, 0.90, 0.95])
        cutoffs = _optimal_1d_k_cutoffs(scores, max_clusters=3)
        np.testing.assert_allclose(cutoffs, [0.50, 0.90])

        # Equal scores never split; tied optimal cuts deterministically pick lowest cut.
        self.assertEqual(_optimal_1d_k_cutoffs(np.array([0.4, 0.4, 0.4]), max_clusters=3).size, 0)
        np.testing.assert_allclose(_optimal_1d_k_cutoffs(np.array([0.25, 0.50, 0.75]), max_clusters=2), [0.50])

        # Multi-view concat [H_KC, H_diff]:
        # Concept 0 has 4 questions with 3 distinct difficulties -> splits into 3 diff edges.
        # Concept 1 has 1 question -> unsplit, NOT duplicated in H_diff!
        path = self.root / 'train.csv'
        # 4 synthetic students to give q1..q4 distinct first-attempt error rates: 0/4, 2/4, 2/4, 4/4
        rows = [
            '4\n1,2,3,4\n1,1,1,1\n1,1,1,0\n',
            '4\n1,2,3,4\n1,1,1,1\n1,1,1,0\n',
            '4\n1,2,3,4\n1,1,1,1\n1,0,0,0\n',
            '4\n1,2,3,4\n1,1,1,1\n1,0,0,0\n',
        ]
        path.write_text(''.join(rows), encoding='utf-8')
        raw_h = np.array([
            [1, 1],  # q1: easy (0/4 err), in c0 and c1
            [1, 0],  # q2: mid (2/4 err)
            [1, 0],  # q3: mid (2/4 err) -> identical score to q2, must stay in same cluster!
            [1, 0],  # q4: hard (4/4 err)
        ], dtype=np.float32)

        result, stats = build_first_diff_concat_incidence(
            raw_h, num_questions=4, num_concepts=2, train_path=str(path), clusters=3, smoothing=2
        )
        # Signed macro edges = 4 (2 pos + 2 neg); concept 0 splits into 3 on pos & 3 on neg -> 6 diff edges.
        # Concept 1 has 1 question -> 0 diff edges appended. Total = 4 + 6 = 10 hyperedges.
        self.assertEqual(stats['macro_edges'], 4)
        self.assertEqual(stats['diff_edges'], 6)
        self.assertEqual(stats['num_hyperedges'], 10)
        self.assertEqual(stats['split_concepts'], 1)
        self.assertEqual(stats['single_concepts'], 1)
        dense = result.toarray()
        # First 4 columns exactly match original signed H_KC.
        expected_macro = sp.block_diag((raw_h, raw_h)).toarray()
        np.testing.assert_array_equal(dense[:, :4], expected_macro)
        # Positive block diff columns (cols 4, 5, 6): easy={q1}, mid={q2, q3}, hard={q4}.
        expected_pos_diff = np.array([
            [1, 0, 0],
            [0, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
        ], dtype=np.float32)
        np.testing.assert_array_equal(dense[:4, 4:7], expected_pos_diff)
        np.testing.assert_array_equal(dense[4:, 7:10], expected_pos_diff)

    def test_learnable_hypergraph_exact_formula_and_isolated_node_gradients(self):
        # Include: weighted entries, an isolated node (row 3 = all 0), and an empty edge (col 2 = all 0).
        h_np = np.array([
            [1.0, 2.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.5, 0.0],
            [0.0, 0.0, 0.0],
        ], dtype=np.float32)
        x = torch.randn(4, 5)

        g_fixed = generate_factorized_G_from_H(h_np, learnable_weights=False)
        g_learn = generate_factorized_G_from_H(h_np, learnable_weights=True)
        # At initialization, w_e == 1.0 so g_learn matches g_fixed exactly!
        torch.testing.assert_close(g_learn.edge_weights, torch.ones(3))
        torch.testing.assert_close(g_learn.matmul(x), g_fixed.matmul(x), rtol=1e-5, atol=1e-6)

        # Perturb raw_edge_weight to non-uniform positive values and compare with dense HGNN Eq. (10).
        with torch.no_grad():
            g_learn.raw_edge_weight.copy_(torch.tensor([-0.8, 1.4, 0.2]))
        out = g_learn.matmul(x)
        w = g_learn.edge_weights.detach()
        h_t = torch.from_numpy(h_np)
        dv = h_t @ w
        de = h_t.sum(dim=0)
        inv_sqrt_dv = torch.where(dv > 0, dv.clamp_min(1e-12).rsqrt(), torch.zeros_like(dv))
        inv_de = torch.where(de > 0, de.clamp_min(1e-12).reciprocal(), torch.zeros_like(de))
        g_dense = (inv_sqrt_dv[:, None] * h_t) @ torch.diag(w * inv_de) @ (h_t.T * inv_sqrt_dv[None, :])
        torch.testing.assert_close(out, g_dense @ x, rtol=1e-5, atol=1e-6)
        self.assertTrue(torch.isfinite(out).all())
        torch.testing.assert_close(out[3], torch.zeros(5))

        # Backward pass must yield strictly finite, non-zero gradients on active edges and zero on empty edge.
        out.pow(2).sum().backward()
        grad = g_learn.raw_edge_weight.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad[:2].abs().sum().item(), 0.0)
        self.assertEqual(grad[2].item(), 0.0)

    def test_pipeline_build_backward_checkpoint_guards_and_cli_routing(self):
        path = self.root / 'train.csv'
        path.write_text(
            '6\n1,1,2,3,4,1\n1,1,1,1,1,1\n0,1,1,0,1,0\n'
            '4\n1,2,3,4\n1,1,1,1\n0,1,0,1\n',
            encoding='utf-8',
        )
        h_path = self.root / 'H.csv'
        np.savetxt(h_path, [[1], [1], [1], [1]], fmt='%d', delimiter=',')

        with patch.multiple(C, TRAIN_PATH=str(path), H_PATH=str(h_path),
                            VALID_PATH=str(self.root / 'missing-valid.csv'),
                            TEST_PATH=str(self.root / 'missing-test.csv'),
                            FULL_TRAIN_PATH=str(self.root / 'missing-full.csv'),
                            NUM_OF_QUESTIONS=4, NUM_OF_CONCEPTS=1, EMB=4, HIDDEN=3,
                            MAX_STEP=4, WARMUP_STEPS=2, TRANSITION='static',
                            CAHG='original', CAHG_CLUSTERS=3, DTG_MODE='original',
                            HISTORY_MODE='none'):
            m_orig = pipeline.build_model(torch.device('cpu'))
            self.assertNotIn('cahg', m_orig.graph_config)
            with patch.object(C, 'CAHG', 'first_diff_concat'):
                m_s2 = pipeline.build_model(torch.device('cpu'))

            self.assertEqual(m_s2.graph_config['cahg'], 'first_diff_concat')
            self.assertEqual(m_s2.graph_config['cahg_clusters'], 3)
            self.assertTrue(m_s2.graph_config['cahg_learnable_weights'])
            self.assertIn('G.raw_edge_weight', m_s2.state_dict())

            # Forward + backward with warmup=2 verifies gradient flow into G.raw_edge_weight.
            ds = PersonalDataset(path, max_step=4, num_questions=4, personal=False, warmup_steps=2)
            batch = next(iter(DataLoader(ds, batch_size=2, collate_fn=collate_personal)))
            loss_fn = kt_eval.lossFunc(3, 4, torch.device('cpu'))
            loss, loss_kd, probs, _ = loss_fn(*m_s2(batch), batch)
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(torch.isfinite(probs).all())
            (loss + loss_kd).backward()
            self.assertIsNotNone(m_s2.G.raw_edge_weight.grad)
            self.assertTrue(torch.isfinite(m_s2.G.raw_edge_weight.grad).all())

            # Checkpoint guards.
            ckpt_path = self.root / 's2.pt'
            for src, dst in ((m_orig, m_s2), (m_s2, m_orig)):
                torch.save({'model': src.state_dict(), 'graph_config': src.graph_config,
                            'epoch': 5}, ckpt_path)
                self.assertEqual(pipeline.load_checkpoint(str(ckpt_path), src)[1], 5)
                with self.assertRaises(ValueError):
                    pipeline.load_checkpoint(str(ckpt_path), dst)
            torch.save({'model': m_orig.state_dict(), 'epoch': 2}, ckpt_path)
            with patch.multiple(C, WARMUP_STEPS=0, CAHG='first_diff_concat'):
                m_s2_nowarm = pipeline.build_model(torch.device('cpu'))
            with self.assertRaisesRegex(ValueError, 'original CAHG'):
                pipeline.load_checkpoint(str(ckpt_path), m_s2_nowarm)

        # CLI routing & validation.
        split_meta = {'train': {'blocks': 1}, 'valid': {'blocks': 1}}
        with patch.dict(vars(C)), patch.object(C, 'ROOT_DIR', self.root), \
                patch.object(run.split_mod, 'split_blocks', return_value=split_meta):
            run.main(['--stage', 'split', '--cahg', 'first_diff_concat',
                      '--cahg-clusters', '3', '--warmup-steps', '25'])
            self.assertEqual(C.CAHG, 'first_diff_concat')
            self.assertEqual(C.CAHG_CLUSTERS, 3)
            expected_rel = Path('assist2017') / 'static_cahg_first_diff_concat_k3_m20_warmup25' / 'seed216'
            self.assertEqual(Path(C.OUT_DIR), self.root / 'outputs' / expected_rel)
            self.assertEqual(Path(C.CKPT_DIR),
                             self.root / 'KnowledgeTracing' / 'model' / 'checkpoints' / expected_rel)

        with self.assertRaises(SystemExit):
            run.parse_args(['--cahg', 'original', '--cahg-clusters', '3'])


if __name__ == '__main__':
    unittest.main()
