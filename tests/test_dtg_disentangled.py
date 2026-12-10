import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader

from KnowledgeTracing.Constant import Constants as C
from KnowledgeTracing.DirectedGCN.layers import HighPassGraphConvolution
from KnowledgeTracing.DirectedGCN.load_data import get_disentangled_adj
from KnowledgeTracing.data.personal import PersonalDataset, collate_personal
from KnowledgeTracing.evaluation import eval as kt_eval, pipeline, run
from KnowledgeTracing.model.Model import DKT


class DisentangledDTGTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_run_collapsed_cross_question_separation_and_invariants(self):
        # q=3 -> 6 interaction nodes: pos=(0,1,2) for q=1,2,3; neg=(3,4,5) for q=1,2,3.
        # Sequence: (q1,0), (q1,0), (q1,1), (q2,0), (q2,1), (q1,1)
        # Collapsed runs (first attempt of each run):
        #   run 0: (q1,0) -> node 3
        #   run 1: (q2,0) -> node 4   [edge 3 -> 4: cross-q homophilic! Completion bias (q1,1)->(q2,0) avoided!]
        #   run 2: (q1,1) -> node 0   [edge 4 -> 0: cross-q heterophilic! Spaced revisit to q1 preserved!]
        # q3 (nodes 2 and 5) is completely isolated.
        path = self.root / 'train.csv'
        path.write_text(
            '6\n1,1,1,2,2,1\n1,1,1,1,1,1\n0,0,1,0,1,1\n',
            encoding='utf-8',
        )
        with patch.object(C, 'NUM_OF_QUESTIONS', 3):
            adjs, stats = get_disentangled_adj(str(path), return_stats=True)

        self.assertEqual(stats['raw_transitions'], 5)
        self.assertEqual(stats['stripped_same_q'], 3)
        self.assertEqual(stats['homo_edges'], 1)
        self.assertEqual(stats['het_edges'], 1)

        homo_out = adjs['homo_out'].to_dense().numpy()
        homo_in = adjs['homo_in'].to_dense().numpy()
        het_out = adjs['het_out'].to_dense().numpy()
        het_in = adjs['het_in'].to_dense().numpy()

        # Homophilic edge: 3 -> 4 (plus unit diagonal self-loop, row-normalized).
        expected_homo_out = np.eye(6, dtype=np.float32)
        expected_homo_out[3, 3] = 0.5
        expected_homo_out[3, 4] = 0.5
        np.testing.assert_allclose(homo_out, expected_homo_out)

        expected_homo_in = np.eye(6, dtype=np.float32)
        expected_homo_in[4, 4] = 0.5
        expected_homo_in[4, 3] = 0.5
        np.testing.assert_allclose(homo_in, expected_homo_in)

        # Heterophilic edge: 4 -> 0 (NO self-loop, strictly bipartite, zero rows for isolated nodes).
        expected_het_out = np.zeros((6, 6), dtype=np.float32)
        expected_het_out[4, 0] = 1.0
        np.testing.assert_allclose(het_out, expected_het_out)

        expected_het_in = np.zeros((6, 6), dtype=np.float32)
        expected_het_in[0, 4] = 1.0
        np.testing.assert_allclose(het_in, expected_het_in)

        # Structural invariants: zero same-question off-diagonal in homo; zero same-question or same-polarity in het.
        q = 3
        for mat in (homo_out, homo_in):
            np.testing.assert_allclose(mat.sum(axis=1), np.ones(2 * q))
            for i in range(2 * q):
                for j in range(2 * q):
                    if i != j and mat[i, j] != 0:
                        self.assertNotEqual(i % q, j % q)
                        self.assertEqual(i < q, j < q)
        for mat in (het_out, het_in):
            for i in range(2 * q):
                for j in range(2 * q):
                    if mat[i, j] != 0:
                        self.assertNotEqual(i % q, j % q)
                        self.assertNotEqual(i < q, j < q)

    def test_highpass_layer_formula_isolated_nodes_and_empty_het_graph(self):
        # Verify exact normalized high-pass formula ((I - gamma * P) X W) / (1 + gamma) + b.
        torch.manual_seed(0)
        layer = HighPassGraphConvolution(4, 3, bias=True, init_gamma=0.5)
        x = torch.randn(6, 4)
        p_dense = torch.zeros(6, 6)
        p_dense[0, 4] = 1.0
        p_dense[4, 1] = 0.5
        p_dense[4, 2] = 0.5
        p_sparse = p_dense.to_sparse().coalesce()

        out = layer(x, p_sparse)
        support = x @ layer.weight
        gamma = torch.sigmoid(layer.raw_gamma)
        expected = (support - gamma * (p_dense @ support)) / (1.0 + gamma) + layer.bias
        torch.testing.assert_close(out, expected)
        self.assertTrue(torch.isfinite(out).all())

        # Gradients must flow into weight, bias, and raw_gamma.
        out.pow(2).sum().backward()
        self.assertTrue(torch.isfinite(layer.weight.grad).all())
        self.assertTrue(torch.isfinite(layer.bias.grad).all())
        self.assertTrue(torch.isfinite(layer.raw_gamma.grad).all())
        self.assertGreater(layer.raw_gamma.grad.abs().item(), 0.0)

        # Edge case: all-correct training data -> 0 heterophilic edges (empty sparse tensor).
        path = self.root / 'all_correct.csv'
        path.write_text('4\n1,2,1,2\n1,1,1,1\n1,1,1,1\n', encoding='utf-8')
        with patch.multiple(C, NUM_OF_QUESTIONS=3, EMB=8):
            adjs, stats = get_disentangled_adj(str(path), return_stats=True)
            self.assertEqual(stats['het_edges'], 0)
            self.assertEqual(adjs['het_out']._nnz(), 0)
            g = torch.eye(6).to_sparse()
            model = DKT(4, 1, g, None, None, warmup_steps=1,
                        dtg_mode='disentangled', dtg_adjs=adjs)
            ds = PersonalDataset(path, max_step=3, num_questions=3, personal=False, warmup_steps=1)
            batch = collate_personal([ds[0], ds[1]])
            heads = model(batch)
            for h in heads:
                self.assertTrue(torch.isfinite(h).all())
            loss_fn = kt_eval.lossFunc(4, 3, torch.device('cpu'))
            loss, loss_kd, _, _ = loss_fn(*heads, batch)
            (loss + loss_kd).backward()
            for name, param in model.named_parameters():
                if param.grad is not None:
                    self.assertTrue(torch.isfinite(param.grad).all(), f'Non-finite grad in {name}')

    def test_forward_backward_with_warmup_and_parameter_budget(self):
        path = self.root / 'train.csv'
        path.write_text(
            '7\n1,1,1,2,2,3,1\n1,1,1,1,1,2,1\n0,0,1,0,1,0,1\n'
            '5\n2,3,3,1,2\n1,2,2,1,1\n1,0,1,0,0\n',
            encoding='utf-8',
        )
        h_path = self.root / 'H.csv'
        h_path.write_text('1,0\n1,0\n0,1\n', encoding='utf-8')

        with patch.multiple(C, TRAIN_PATH=str(path), H_PATH=str(h_path),
                            VALID_PATH=str(self.root / 'missing-valid.csv'),
                            TEST_PATH=str(self.root / 'missing-test.csv'),
                            FULL_TRAIN_PATH=str(self.root / 'missing-full.csv'),
                            NUM_OF_QUESTIONS=3, NUM_OF_CONCEPTS=2, EMB=8, HIDDEN=6,
                            MAX_STEP=4, WARMUP_STEPS=2, TRANSITION='static', CAHG='original',
                            HISTORY_MODE='none', DTG_MODE='original'):
            m_orig = pipeline.build_model(torch.device('cpu'))
            with patch.object(C, 'DTG_MODE', 'disentangled'):
                m_dis = pipeline.build_model(torch.device('cpu'))

            # Parameter budget: disentangled DTG must not bloat model capacity vs original.
            orig_params = sum(p.numel() for p in m_orig.parameters())
            dis_params = sum(p.numel() for p in m_dis.parameters())
            self.assertLessEqual(dis_params, orig_params)

            ds = PersonalDataset(path, max_step=4, num_questions=3, personal=False, warmup_steps=2)
            loader = DataLoader(ds, batch_size=2, collate_fn=collate_personal)
            batch = next(iter(loader))
            loss_fn = kt_eval.lossFunc(6, 4, torch.device('cpu'))
            heads = m_dis(batch)
            self.assertEqual(heads[0].shape, (2, 4, 3))
            loss, loss_kd, probs, labels = loss_fn(*heads, batch)
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(torch.isfinite(probs).all())
            (loss + loss_kd).backward()
            for branch in (m_dis.net_homo_out, m_dis.net_homo_in, m_dis.net_het_out, m_dis.net_het_in):
                self.assertTrue(torch.isfinite(branch.gc1.weight.grad).all())
                self.assertTrue(torch.isfinite(branch.gc2.weight.grad).all())
            self.assertTrue(torch.isfinite(m_dis.net_het_out.gc1.raw_gamma.grad).all())

    def test_checkpoint_guards_and_cli_routing(self):
        path = self.root / 'train.csv'
        path.write_text('5\n1,1,2,3,1\n1,1,1,2,1\n0,1,0,1,0\n', encoding='utf-8')
        h_path = self.root / 'H.csv'
        h_path.write_text('1,0\n1,0\n0,1\n', encoding='utf-8')

        with patch.multiple(C, TRAIN_PATH=str(path), H_PATH=str(h_path),
                            VALID_PATH=str(self.root / 'missing-valid.csv'),
                            TEST_PATH=str(self.root / 'missing-test.csv'),
                            FULL_TRAIN_PATH=str(self.root / 'missing-full.csv'),
                            NUM_OF_QUESTIONS=3, NUM_OF_CONCEPTS=2, EMB=4, HIDDEN=3,
                            WARMUP_STEPS=0, TRANSITION='static', CAHG='original',
                            HISTORY_MODE='none', DTG_MODE='original'):
            m_orig = pipeline.build_model(torch.device('cpu'))
            self.assertNotIn('dtg_mode', m_orig.graph_config)
            with patch.object(C, 'DTG_MODE', 'disentangled'):
                m_dis = pipeline.build_model(torch.device('cpu'))
            self.assertEqual(m_dis.graph_config['dtg_mode'], 'disentangled')
            self.assertEqual(m_dis.graph_config['dtg_builder'], 'run_first_cross_q_v1')

            ckpt_path = self.root / 'ckpt.pt'
            for src, dst in ((m_orig, m_dis), (m_dis, m_orig)):
                torch.save({'model': src.state_dict(), 'graph_config': src.graph_config,
                            'epoch': 4}, ckpt_path)
                self.assertEqual(pipeline.load_checkpoint(str(ckpt_path), src)[1], 4)
                with self.assertRaises(ValueError):
                    pipeline.load_checkpoint(str(ckpt_path), dst)

            # Legacy checkpoint (without graph_config) rejected by disentangled model.
            torch.save({'model': m_orig.state_dict(), 'epoch': 2}, ckpt_path)
            self.assertEqual(pipeline.load_checkpoint(str(ckpt_path), m_orig)[1], 2)
            with self.assertRaisesRegex(ValueError, 'original DTG'):
                pipeline.load_checkpoint(str(ckpt_path), m_dis)

        # CLI routing & invalid combination check.
        split_meta = {'train': {'blocks': 1}, 'valid': {'blocks': 1}}
        with patch.dict(vars(C)), patch.object(C, 'ROOT_DIR', self.root), \
                patch.object(run.split_mod, 'split_blocks', return_value=split_meta):
            run.main(['--stage', 'split', '--dtg-mode', 'disentangled', '--warmup-steps', '25'])
            self.assertEqual(C.DTG_MODE, 'disentangled')
            expected_rel = Path('assist2017') / 'static_dtg_disentangled_warmup25' / 'seed216'
            self.assertEqual(Path(C.OUT_DIR), self.root / 'outputs' / expected_rel)
            self.assertEqual(Path(C.CKPT_DIR),
                             self.root / 'KnowledgeTracing' / 'model' / 'checkpoints' / expected_rel)

        with self.assertRaises(SystemExit):
            run.parse_args(['--transition', 'personal', '--dtg-mode', 'disentangled'])


if __name__ == '__main__':
    unittest.main()
