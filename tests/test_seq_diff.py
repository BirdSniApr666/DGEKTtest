import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader

from KnowledgeTracing.Constant import Constants as C
from KnowledgeTracing.data.personal import PersonalDataset, collate_personal
from KnowledgeTracing.evaluation import eval as kt_eval, pipeline, run
from KnowledgeTracing.model.Model import DKT, SeqDiffEncoder


class SeqDiffTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_seq_diff_encoder_formula_causality_padding_and_retry_separation(self):
        torch.manual_seed(7)
        enc = SeqDiffEncoder(emb_dim=8, bottleneck_dim=4)
        x = torch.randn(2, 6, 8)
        # Sample 0: valid steps 0..3, trailing pad at 4, 5.
        # Sample 1: valid at 0, interior pad at 1, valid at 2..4, pad at 5.
        # Put identical embeddings at sample 0 steps 1 and 2 to simulate (q,0) -> (q,0) retry.
        x[0, 2] = x[0, 1].clone()
        valid = torch.tensor([
            [True, True, True, True, False, False],
            [True, False, True, True, True, False],
        ]).unsqueeze(-1)
        x = x.masked_fill(~valid, 0.0)

        # 1) Zero-init identity parity.
        out_init = enc(x, valid)
        torch.testing.assert_close(out_init, x, atol=0.0, rtol=0.0)

        # 2) Perturb out_proj to non-zero weights and verify exact manual formula.
        with torch.no_grad():
            enc.out_proj.weight.normal_(mean=0.0, std=0.2)
        out = enc(x, valid)

        expected = x.clone()
        for b in range(x.size(0)):
            for t in range(x.size(1)):
                if not valid[b, t, 0]:
                    expected[b, t] = 0.0
                elif t > 0 and valid[b, t - 1, 0]:
                    diff = x[b, t] - x[b, t - 1]
                    feat = torch.cat((x[b, t], diff, diff.abs()), dim=-1)
                    gain, gate = enc.in_proj(feat).chunk(2, dim=-1)
                    delta = enc.out_proj(torch.sigmoid(gate) * torch.tanh(gain))
                    expected[b, t] = x[b, t] + delta
        torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-6)

        # Step 0 and step immediately after pad (sample 1 step 2) receive zero residual.
        torch.testing.assert_close(out[0, 0], x[0, 0], atol=0.0, rtol=0.0)
        torch.testing.assert_close(out[1, 0], x[1, 0], atol=0.0, rtol=0.0)
        torch.testing.assert_close(out[1, 2], x[1, 2], atol=0.0, rtol=0.0)
        # Padding steps stay strictly 0.0.
        torch.testing.assert_close(out[0, 4:], torch.zeros(2, 8), atol=0.0, rtol=0.0)
        torch.testing.assert_close(out[1, 1], torch.zeros(8), atol=0.0, rtol=0.0)
        torch.testing.assert_close(out[1, 5], torch.zeros(8), atol=0.0, rtol=0.0)

        # 3) Retry vs switch separation: x[0, 1] == x[0, 2], yet step 1 arrived from x[0, 0] != x[0, 1]
        # while step 2 is an identical repeat (diff == 0) -> representations must differ!
        self.assertFalse(torch.allclose(out[0, 1], out[0, 2]))

        # 4) Strict causality: perturbing any step >= cut leaves steps < cut bit-for-bit identical.
        for cut in range(1, x.size(1)):
            x_pert = x.clone()
            x_pert[:, cut:, :] = torch.randn_like(x_pert[:, cut:, :]) * 5.0
            valid_pert = valid.clone()
            valid_pert[:, cut:, :] = ~valid_pert[:, cut:, :]
            x_pert = x_pert.masked_fill(~valid_pert, 0.0)
            out_pert = enc(x_pert, valid_pert)
            torch.testing.assert_close(out_pert[:, :cut, :], out[:, :cut, :], atol=0.0, rtol=0.0)

        # 5) Autograd safety at diff == 0 (identical retry) -> strictly finite gradients.
        x_grad = x.clone().detach().requires_grad_(True)
        out_grad = enc(x_grad, valid)
        out_grad.pow(2).sum().backward()
        self.assertTrue(torch.isfinite(x_grad.grad).all())
        for name, param in enc.named_parameters():
            self.assertIsNotNone(param.grad, f'Missing grad for {name}')
            self.assertTrue(torch.isfinite(param.grad).all(), f'Non-finite grad for {name}')

        # 6) Edge case: sequence length 1.
        x_one = torch.randn(2, 1, 8)
        v_one = torch.tensor([[[True]], [[False]]])
        out_one = enc(x_one.masked_fill(~v_one, 0.0), v_one)
        torch.testing.assert_close(out_one[0], x_one[0], atol=0.0, rtol=0.0)
        torch.testing.assert_close(out_one[1], torch.zeros(1, 8), atol=0.0, rtol=0.0)

    def test_model_zero_init_parity_two_step_grad_causality_and_warmup_boundary(self):
        path = self.root / 'train.csv'
        path.write_text(
            '8\n1,1,1,2,2,3,1,2\n1,1,1,1,1,2,1,1\n0,0,1,0,1,0,1,0\n'
            '6\n2,2,3,3,1,2\n1,1,2,2,1,1\n0,0,0,1,0,1\n',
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
                            DTG_MODE='original', HISTORY_MODE='none', SEQ_DIFF=False):
            pipeline.set_seed(216)
            m_base = pipeline.build_model(torch.device('cpu'))
            with patch.object(C, 'SEQ_DIFF', True):
                pipeline.set_seed(216)
                m_s3 = pipeline.build_model(torch.device('cpu'))

            ds = PersonalDataset(path, max_step=4, num_questions=3, personal=False, warmup_steps=2)
            batch = next(iter(DataLoader(ds, batch_size=len(ds), collate_fn=collate_personal)))

            # 1) Exact zero-init parity with M1_ctx under identical seed.
            with torch.no_grad():
                base_heads = m_base(batch)
                s3_heads = m_s3(batch)
            for h_base, h_s3 in zip(base_heads, s3_heads):
                torch.testing.assert_close(h_s3, h_base, atol=0.0, rtol=0.0)

            # 2) Two-step training check: step 1 activates out_proj, step 2 activates in_proj.
            loss_fn = kt_eval.lossFunc(6, 4, torch.device('cpu'))
            opt = torch.optim.Adam(m_s3.parameters(), lr=1e-2)

            opt.zero_grad()
            loss1, kd1, probs1, _ = loss_fn(*m_s3(batch), batch)
            self.assertTrue(torch.isfinite(loss1))
            self.assertTrue(torch.isfinite(probs1).all())
            (loss1 + kd1).backward()
            for enc in (m_s3.seq_diff_h, m_s3.seq_diff_d):
                self.assertTrue(torch.isfinite(enc.out_proj.weight.grad).all())
                self.assertGreater(enc.out_proj.weight.grad.abs().sum().item(), 0.0)
            opt.step()

            opt.zero_grad()
            loss2, kd2, _, _ = loss_fn(*m_s3(batch), batch)
            (loss2 + kd2).backward()
            for enc in (m_s3.seq_diff_h, m_s3.seq_diff_d):
                self.assertTrue(torch.isfinite(enc.in_proj.weight.grad).all())
                self.assertTrue(torch.isfinite(enc.in_proj.bias.grad).all())
                self.assertGreater(enc.in_proj.weight.grad.abs().sum().item(), 0.0)
                self.assertGreater(enc.in_proj.bias.grad.abs().sum().item(), 0.0)
            opt.step()

            # 3) End-to-end causality after non-zero weights are learned.
            m_s3.eval()
            # Pick a chunk that has warmup_len == 2 (second chunk of student 0: nodes[0..5]).
            warm_idx = int((batch['warmup_len'] == 2).nonzero(as_tuple=True)[0][0].item())
            single = {k: v[warm_idx:warm_idx + 1].clone() for k, v in batch.items()}
            with torch.no_grad():
                ref_heads = m_s3(single)
            # Perturb target step index 2 (full sequence pos = warmup_len + 2 = 4) and after.
            pert = {k: v.clone() for k, v in single.items()}
            pert['nodes'][0, 4:] = (pert['nodes'][0, 4:] + 1) % (2 * C.NUM_OF_QUESTIONS)
            with torch.no_grad():
                pert_heads = m_s3(pert)
            for h_ref, h_pert in zip(ref_heads, pert_heads):
                torch.testing.assert_close(h_pert[:, :2, :], h_ref[:, :2, :], atol=1e-6, rtol=1e-6)

            # 4) Warmup boundary continuity: changing the last warmup step (pos = warmup_len - 1 = 1)
            # must alter the consecutive-step difference entering target step 0 (pos = warmup_len = 2).
            pert_warm = {k: v.clone() for k, v in single.items()}
            pert_warm['nodes'][0, 1] = (pert_warm['nodes'][0, 1] + 2) % (2 * C.NUM_OF_QUESTIONS)
            with torch.no_grad():
                warm_heads = m_s3(pert_warm)
            self.assertFalse(torch.allclose(warm_heads[0][:, 0, :], ref_heads[0][:, 0, :]))

    def test_dense_onehot_path_and_s1_s2_composition(self):
        path = self.root / 'train.csv'
        path.write_text(
            '7\n1,1,1,2,2,3,1\n1,1,1,1,1,2,1\n0,0,1,0,1,0,1\n'
            '5\n2,3,3,1,2\n1,2,2,1,1\n1,0,1,0,0\n',
            encoding='utf-8',
        )
        h_path = self.root / 'H.csv'
        h_path.write_text('1,0\n1,0\n0,1\n', encoding='utf-8')

        # Dense one-hot path with trailing all-zero padding steps.
        with patch.multiple(C, NUM_OF_QUESTIONS=3, EMB=8):
            g = torch.eye(6).to_sparse()
            pipeline.set_seed(11)
            m_base = DKT(4, 1, g, g, g, warmup_steps=0, seq_diff=False)
            pipeline.set_seed(11)
            m_s3 = DKT(4, 1, g, g, g, warmup_steps=0, seq_diff=True)
            onehot = torch.zeros(2, 5, 6)
            onehot[0, 0, 3] = 1.0
            onehot[0, 1, 3] = 1.0
            onehot[0, 2, 0] = 1.0
            onehot[1, 0, 1] = 1.0
            onehot[1, 1, 4] = 1.0
            with torch.no_grad():
                for h_b, h_s in zip(m_base(onehot), m_s3(onehot)):
                    torch.testing.assert_close(h_s, h_b, atol=0.0, rtol=0.0)

        # Composition check: S3 combined with S1 (disentangled DTG) + S2 (first_diff_concat CAHG).
        with patch.multiple(C, TRAIN_PATH=str(path), H_PATH=str(h_path),
                            VALID_PATH=str(self.root / 'missing-valid.csv'),
                            TEST_PATH=str(self.root / 'missing-test.csv'),
                            FULL_TRAIN_PATH=str(self.root / 'missing-full.csv'),
                            NUM_OF_QUESTIONS=3, NUM_OF_CONCEPTS=2, EMB=8, HIDDEN=6,
                            MAX_STEP=4, WARMUP_STEPS=2, TRANSITION='static',
                            CAHG='first_diff_concat', CAHG_CLUSTERS=2,
                            DTG_MODE='disentangled', HISTORY_MODE='none', SEQ_DIFF=True):
            model = pipeline.build_model(torch.device('cpu'))
            ds = PersonalDataset(path, max_step=4, num_questions=3, personal=False, warmup_steps=2)
            batch = next(iter(DataLoader(ds, batch_size=2, collate_fn=collate_personal)))
            loss_fn = kt_eval.lossFunc(6, 4, torch.device('cpu'))
            loss, loss_kd, probs, _ = loss_fn(*model(batch), batch)
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(torch.isfinite(probs).all())
            (loss + loss_kd).backward()
            self.assertTrue(torch.isfinite(model.seq_diff_h.out_proj.weight.grad).all())
            self.assertTrue(torch.isfinite(model.seq_diff_d.out_proj.weight.grad).all())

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
                            DTG_MODE='original', HISTORY_MODE='none', SEQ_DIFF=False):
            m_orig = pipeline.build_model(torch.device('cpu'))
            self.assertNotIn('seq_diff', m_orig.graph_config)
            with patch.object(C, 'SEQ_DIFF', True):
                m_s3 = pipeline.build_model(torch.device('cpu'))
            self.assertTrue(m_s3.graph_config['seq_diff'])
            self.assertEqual(m_s3.graph_config['seq_diff_arch'], 'lpkt_gated_v1')

            ckpt_path = self.root / 's3.pt'
            for src, dst in ((m_orig, m_s3), (m_s3, m_orig)):
                torch.save({'model': src.state_dict(), 'graph_config': src.graph_config,
                            'epoch': 4}, ckpt_path)
                self.assertEqual(pipeline.load_checkpoint(str(ckpt_path), src)[1], 4)
                with self.assertRaises(ValueError):
                    pipeline.load_checkpoint(str(ckpt_path), dst)

            # Legacy checkpoint (no graph_config) rejected by seq_diff=True model.
            torch.save({'model': m_orig.state_dict(), 'epoch': 2}, ckpt_path)
            self.assertEqual(pipeline.load_checkpoint(str(ckpt_path), m_orig)[1], 2)
            with self.assertRaisesRegex(ValueError, '--seq-diff'):
                pipeline.load_checkpoint(str(ckpt_path), m_s3)

        # CLI routing check.
        split_meta = {'train': {'blocks': 1}, 'valid': {'blocks': 1}}
        with patch.dict(vars(C)), patch.object(C, 'ROOT_DIR', self.root), \
                patch.object(run.split_mod, 'split_blocks', return_value=split_meta):
            run.main(['--stage', 'split', '--seq-diff', '--warmup-steps', '25'])
            self.assertTrue(C.SEQ_DIFF)
            expected_rel = Path('assist2017') / 'static_seq_diff_warmup25' / 'seed216'
            self.assertEqual(Path(C.OUT_DIR), self.root / 'outputs' / expected_rel)
            self.assertEqual(Path(C.CKPT_DIR),
                             self.root / 'KnowledgeTracing' / 'model' / 'checkpoints' / expected_rel)

    def test_single_branch_modes_parity_isolation_guards_and_cli(self):
        path = self.root / 'train.csv'
        path.write_text(
            '8\n1,1,1,2,2,3,1,2\n1,1,1,1,1,2,1,1\n0,0,1,0,1,0,1,0\n'
            '6\n2,2,3,3,1,2\n1,1,2,2,1,1\n0,0,0,1,0,1\n',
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
                            DTG_MODE='disentangled', HISTORY_MODE='none',
                            SEQ_DIFF=False, SEQ_DIFF_BRANCH='both'):
            pipeline.set_seed(216)
            m_s1 = pipeline.build_model(torch.device('cpu'))
            with patch.multiple(C, SEQ_DIFF=True, SEQ_DIFF_BRANCH='both'):
                pipeline.set_seed(216)
                m_both = pipeline.build_model(torch.device('cpu'))
            with patch.multiple(C, SEQ_DIFF=True, SEQ_DIFF_BRANCH='cahg'):
                pipeline.set_seed(216)
                m_cahg = pipeline.build_model(torch.device('cpu'))
            with patch.multiple(C, SEQ_DIFF=True, SEQ_DIFF_BRANCH='dtg'):
                pipeline.set_seed(216)
                m_dtg = pipeline.build_model(torch.device('cpu'))

            # 1) Module presence & exact parameter counts.
            self.assertTrue(hasattr(m_cahg, 'seq_diff_h') and not hasattr(m_cahg, 'seq_diff_d'))
            self.assertTrue(hasattr(m_dtg, 'seq_diff_d') and not hasattr(m_dtg, 'seq_diff_h'))
            n_base = sum(p.numel() for p in m_s1.parameters())
            n_enc = sum(p.numel() for p in m_cahg.seq_diff_h.parameters())
            self.assertEqual(sum(p.numel() for p in m_cahg.parameters()), n_base + n_enc)
            self.assertEqual(sum(p.numel() for p in m_dtg.parameters()), n_base + n_enc)
            self.assertEqual(sum(p.numel() for p in m_both.parameters()), n_base + 2 * n_enc)

            ds = PersonalDataset(path, max_step=4, num_questions=3, personal=False, warmup_steps=2)
            batch = next(iter(DataLoader(ds, batch_size=len(ds), collate_fn=collate_personal)))

            # 2) Zero-init exact bitwise parity with S1 backbone under identical seed.
            with torch.no_grad():
                h_s1 = m_s1(batch)
                for m_var in (m_both, m_cahg, m_dtg):
                    for a, b in zip(m_var(batch), h_s1):
                        torch.testing.assert_close(a, b, atol=0.0, rtol=0.0)

            # 3) Strict branch isolation when SeqDiff weights become non-zero.
            with torch.no_grad():
                m_cahg.seq_diff_h.out_proj.weight.normal_(0.0, 0.2)
                m_dtg.seq_diff_d.out_proj.weight.normal_(0.0, 0.2)
                lc_c, lt_c, le_c = m_cahg(batch)
                lc_d, lt_d, le_d = m_dtg(batch)
            self.assertFalse(torch.allclose(lc_c, h_s1[0]))
            torch.testing.assert_close(lt_c, h_s1[1], atol=0.0, rtol=0.0)
            self.assertFalse(torch.allclose(le_c, h_s1[2]))
            torch.testing.assert_close(lc_d, h_s1[0], atol=0.0, rtol=0.0)
            self.assertFalse(torch.allclose(lt_d, h_s1[1]))
            self.assertFalse(torch.allclose(le_d, h_s1[2]))

            # 4) graph_config compatibility & cross-load guards.
            self.assertNotIn('seq_diff', m_s1.graph_config)
            self.assertNotIn('seq_diff_branch', m_both.graph_config)
            self.assertEqual(m_cahg.graph_config['seq_diff_branch'], 'cahg')
            self.assertEqual(m_dtg.graph_config['seq_diff_branch'], 'dtg')

            ckpt_path = self.root / 'branch.pt'
            models = (m_s1, m_both, m_cahg, m_dtg)
            for i, src in enumerate(models):
                torch.save({'model': src.state_dict(), 'graph_config': src.graph_config,
                            'epoch': 3}, ckpt_path)
                for j, dst in enumerate(models):
                    if i == j:
                        self.assertEqual(pipeline.load_checkpoint(str(ckpt_path), dst)[1], 3)
                    else:
                        with self.assertRaises(ValueError):
                            pipeline.load_checkpoint(str(ckpt_path), dst)

            # Legacy checkpoint rejected by single-branch models specifically via --seq-diff guard.
            with patch.multiple(C, WARMUP_STEPS=0, DTG_MODE='original'):
                m_plain = pipeline.build_model(torch.device('cpu'))
                torch.save({'model': m_plain.state_dict(), 'epoch': 1}, ckpt_path)
                for branch in ('cahg', 'dtg'):
                    with patch.multiple(C, SEQ_DIFF=True, SEQ_DIFF_BRANCH=branch):
                        m_single = pipeline.build_model(torch.device('cpu'))
                    with self.assertRaisesRegex(ValueError, '--seq-diff'):
                        pipeline.load_checkpoint(str(ckpt_path), m_single)

            # Invalid combinations raise ValueError.
            with self.assertRaises(ValueError):
                DKT(6, 1, m_s1.G, None, None, dtg_mode='original', seq_diff=False, seq_diff_branch='cahg')
            with self.assertRaises(ValueError):
                DKT(6, 1, m_s1.G, None, None, dtg_mode='original', seq_diff=True, seq_diff_branch='invalid')

        # 5) CLI validation & isolated artifact directories.
        with self.assertRaises(SystemExit):
            run.parse_args(['--seq-diff-branch', 'cahg'])
        with self.assertRaises(ValueError):
            C.configure_experiment('assist2017', 'static', 5.0, 216, seq_diff=False, seq_diff_branch='dtg')

        split_meta = {'train': {'blocks': 1}, 'valid': {'blocks': 1}}
        cases = [
            (['--stage', 'split', '--dtg-mode', 'disentangled', '--seq-diff',
              '--seq-diff-branch', 'cahg', '--warmup-steps', '25'],
             'cahg', 'static_dtg_disentangled_seq_diff_cahg_warmup25'),
            (['--stage', 'split', '--dtg-mode', 'disentangled', '--seq-diff',
              '--seq-diff-branch', 'dtg', '--warmup-steps', '25'],
             'dtg', 'static_dtg_disentangled_seq_diff_dtg_warmup25'),
            (['--stage', 'split', '--dtg-mode', 'disentangled', '--seq-diff',
              '--seq-diff-branch', 'both', '--warmup-steps', '25'],
             'both', 'static_dtg_disentangled_seq_diff_warmup25'),
        ]
        for argv, exp_branch, exp_variant in cases:
            with patch.dict(vars(C)), patch.object(C, 'ROOT_DIR', self.root), \
                    patch.object(run.split_mod, 'split_blocks', return_value=split_meta):
                run.main(argv)
                self.assertTrue(C.SEQ_DIFF)
                self.assertEqual(C.SEQ_DIFF_BRANCH, exp_branch)
                expected_rel = Path('assist2017') / exp_variant / 'seed216'
                self.assertEqual(Path(C.OUT_DIR), self.root / 'outputs' / expected_rel)
                self.assertEqual(Path(C.CKPT_DIR),
                                 self.root / 'KnowledgeTracing' / 'model' / 'checkpoints' / expected_rel)


if __name__ == '__main__':
    unittest.main()
