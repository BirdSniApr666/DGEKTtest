import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from KnowledgeTracing.Constant import Constants as C
from KnowledgeTracing.data.personal import PersonalDataset, collate_personal
from KnowledgeTracing.data.target_history import (
    FAIL_STREAK_BUCKET_LABELS, NUM_FAIL_STREAK_BUCKETS, bucketize_consec_fails,
)
from KnowledgeTracing.evaluation import eval as kt_eval, export, pipeline, run
from KnowledgeTracing.model.Model import DKT, FailStreakCalibrator


class FailStreakS5aTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def _write_long_streak_csv(self, path):
        # Student 0 (22 steps, max_step=6 -> chunks [0..5], [6..11], [12..17], [18..21]):
        # 18 consecutive failures on q=1 (pos 0..17), then correct on q=1 at pos 18 (consec_fails=18 -> 16+),
        # then q=2 at pos 19 (new_related, cf=0), q=3 at pos 20 (new_concept, cf=0),
        # then q=1 at pos 21 (spaced_repeat in chunk 3, cf=0).
        # Student 1 (14 steps, max_step=6 -> chunks [0..5], [6..11], [12..13]):
        # q=2 at pos 0 (ans=1), q=3 at pos 1..5 (ans=0 -> 1..4), q=3 at pos 6 (ans=1, cf=5),
        # q=2 at pos 7 (repeat_outside_chunk, gap=7 > step(1)+warmup(2)=3 -> invisible!),
        # q=3 at pos 8 (spaced_repeat, cf=0), q=1 at pos 9 (new_related_outside_chunk, gap=9 -> invisible!),
        # q=2 at pos 10 (spaced_repeat), q=3 at pos 11 (spaced_repeat),
        # q=2 at pos 12 (chunk start), q=2 at pos 13 (repeat_outside_chunk? no, pos 12 is q=2 -> immediate_repeat, cf=1),
        # Let's make pos 13 = q=3 so pos 13 has evidence at pos 11 -> gap=2 <= step(1)+warmup(2)=3 -> visible!
        q0 = [1] * 19 + [2, 3, 1]
        c0 = [1] * 19 + [1, 2, 1]
        a0 = [0] * 18 + [1, 1, 0, 1]
        q1 = [2, 3, 3, 3, 3, 3, 3, 1, 3, 2, 2, 3, 2, 3]
        c1 = [1, 2, 2, 2, 2, 2, 2, 1, 2, 1, 1, 2, 1, 2]
        a1 = [1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1]
        text = (
            f"{len(q0)}\n"
            f"{','.join(map(str, q0))}\n"
            f"{','.join(map(str, c0))}\n"
            f"{','.join(map(str, a0))}\n"
            f"{len(q1)}\n"
            f"{','.join(map(str, q1))}\n"
            f"{','.join(map(str, c1))}\n"
            f"{','.join(map(str, a1))}\n"
        )
        path.write_text(text, encoding='utf-8')
        return (q0, c0, a0), (q1, c1, a1)

    def test_bucketize_consec_fails_exact_boundaries_torch_and_numpy(self):
        self.assertEqual(NUM_FAIL_STREAK_BUCKETS, 11)
        self.assertEqual(
            FAIL_STREAK_BUCKET_LABELS,
            ('0', '1', '2', '3', '4', '5', '6', '7', '8-10', '11-15', '16+'),
        )
        raw = [-5, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 16, 17, 100]
        expected = [0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8, 9, 9, 9, 10, 10, 10]

        t_in = torch.tensor(raw, dtype=torch.long)
        t_orig = t_in.clone()
        t_out = bucketize_consec_fails(t_in)
        self.assertEqual(t_out.tolist(), expected)
        torch.testing.assert_close(t_in, t_orig, atol=0, rtol=0)

        np_in = np.asarray(raw, dtype=np.int64)
        np_orig = np_in.copy()
        np_out = bucketize_consec_fails(np_in)
        self.assertEqual(np_out.tolist(), expected)
        np.testing.assert_array_equal(np_in, np_orig)

    def test_zero_init_parity_param_counts_and_two_step_gradients_on_m1_and_a2_asym(self):
        path = self.root / 'train.csv'
        self._write_long_streak_csv(path)
        h_path = self.root / 'H.csv'
        h_path.write_text('1,0\n1,0\n0,1\n', encoding='utf-8')
        tags = [[0], [0], [1]]

        ds = PersonalDataset(path, max_step=6, num_questions=3, personal=False,
                             question_concepts=tags, warmup_steps=2)
        batch = next(iter(DataLoader(ds, batch_size=len(ds), collate_fn=collate_personal)))

        for dtg_mode, seq_diff, branch in (('original', False, 'both'), ('disentangled', True, 'cahg')):
            with self.subTest(dtg_mode=dtg_mode, seq_diff=seq_diff, branch=branch), \
                    patch.multiple(C, TRAIN_PATH=str(path), H_PATH=str(h_path),
                                   VALID_PATH=str(self.root / 'missing-valid.csv'),
                                   TEST_PATH=str(self.root / 'missing-test.csv'),
                                   FULL_TRAIN_PATH=str(self.root / 'missing-full.csv'),
                                   NUM_OF_QUESTIONS=3, NUM_OF_CONCEPTS=2, EMB=8, HIDDEN=6,
                                   MAX_STEP=6, WARMUP_STEPS=2, TRANSITION='static', CAHG='original',
                                   DTG_MODE=dtg_mode, SEQ_DIFF=seq_diff, SEQ_DIFF_BRANCH=branch,
                                   HISTORY_MODE='none', FAIL_STREAK_MODE='none', FAIL_STREAK_DIM=4):
                pipeline.set_seed(216)
                m_base = pipeline.build_model(torch.device('cpu'))
                n_base = sum(p.numel() for p in m_base.parameters())
                loss_fn = kt_eval.lossFunc(6, 6, torch.device('cpu'))

                with torch.no_grad():
                    base_heads = m_base(batch)
                    base_loss = loss_fn(*base_heads, batch)

                # Expected param counts for H=6, dim=4:
                # bias: 11 (Embedding(11, 1))
                # interact: 11 + (2*6*4 + 4) + (4 + 4) + 11*4 = 11 + 52 + 8 + 44 = 115
                for mode, exp_added in (('bias', 11), ('interact', 115)):
                    with patch.object(C, 'FAIL_STREAK_MODE', mode):
                        pipeline.set_seed(216)
                        m_fs = pipeline.build_model(torch.device('cpu'))
                    self.assertEqual(sum(p.numel() for p in m_fs.parameters()) - n_base, exp_added)

                    # 1) Exact bitwise zero-init parity on heads, delta, loss, kd, probs.
                    with torch.no_grad():
                        *fs_heads, delta = m_fs(batch)
                        fs_loss = loss_fn(*fs_heads, delta, batch)
                    self.assertEqual(delta.shape, (len(ds), 5))
                    torch.testing.assert_close(delta, torch.zeros_like(delta), atol=0.0, rtol=0.0)
                    for h_b, h_f in zip(base_heads, fs_heads):
                        torch.testing.assert_close(h_f, h_b, atol=0.0, rtol=0.0)
                    for lb, lf in zip(base_loss, fs_loss):
                        torch.testing.assert_close(lf, lb, atol=0.0, rtol=0.0)

                    # 2) Bucket 0 strictly anchored to 0.0 and KD strictly invariant even with non-zero weights.
                    with torch.no_grad():
                        m_fs.fail_streak_calibrator.bucket_bias.weight[1:].fill_(0.35)
                        if mode == 'interact':
                            m_fs.fail_streak_calibrator.bucket_emb.weight[1:].normal_(0.0, 0.2)
                        *raw_nz, delta_nz = m_fs(batch)
                        _, kd_nz, _, _ = loss_fn(*raw_nz, delta_nz, batch)
                    zero_mask = batch['consec_fails'][:, 1:] == 0
                    self.assertTrue(zero_mask.any())
                    torch.testing.assert_close(delta_nz[zero_mask], torch.zeros_like(delta_nz[zero_mask]),
                                               atol=0.0, rtol=0.0)
                    torch.testing.assert_close(kd_nz, base_loss[1], atol=0.0, rtol=0.0)

                    # 3) Two-step gradient check from clean zero-init.
                    with patch.object(C, 'FAIL_STREAK_MODE', mode):
                        pipeline.set_seed(216)
                        m_tr = pipeline.build_model(torch.device('cpu'))
                    opt = torch.optim.Adam(m_tr.parameters(), lr=1e-2)
                    cal = m_tr.fail_streak_calibrator

                    opt.zero_grad()
                    l1, kd1, p1, _ = loss_fn(*m_tr(batch), batch)
                    self.assertTrue(torch.isfinite(l1) and torch.isfinite(p1).all())
                    (l1 + kd1).backward()
                    self.assertTrue(torch.isfinite(cal.bucket_bias.weight.grad).all())
                    self.assertEqual(cal.bucket_bias.weight.grad[0].abs().sum().item(), 0.0)
                    self.assertGreater(cal.bucket_bias.weight.grad[1:].abs().sum().item(), 0.0)
                    if mode == 'interact':
                        self.assertTrue(torch.isfinite(cal.bucket_emb.weight.grad).all())
                        self.assertEqual(cal.bucket_emb.weight.grad[0].abs().sum().item(), 0.0)
                        self.assertGreater(cal.bucket_emb.weight.grad[1:].abs().sum().item(), 0.0)
                    opt.step()
                    self.assertEqual(cal.bucket_bias.weight[0].item(), 0.0)
                    if mode == 'interact':
                        self.assertEqual(cal.bucket_emb.weight[0].abs().sum().item(), 0.0)

                    opt.zero_grad()
                    l2, kd2, _, _ = loss_fn(*m_tr(batch), batch)
                    (l2 + kd2).backward()
                    if mode == 'interact':
                        for pname in ('state_proj.weight', 'state_proj.bias', 'state_norm.weight', 'state_norm.bias'):
                            param = dict(cal.named_parameters())[pname]
                            self.assertIsNotNone(param.grad, f'Missing grad for {pname}')
                            self.assertTrue(torch.isfinite(param.grad).all())
                            self.assertGreater(param.grad.abs().sum().item(), 0.0)
                    opt.step()

    def test_flipping_target_answer_bitwise_invariance_and_future_causality(self):
        """Ironclad anti-leakage test: flipping answers[t+1] in raw CSV must leave the
        predicted probability and S5a delta at target t+1 (and all earlier steps) bit-for-bit identical."""
        path = self.root / 'seq.csv'
        (q0, c0, a0), _ = self._write_long_streak_csv(path)
        h_path = self.root / 'H.csv'
        h_path.write_text('1,0\n1,0\n0,1\n', encoding='utf-8')
        tags = [[0], [0], [1]]

        def make_batch(answers_s0):
            p = self.root / 'tmp_seq.csv'
            p.write_text(
                f"{len(q0)}\n{','.join(map(str, q0))}\n{','.join(map(str, c0))}\n{','.join(map(str, answers_s0))}\n",
                encoding='utf-8',
            )
            ds = PersonalDataset(p, max_step=6, num_questions=3, personal=False,
                                 question_concepts=tags, warmup_steps=2)
            return collate_personal([ds[i] for i in range(len(ds))])

        ref_batch = make_batch(a0)

        for mode in ('bias', 'interact'):
            with self.subTest(mode=mode), \
                    patch.multiple(C, TRAIN_PATH=str(path), H_PATH=str(h_path),
                                   VALID_PATH=str(self.root / 'missing-valid.csv'),
                                   TEST_PATH=str(self.root / 'missing-test.csv'),
                                   FULL_TRAIN_PATH=str(self.root / 'missing-full.csv'),
                                   NUM_OF_QUESTIONS=3, NUM_OF_CONCEPTS=2, EMB=8, HIDDEN=6,
                                   MAX_STEP=6, WARMUP_STEPS=2, TRANSITION='static', CAHG='original',
                                   DTG_MODE='disentangled', SEQ_DIFF=True, SEQ_DIFF_BRANCH='cahg',
                                   HISTORY_MODE='none', FAIL_STREAK_MODE=mode, FAIL_STREAK_DIM=4):
                loss_fn = kt_eval.lossFunc(6, 6, torch.device('cpu'))
                pipeline.set_seed(77)
                model = pipeline.build_model(torch.device('cpu'))
                # Activate all S5a & SeqDiff weights so any leakage would immediately perturb outputs.
                with torch.no_grad():
                    model.seq_diff_h.out_proj.weight.normal_(0.0, 0.25)
                    model.fail_streak_calibrator.bucket_bias.weight[1:].normal_(0.0, 0.5)
                    if mode == 'interact':
                        model.fail_streak_calibrator.bucket_emb.weight[1:].normal_(0.0, 0.5)
                model.eval()

                with torch.no_grad():
                    *ref_heads, ref_delta = model(ref_batch)
                    loss_fn.collect = True
                    _, _, ref_probs, ref_labels = loss_fn(*ref_heads, ref_delta, ref_batch)
                    ref_details = loss_fn.last_details
                    loss_fn.collect = False

                # Check every scored target position across chunks 0, 1, 2, 3 (including cross-chunk 16+ streak!).
                scored_positions = [pos for pos in range(len(q0)) if pos % 6 != 0]
                self.assertIn(7, scored_positions)   # chunk 1, cross-chunk streak=7
                self.assertIn(13, scored_positions)  # chunk 2, cross-chunk streak=13 (11-15)
                self.assertIn(19, scored_positions)  # chunk 3, new_related after 18-fail streak
                for target_pos in scored_positions:
                    flipped_a0 = a0.copy()
                    flipped_a0[target_pos] = 1 - flipped_a0[target_pos]
                    flip_batch = make_batch(flipped_a0)
                    with torch.no_grad():
                        *fl_heads, fl_delta = model(flip_batch)
                        loss_fn.collect = True
                        _, _, _, _ = loss_fn(*fl_heads, fl_delta, flip_batch)
                        fl_details = loss_fn.last_details
                        loss_fn.collect = False

                    chunk_id, step_in_chunk = divmod(target_pos, 6)
                    t_idx = step_in_chunk - 1  # 0-based index into delta[:, :] and details[chunk_id]

                    # Target delta and all three head probabilities + p_mean at target_pos must be bitwise identical!
                    torch.testing.assert_close(fl_delta[chunk_id, :t_idx + 1],
                                               ref_delta[chunk_id, :t_idx + 1], atol=0.0, rtol=0.0)
                    for key in ('pc', 'pt', 'penm', 'p_mean'):
                        torch.testing.assert_close(fl_details[chunk_id][key][:t_idx + 1],
                                                   ref_details[chunk_id][key][:t_idx + 1], atol=0.0, rtol=0.0)
                    # Ground-truth label at target_pos MUST have flipped.
                    self.assertNotEqual(fl_details[chunk_id]['a'][t_idx].item(),
                                        ref_details[chunk_id]['a'][t_idx].item())
                    # All strictly earlier chunks must remain completely untouched.
                    for prev_c in range(chunk_id):
                        torch.testing.assert_close(fl_details[prev_c]['p_mean'],
                                                   ref_details[prev_c]['p_mean'], atol=0.0, rtol=0.0)

    def test_within_bucket_ranking_sensitivity_bias_vs_interact(self):
        torch.manual_seed(5)
        counts = torch.tensor([[12, 12], [0, 16]], dtype=torch.long)
        out_h = torch.randn(2, 2, 6)
        out_d = torch.randn(2, 2, 6)

        cal_bias = FailStreakCalibrator('bias', hidden_dim=6, emb_dim=4)
        cal_int = FailStreakCalibrator('interact', hidden_dim=6, emb_dim=4)
        with torch.no_grad():
            cal_bias.bucket_bias.weight[1:].normal_(0.0, 0.5)
            cal_int.bucket_bias.weight.copy_(cal_bias.bucket_bias.weight)
            cal_int.bucket_emb.weight[1:].normal_(0.0, 0.5)

        d_bias = cal_bias(counts, out_h, out_d)
        d_int = cal_int(counts, out_h, out_d)
        # Same bucket (k=12 -> bucket 9) gets identical constant shift in bias mode,
        # but distinct state-conditioned scores in interact mode!
        torch.testing.assert_close(d_bias[0, 0], d_bias[0, 1], atol=0.0, rtol=0.0)
        self.assertFalse(torch.allclose(d_int[0, 0], d_int[0, 1]))
        # Bucket 0 strictly 0.0 in both modes.
        self.assertEqual(d_bias[1, 0].item(), 0.0)
        self.assertEqual(d_int[1, 0].item(), 0.0)

    def test_export_fine_fail_streak_and_prefix_visibility_partition(self):
        path = self.root / 'valid.csv'
        self._write_long_streak_csv(path)
        tags = [[0], [0], [1]]
        with patch.multiple(C, MAX_STEP=6, NUM_OF_QUESTIONS=3, EMB=4, WARMUP_STEPS=2):
            graph = torch.eye(6).to_sparse()
            torch.manual_seed(7)
            model = DKT(3, 1, graph, graph, graph, warmup_steps=2, fail_streak_mode='bias')
            ds = PersonalDataset(path, 6, 3, personal=False, question_concepts=tags, warmup_steps=2)
            loader = DataLoader(ds, batch_size=2, collate_fn=collate_personal)
            rep = export.export_split(
                model, loader, kt_eval.lossFunc(3, 6, 'cpu'), 'cpu',
                str(path), str(self.root / 'out' / 'predictions_valid.csv'), 'valid',
            )

            frame = pd.read_csv(rep['csv'])
            # Legacy fail_streak_valid.csv unchanged!
            fs_old = pd.read_csv(rep['fail_streak_csv']).set_index('consec_fails_bucket')
            self.assertEqual(list(fs_old.index), ['1', '2', '3', '4', '5', '6+'])

            # New fail_streak_fine_valid.csv has exact 11 fine buckets + 2 rollups.
            fs_fine = pd.read_csv(rep['fail_streak_fine_csv']).set_index('consec_fails_bucket')
            expected_fine_idx = list(FAIL_STREAK_BUCKET_LABELS) + ['6+_all', '12+_memo']
            self.assertEqual(list(fs_fine.index), expected_fine_idx)
            # First 11 fine buckets strictly partition ALL valid rows.
            self.assertEqual(int(fs_fine.loc[list(FAIL_STREAK_BUCKET_LABELS), 'n'].sum()), len(frame))
            # Fine buckets 6..16+ strictly partition 6+_all and legacy 6+.
            n_6p_fine = int(fs_fine.loc[['6', '7', '8-10', '11-15', '16+'], 'n'].sum())
            self.assertEqual(n_6p_fine, int(fs_fine.loc['6+_all', 'n']))
            self.assertEqual(n_6p_fine, int(fs_old.loc['6+', 'n']))
            # Verify 16+ bucket captured Student 0's pos 16, 17 (pos 18 is chunk start -> skipped).
            self.assertEqual(int(fs_fine.loc['16+', 'n']), 2)
            self.assertEqual(int(fs_fine.loc['12+_memo', 'n']), 5)  # pos 13,14,15,16,17

            # Prefix visibility CSV partitions outside_chunk rows cleanly.
            vis = pd.read_csv(rep['outside_chunk_visibility_csv']).set_index('metric_group')
            n_rep_out = int((frame['history_type'] == 'repeat_outside_chunk').sum())
            n_new_out = int((frame['history_type'] == 'new_related_outside_chunk').sum())
            self.assertEqual(int(vis.loc['repeat_outside_visible', 'n'] + vis.loc['repeat_outside_invisible', 'n']),
                             n_rep_out)
            self.assertEqual(int(vis.loc['new_related_outside_visible', 'n'] + vis.loc['new_related_outside_invisible', 'n']),
                             n_new_out)
            # Student 1 pos 13 (q=3, last at pos 11, gap=2 <= step(1)+warmup(2)=3) is repeat_outside_visible!
            # Student 1 pos 7 (q=2, last at pos 0, gap=7 > step(1)+warmup(2)=3) is repeat_outside_invisible!
            self.assertEqual(int(vis.loc['repeat_outside_visible', 'n']), 1)
            self.assertEqual(int(vis.loc['repeat_outside_invisible', 'n']), 1)
            self.assertEqual(int(vis.loc['new_related_outside_invisible', 'n']), 1)

    def test_graph_config_invariants_checkpoint_guards_and_cli_routing(self):
        path = self.root / 'train.csv'
        self._write_long_streak_csv(path)
        h_path = self.root / 'H.csv'
        h_path.write_text('1,0\n1,0\n0,1\n', encoding='utf-8')

        with patch.multiple(C, TRAIN_PATH=str(path), H_PATH=str(h_path),
                            VALID_PATH=str(self.root / 'missing-valid.csv'),
                            TEST_PATH=str(self.root / 'missing-test.csv'),
                            FULL_TRAIN_PATH=str(self.root / 'missing-full.csv'),
                            NUM_OF_QUESTIONS=3, NUM_OF_CONCEPTS=2, EMB=4, HIDDEN=3,
                            WARMUP_STEPS=0, TRANSITION='static', CAHG='original',
                            DTG_MODE='original', SEQ_DIFF=False, SEQ_DIFF_BRANCH='both',
                            HISTORY_MODE='none', FAIL_STREAK_MODE='none', FAIL_STREAK_DIM=4):
            m_none = pipeline.build_model(torch.device('cpu'))
            self.assertEqual(set(m_none.graph_config),
                             {'dataset', 'transition', 'alpha', 'train_sha256', 'h_sha256'})
            with patch.object(C, 'FAIL_STREAK_MODE', 'bias'):
                m_bias = pipeline.build_model(torch.device('cpu'))
            with patch.object(C, 'FAIL_STREAK_MODE', 'interact'):
                m_int = pipeline.build_model(torch.device('cpu'))

            self.assertEqual(m_bias.graph_config['fail_streak_mode'], 'bias')
            self.assertNotIn('fail_streak_dim', m_bias.graph_config)
            self.assertEqual(m_int.graph_config['fail_streak_mode'], 'interact')
            self.assertEqual(m_int.graph_config['fail_streak_dim'], 4)

            ckpt_path = self.root / 's5a.pt'
            models = (m_none, m_bias, m_int)
            for i, src in enumerate(models):
                torch.save({'model': src.state_dict(), 'graph_config': src.graph_config, 'epoch': 2}, ckpt_path)
                for j, dst in enumerate(models):
                    if i == j:
                        self.assertEqual(pipeline.load_checkpoint(str(ckpt_path), dst)[1], 2)
                    else:
                        with self.assertRaises(ValueError):
                            pipeline.load_checkpoint(str(ckpt_path), dst)

            # Legacy checkpoint (no graph_config) rejected by S5a models.
            torch.save({'model': m_none.state_dict(), 'epoch': 1}, ckpt_path)
            for m_s5 in (m_bias, m_int):
                with self.assertRaisesRegex(ValueError, '--fail-streak-mode'):
                    pipeline.load_checkpoint(str(ckpt_path), m_s5)

            # Missing consec_fails in batch raises clear error.
            with self.assertRaisesRegex(ValueError, 'consec_fails'):
                m_bias({'nodes': torch.tensor([[0, 1, 2]])})

        # CLI routing & artifact isolation.
        split_meta = {'train': {'blocks': 1}, 'valid': {'blocks': 1}}
        cases = [
            (['--stage', 'split', '--warmup-steps', '25', '--fail-streak-mode', 'bias'],
             'bias', 'static_warmup25_fstreak_bias'),
            (['--stage', 'split', '--warmup-steps', '25', '--fail-streak-mode', 'interact'],
             'interact', 'static_warmup25_fstreak_interact'),
            (['--stage', 'split', '--dtg-mode', 'disentangled', '--seq-diff',
              '--seq-diff-branch', 'cahg', '--warmup-steps', '25', '--fail-streak-mode', 'interact'],
             'interact', 'static_dtg_disentangled_seq_diff_cahg_warmup25_fstreak_interact'),
        ]
        for argv, exp_mode, exp_variant in cases:
            with patch.dict(vars(C)), patch.object(C, 'ROOT_DIR', self.root), \
                    patch.object(run.split_mod, 'split_blocks', return_value=split_meta):
                run.main(argv)
                self.assertEqual(C.FAIL_STREAK_MODE, exp_mode)
                expected_rel = Path('assist2017') / exp_variant / 'seed216'
                self.assertEqual(Path(C.OUT_DIR), self.root / 'outputs' / expected_rel)
                self.assertEqual(Path(C.CKPT_DIR),
                                 self.root / 'KnowledgeTracing' / 'model' / 'checkpoints' / expected_rel)


if __name__ == '__main__':
    unittest.main()
