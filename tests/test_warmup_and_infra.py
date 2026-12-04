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
from KnowledgeTracing.data.target_history import iter_target_history
from KnowledgeTracing.evaluation import eval as kt_eval, export, pipeline, run
from KnowledgeTracing.model.Model import DKT


class WarmupAndInfraTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def _write_two_students(self, path):
        # Student 0: 9 interactions (with max_step=4 -> chunks [0..3], [4..7], [8] singleton tail)
        # q: 1,1,1,1, 1,1,2,3, 3
        # a: 0,0,0,0, 0,1,1,0, 1
        # Notice cross-chunk consecutive failure streak on q=1 at pos 4 (4 fails) and pos 5 (5 fails)!
        # Student 1: 5 interactions -> chunks [0..3], [4] singleton tail
        path.write_text(
            '9\n1,1,1,1,1,1,2,3,3\n1,1,1,1,1,1,1,2,2\n0,0,0,0,0,1,1,0,1\n'
            '5\n2,2,3,1,2\n1,1,2,1,1\n1,0,1,0,1\n',
            encoding='utf-8',
        )

    def test_warmup_layout_student_isolation_and_chunk0_exact_parity(self):
        path = self.root / 'students.csv'
        self._write_two_students(path)
        ds_base = PersonalDataset(path, max_step=4, num_questions=3, personal=False, warmup_steps=0)
        ds_warm = PersonalDataset(path, max_step=4, num_questions=3, personal=False, warmup_steps=2)
        self.assertEqual(len(ds_base), len(ds_warm))

        # Student 0 chunks: indices 0, 1, 2; Student 1 chunks: indices 3, 4.
        # Chunk 0 of student 0: left-aligned, warmup_len=0, no left padding.
        self.assertEqual(ds_warm[0]['warmup_len'], 0)
        self.assertEqual(ds_warm[0]['nodes'].tolist(), [3, 3, 3, 3, -1, -1])
        # Chunk 1 of student 0: 2 warmup tokens from pos 2..3 + 4 target tokens from pos 4..7.
        self.assertEqual(ds_warm[1]['warmup_len'], 2)
        self.assertEqual(ds_warm[1]['nodes'].tolist(), [3, 3, 3, 0, 1, 5])
        # Chunk 2 (singleton tail): 2 warmup tokens from pos 6..7 + 1 target token pos 8.
        self.assertEqual(ds_warm[2]['warmup_len'], 2)
        self.assertEqual(ds_warm[2]['nodes'].tolist(), [1, 5, 2, -1, -1, -1])
        # Chunk 0 of student 1: MUST reset warmup_len=0 (no bleeding from student 0!).
        self.assertEqual(ds_warm[3]['warmup_len'], 0)
        self.assertEqual(ds_warm[3]['nodes'].tolist(), [1, 4, 2, 3, -1, -1])

        # Verify model forward on chunk 0 is bit-for-bit identical between warmup=0 and warmup=2!
        with patch.multiple(C, NUM_OF_QUESTIONS=3, EMB=4):
            graph = torch.eye(6).to_sparse()
            torch.manual_seed(42)
            m_base = DKT(3, 1, graph, graph, graph, warmup_steps=0)
            torch.manual_seed(42)
            m_warm = DKT(3, 1, graph, graph, graph, warmup_steps=2)
            m_warm.load_state_dict(m_base.state_dict(), strict=True)

            b_base = collate_personal([ds_base[0], ds_base[3]])
            b_warm = collate_personal([ds_warm[0], ds_warm[3]])
            out_base = m_base(b_base)
            out_warm = m_warm(b_warm)
            for hb, hw in zip(out_base, out_warm):
                self.assertEqual(hb.shape, hw.shape)
                torch.testing.assert_close(hb, hw)

            # Chunk 1 SHOULD differ from warmup=0 because real prior context changes GRU state!
            b1_base = collate_personal([ds_base[1]])
            b1_warm = collate_personal([ds_warm[1]])
            h1_base = m_base(b1_base)
            h1_warm = m_warm(b1_warm)
            self.assertEqual(h1_base[0].shape, (1, 4, 3))
            self.assertEqual(h1_warm[0].shape, (1, 4, 3))
            self.assertFalse(torch.allclose(h1_base[2], h1_warm[2]))

    def test_personal_counts_not_double_counted_with_warmup(self):
        path = self.root / 'students.csv'
        # Student nodes: [0, 3, 0, 3, 0, 0]
        path.write_text('6\n1,2,1,2,1,1\n1,2,1,2,1,1\n1,0,1,0,1,1\n', encoding='utf-8')
        ds_base = PersonalDataset(path, max_step=3, num_questions=2, personal=True, warmup_steps=0)
        ds_warm = PersonalDataset(path, max_step=3, num_questions=2, personal=True, warmup_steps=2)
        # In chunk 1, target step 0 is pos 3 (step=2 inside warmup chunk).
        # Its incoming/outgoing edges must exactly match chunk 1 step 0 of warmup=0!
        for direction in ('in', 'out'):
            base_s0 = {(n, c) for s, n, c in ds_base[1][direction] if s == 0}
            warm_s2 = {(n, c) for s, n, c in ds_warm[1][direction] if s == 2}
            self.assertEqual(base_s0, warm_s2)

    def test_consec_fails_causality_and_cross_chunk_tracking(self):
        tags = [[0], [0], [1]]
        questions = [1, 1, 1, 1, 1, 1, 2, 3, 3]
        answers = [0, 0, 0, 0, 0, 1, 1, 0, 1]
        chunks = list(iter_target_history(questions, answers, tags, max_step=4))
        # Chunk 0: step 0 not scored (0); steps 1,2,3 have 1,2,3 prior fails on q=1.
        self.assertEqual(chunks[0]['consec_fails'].tolist(), [0, 1, 2, 3])
        # Chunk 1: step 0 (pos 4) not scored (0); step 1 (pos 5) has 5 prior fails across boundary!
        # step 2 (pos 6, q=2) -> 0; step 3 (pos 7, q=3) -> 0.
        self.assertEqual(chunks[1]['consec_fails'].tolist(), [0, 5, 0, 0])
        # Causality check: flipping answers[target] cannot affect consec_fails at <= target.
        for target in range(len(questions)):
            flipped = answers.copy()
            flipped[target] = 1 - flipped[target]
            rebuilt = list(iter_target_history(questions, flipped, tags, max_step=4))
            blk, stp = divmod(target, 4)
            np.testing.assert_array_equal(chunks[blk]['consec_fails'][:stp + 1],
                                          rebuilt[blk]['consec_fails'][:stp + 1])

    def test_export_parity_paper_metrics_and_fail_streak(self):
        path = self.root / 'valid.csv'
        self._write_two_students(path)
        tags = [[0], [0], [1]]
        with patch.multiple(C, MAX_STEP=4, NUM_OF_QUESTIONS=3, EMB=4):
            graph = torch.eye(6).to_sparse()
            torch.manual_seed(7)
            m_base = DKT(3, 1, graph, graph, graph, warmup_steps=0)
            torch.manual_seed(7)
            m_warm = DKT(3, 1, graph, graph, graph, warmup_steps=2)
            m_warm.load_state_dict(m_base.state_dict(), strict=True)

            ds_base = PersonalDataset(path, 4, 3, personal=False, question_concepts=tags, warmup_steps=0)
            ds_warm = PersonalDataset(path, 4, 3, personal=False, question_concepts=tags, warmup_steps=2)
            l_base = DataLoader(ds_base, batch_size=2, collate_fn=collate_personal)
            l_warm = DataLoader(ds_warm, batch_size=2, collate_fn=collate_personal)

            r_base = export.export_split(m_base, l_base, kt_eval.lossFunc(3, 4, 'cpu'), 'cpu',
                                         str(path), str(self.root / 'base' / 'predictions_valid.csv'), 'valid')
            r_warm = export.export_split(m_warm, l_warm, kt_eval.lossFunc(3, 4, 'cpu'), 'cpu',
                                         str(path), str(self.root / 'warm' / 'predictions_valid.csv'), 'valid')

            df_base = pd.read_csv(r_base['csv'])
            df_warm = pd.read_csv(r_warm['csv'])
            # Exact same target rows & labels!
            self.assertEqual(len(df_base), len(df_warm))
            for col in ('sample_idx', 'block_id', 'chunk_id', 'step', 'question_id', 'y_true',
                        'history_type', 'consec_fails'):
                self.assertEqual(df_base[col].tolist(), df_warm[col].tolist())

            # Verify paper_metrics_valid.csv & fail_streak_valid.csv
            pm = pd.read_csv(r_warm['paper_metrics_csv']).set_index('metric_group')
            self.assertEqual(pm.loc['NAUC', 'n'] + pm.loc['any_repeat', 'n'], pm.loc['overall', 'n'])
            fs = pd.read_csv(r_warm['fail_streak_csv']).set_index('consec_fails_bucket')
            self.assertEqual(list(fs.index), ['1', '2', '3', '4', '5', '6+'])
            self.assertEqual(int(fs.loc['5', 'n']), 1)  # Cross-chunk 5-fail streak on q=1!

    def test_early_stopping_patience_and_cli_routing(self):
        with patch.dict(vars(C)), patch.object(C, 'ROOT_DIR', self.root):
            C.configure_experiment('assist2017', 'static', 5.0, 216, warmup_steps=25)
            self.assertEqual(C.WARMUP_STEPS, 25)
            self.assertTrue(C.OUT_DIR.endswith(str(Path('assist2017') / 'static_warmup25' / 'seed216')))
            C.configure_experiment('assistednet', 'static', 5.0, 216, warmup_steps=25)
            self.assertEqual(C.NUM_OF_QUESTIONS, 10795)
            self.assertEqual(C.H, 'ednet')

        # Synthetic early stopping check: valid_auc peaks at epoch 2, patience=2 -> stops at epoch 4.
        path = self.root / 'train.csv'
        self._write_two_students(path)
        h_path = self.root / 'H.csv'
        h_path.write_text('1,0\n1,0\n0,1\n', encoding='utf-8')
        ds = PersonalDataset(path, 4, 3, personal=False, warmup_steps=2)
        loader = DataLoader(ds, batch_size=2, collate_fn=collate_personal)
        aucs = iter([(0.60, 0.5), (0.75, 0.6), (0.74, 0.6), (0.73, 0.6), (0.99, 0.9)])
        with patch.multiple(C, TRAIN_PATH=str(path), H_PATH=str(h_path),
                            NUM_OF_QUESTIONS=3, NUM_OF_CONCEPTS=2, EMB=4, HIDDEN=3,
                            MAX_STEP=4, WARMUP_STEPS=2, TRANSITION='static', CAHG='original',
                            HISTORY_MODE='none'), \
                patch.object(kt_eval, 'train_epoch', side_effect=lambda m, l, o, lf: (m, o, 1.0)), \
                patch.object(kt_eval, 'test_epoch', side_effect=lambda *a, **kw: next(aucs)):
            summary = pipeline.train(loader, loader, torch.device('cpu'), epochs=10,
                                     ckpt_dir=str(self.root / 'ckpts'),
                                     out_dir=str(self.root / 'out'), patience=2)
        self.assertTrue(summary['early_stopped'])
        self.assertEqual(summary['epochs_run'], 4)
        self.assertAlmostEqual(summary['best_auc'], 0.75)

        # Checkpoint compatibility check: cannot load warmup=2 checkpoint into warmup=0 model.
        with patch.multiple(C, TRAIN_PATH=str(path), H_PATH=str(h_path),
                            NUM_OF_QUESTIONS=3, NUM_OF_CONCEPTS=2, EMB=4, HIDDEN=3,
                            MAX_STEP=4, WARMUP_STEPS=0, TRANSITION='static', CAHG='original',
                            HISTORY_MODE='none'):
            m0 = pipeline.build_model(torch.device('cpu'))
            self.assertNotIn('warmup_steps', m0.graph_config)
            with self.assertRaisesRegex(ValueError, 'configuration mismatch'):
                pipeline.load_checkpoint(summary['best_ckpt'], m0)


if __name__ == '__main__':
    unittest.main()
