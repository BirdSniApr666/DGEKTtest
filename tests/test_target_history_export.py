import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss
from torch.utils.data import DataLoader

from KnowledgeTracing.Constant import Constants as C
from KnowledgeTracing.data.personal import PersonalDataset, collate_personal
from KnowledgeTracing.evaluation import export, pipeline, run


class FixedHeads(torch.nn.Module):
    def forward(self, batch):
        logits = torch.arange(4, dtype=torch.float32).expand(*batch['nodes'].shape, 4)
        return logits, -logits, logits


class TargetHistoryExportTests(unittest.TestCase):
    def test_export_valid_cli_uses_matching_weights_and_never_opens_test_split(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(vars(C)):
            root = Path(directory)
            C.ROOT_DIR = root
            C.numbers = {'assist2017': 3}
            C.skill = {'assist2017': 2}
            C.apply_overrides(EMB=4, HIDDEN=3, MAX_STEP=4)
            split = root / 'Dataset' / 'assist2017' / 'split_seed216'
            split.mkdir(parents=True)
            for name in ('train.csv', 'valid.csv'):
                (split / name).write_text('4\n1,1,2,3\n1,1,1,2\n0,1,1,0\n')
            h_dir = root / 'Dataset' / 'H'
            h_dir.mkdir()
            (h_dir / '2017.csv').write_text('1,0\n1,0\n0,1\n')
            checkpoints = {}
            for mode in ('none', 'separate'):
                C.configure_experiment('assist2017', 'static', 5, 216, history_mode=mode)
                model = pipeline.build_model(torch.device('cpu'))
                path = Path(C.CKPT_DIR) / 'best.pt'
                path.parent.mkdir(parents=True)
                checkpoints[mode] = path
                if mode == 'none':
                    self.assertNotIn('history_mode', model.graph_config)
                else:
                    with torch.no_grad():
                        model.history_weight.copy_(torch.tensor([0.25, 0.75]))
                    with self.assertRaisesRegex(ValueError, 'configuration mismatch'):
                        pipeline.load_checkpoint(checkpoints['none'], model)
                torch.save({'model': model.state_dict(), 'graph_config': model.graph_config}, path)
                with patch.object(run, 'getTestLoader', side_effect=AssertionError('opened test')), \
                        patch.object(pipeline, 'setup_logger'):
                    run.main(['--dataset', 'assist2017', '--history-mode', mode,
                              '--stage', 'export-valid', '--device', 'cpu'])
                output = Path(C.OUT_DIR)
                rows = pd.read_csv(output / 'predictions_valid.csv')
                self.assertEqual(rows.history_type.tolist(), ['immediate_repeat', 'new_related', 'new_concept'])
                self.assertTrue((output / 'history_groups_valid.csv').exists())
                self.assertFalse((output / 'predictions_test.csv').exists())
            self.assertNotEqual(checkpoints['none'], checkpoints['separate'])
            legacy_path = root / 'legacy.pt'
            torch.save({'model': {}}, legacy_path)
            with self.assertRaisesRegex(ValueError, 'no trained target-history weights'):
                pipeline.load_checkpoint(legacy_path, model)

    def test_validation_only_joins_target_metadata_and_reports_disjoint_groups(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'valid.csv'
            path.write_text(
                '9\n1,1,2,1,3,1,4,2,3\n1,1,1,1,2,1,3,1,2\n0,1,1,0,1,0,1,1,0\n'
                '4\n2,1,1,2\n1,1,1,1\n1,0,0,1\n', encoding='utf-8')
            dataset = PersonalDataset(path, 4, 4, personal=False,
                                      question_concepts=[[0], [0], [1], [2]])
            loader = DataLoader(dataset, batch_size=2, collate_fn=collate_personal)
            ckpt = root / 'weights.pt'
            ckpt.touch()
            with patch.multiple(C, MAX_STEP=4, NUM_OF_QUESTIONS=4, VALID_PATH=str(path),
                                TEST_PATH=str(root / 'absent.csv')), \
                    patch.object(export, '_load_model', return_value=FixedHeads()):
                reports = export.export_all(None, loader, None, 'cpu', str(ckpt), str(root))
            self.assertEqual(len(reports), 1)
            self.assertEqual(reports[0]['excluded_padding_chunks'], 1)
            self.assertFalse((root / 'predictions_test.csv').exists())
            rows = pd.read_csv(reports[0]['csv'])
            self.assertEqual(rows.history_type.tolist(), [
                'immediate_repeat', 'new_related', 'spaced_repeat', 'repeat_outside_chunk',
                'new_concept', 'repeat_outside_chunk', 'new_related', 'immediate_repeat', 'spaced_repeat',
            ])
            for column, expected in [
                    ('evidence_step', [0, 1, 1, -1, -1, -1, 0, 1, 0]),
                    ('previous_correct', [0, 1, 1, -1, -1, -1, 1, 0, 1]),
                    ('evidence_gap', [1, 1, 2, -1, -1, -1, 1, 1, 3])]:
                self.assertEqual(rows[column].fillna(-1).tolist(), expected)

            summary = pd.read_csv(reports[0]['history_groups_csv'])
            totals = summary[summary.previous_correct.isna()].set_index('history_type')
            self.assertEqual(totals.drop('overall').n.sum(), len(rows))
            self.assertEqual(totals.loc['overall', 'n_positive'], rows.y_true.sum())
            self.assertEqual(totals.loc['overall', 'n_negative'], len(rows) - rows.y_true.sum())
            self.assertAlmostEqual(totals.loc['overall', 'auc'], reports[0]['auc'])
            self.assertAlmostEqual(totals.loc['overall', 'log_loss'], log_loss(rows.y_true, rows.prob_mean))
            self.assertTrue(np.isnan(totals.loc['new_concept', 'auc']))
            self.assertTrue(np.isfinite(totals.loc['new_concept', 'log_loss']))
            group = summary[(summary.history_type == 'new_related') & (summary.previous_correct == 1)].iloc[0]
            self.assertEqual(group.n, 2)
            self.assertEqual(group.actual_correct_rate, 0.5)
            new_items = rows.loc[rows.history_type == 'new_related']
            self.assertAlmostEqual(group.mean_predicted_probability, new_items.prob_mean.mean())
