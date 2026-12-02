import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from KnowledgeTracing.Constant import Constants as C
from KnowledgeTracing.evaluation.eval import lossFunc
from KnowledgeTracing.model.Model import DKT


class TargetHistoryModelTests(unittest.TestCase):
    def setUp(self):
        settings = patch.multiple(C, NUM_OF_QUESTIONS=3, EMB=4)
        settings.start()
        self.addCleanup(settings.stop)
        self.graph = torch.eye(6).to_sparse()
        self.batch = {
            'nodes': torch.tensor([[0, 3, 4, 0, 2, -1], [3, 1, 5, 0, -1, -1]]),
            'history_type': torch.tensor([[0, 1, 4, 2, 4, 0], [0, 5, 6, 3, 0, 0]]),
            'previous_correct': torch.tensor([[-1, 1, 0, 0, 1, -1], [-1, -1, -1, -1, -1, -1]]),
        }
        self.criterion = lossFunc(3, 6, 'cpu')

    def model(self, mode):
        torch.manual_seed(123)
        return DKT(3, 1, self.graph, self.graph, self.graph, history_mode=mode)

    def test_zero_initialization_recovers_old_heads_probabilities_and_loss(self):
        baseline = self.model('none')
        baseline_heads = baseline({'nodes': self.batch['nodes']})
        self.assertEqual(len(baseline_heads), 3)
        base_count = sum(p.numel() for p in baseline.parameters())
        legacy_loss = self.criterion(*baseline_heads, self.batch)
        for mode, added in [('route', 2), ('shared', 3), ('separate', 4)]:
            with self.subTest(mode=mode):
                model = self.model(mode)
                self.assertEqual(sum(p.numel() for p in model.parameters()) - base_count, added)
                *raw, delta = model(self.batch)
                self.assertEqual(delta.shape, (2, 5))
                torch.testing.assert_close(delta, torch.zeros_like(delta))
                for expected, actual in zip(baseline_heads, raw):
                    torch.testing.assert_close(actual, expected)
                for expected, actual in zip(legacy_loss, self.criterion(*raw, delta, batch=self.batch)):
                    torch.testing.assert_close(actual, expected)

    def test_correction_and_gradients_follow_the_ablation(self):
        for mode, expected in [
            ('route', [.1, -.2, .1, -.2, 0]),
            ('shared', [.4, -.5, -.2, .1, 0]),
            ('separate', [.4, -.8, -.2, .4, 0]),
        ]:
            with self.subTest(mode=mode):
                model = self.model(mode)
                with torch.no_grad():
                    model.history_bias.copy_(torch.tensor([.1, -.2]))
                    if mode in ('shared', 'separate'):
                        model.history_weight.copy_(torch.tensor([.3, .6])[:model.history_weight.numel()])
                *raw, delta = model(self.batch)
                torch.testing.assert_close(delta[0], torch.tensor(expected))
                torch.testing.assert_close(delta[1], torch.zeros(5))
                ce, _, _, _ = self.criterion(*raw, delta, self.batch)
                ce.backward()
                for name, p in model.named_parameters():
                    if name.startswith('history_'):
                        self.assertTrue(torch.isfinite(p.grad).all())
                        self.assertTrue(torch.all(p.grad != 0))

    def test_corrects_supervised_heads_and_exports_but_preserves_all_question_kd(self):
        model = self.model('separate')
        with torch.no_grad():
            model.history_bias.copy_(torch.tensor([.1, -.2]))
            model.history_weight.copy_(torch.tensor([.3, .6]))
        *raw, delta = model(self.batch)
        _, raw_kd, _, _ = self.criterion(*raw, self.batch)
        self.criterion.collect = True
        ce, kd, means, labels = self.criterion(*raw, delta, batch=self.batch)
        torch.testing.assert_close(kd, raw_kd)
        torch.testing.assert_close(labels, torch.tensor([0., 0., 1., 1., 1., 0., 1.]))
        reference_loss = 0
        for i, (q_indices, observed) in enumerate([
            ([0, 1, 0, 2], labels[:4]), ([1, 2, 0], labels[4:]),
        ]):
            heads = []
            for name, logits in zip(('pc', 'pt', 'penm'), raw):
                steps = torch.arange(len(q_indices))
                prob = (logits[i, steps, q_indices] + delta[i, steps]).sigmoid()
                heads.append(prob)
                reference_loss = reference_loss + F.binary_cross_entropy(prob, observed)
                torch.testing.assert_close(self.criterion.last_details[i][name], prob)
            torch.testing.assert_close(self.criterion.last_details[i]['p_mean'], torch.stack(heads).mean(0))
        torch.testing.assert_close(ce, reference_loss)
        torch.testing.assert_close(means, torch.cat([r['p_mean'] for r in self.criterion.last_details]))

    def test_flipping_target_answer_preserves_its_prediction(self):
        model = self.model('shared')
        with torch.no_grad():
            model.history_weight.fill_(.8)
        before = self.criterion(*model(self.batch), self.batch)
        flipped = {k: v.clone() for k, v in self.batch.items()}
        flipped['nodes'][0, 1] = 0  # Change target q1 from incorrect to correct.
        flipped['previous_correct'][0, 2:4] = 1  # Subsequent evidence may change.
        after = self.criterion(*model(flipped), flipped)
        torch.testing.assert_close(before[2][0], after[2][0])
        self.assertNotEqual(before[3][0].item(), after[3][0].item())

    def test_missing_history_metadata_fails_only_for_new_modes(self):
        with self.assertRaisesRegex(ValueError, 'annotated'):
            self.model('separate')({'nodes': self.batch['nodes']})
        self.assertEqual(len(self.model('none')({'nodes': self.batch['nodes']})), 3)
