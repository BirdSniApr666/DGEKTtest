import tempfile
import unittest
from pathlib import Path

import numpy as np

from KnowledgeTracing.data.personal import PersonalDataset, collate_personal
from KnowledgeTracing.data.target_history import HistoryType as H, iter_target_history, load_question_concepts


class TargetHistoryDataTests(unittest.TestCase):
    def test_signed_tags_are_answer_independent(self):
        # q1 has concept 1 only on its correct row, and concept 2 only on its incorrect row.
        signed = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 0, 1]]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'H.csv'
            np.savetxt(path, signed, fmt='%d', delimiter=',')
            self.assertEqual(load_question_concepts(path, 2, 2), [[0, 1], [1]])

    def test_first_attempt_whole_prefix_and_only_evidence_in_chunk(self):
        tags = [[0, 1], [0], [1], [2], [2], [0], [3]]
        questions = [1, 2, 1, 1, 4, 3, 2, 5, 7, 6]
        answers = [0, 1, 1, 0, 0, 1, 0, 1, 1, 1]
        a, b = iter_target_history(questions, answers, tags, 5)
        self.assertEqual(a['history_type'].tolist(),
                         [0, H.NEW_RELATED, H.SPACED_REPEAT, H.IMMEDIATE_REPEAT, H.NEW_CONCEPT])
        self.assertEqual(b['history_type'].tolist(),
                         [0, H.REPEAT_OUTSIDE_CHUNK, H.NEW_RELATED_OUTSIDE_CHUNK, H.NEW_CONCEPT, H.NEW_RELATED])
        self.assertEqual(a['evidence_step'].tolist(), [-1, 0, 0, 2, -1])
        self.assertEqual(b['evidence_step'].tolist(), [-1, -1, -1, -1, 1])
        self.assertEqual(b['previous_correct'].tolist(), [-1, -1, -1, -1, 0])
        for target in range(len(questions)):
            changed = answers.copy()
            changed[target] = 1 - changed[target]
            rebuilt = list(iter_target_history(questions, changed, tags, 5))
            for old, new in zip((a, b), rebuilt):
                for key in ('history_type', 'evidence_step'):
                    np.testing.assert_array_equal(old[key], new[key])
            block, step = divmod(target, 5)
            before = (a, b)[block]['previous_correct']
            np.testing.assert_array_equal(before[:step+1], rebuilt[block]['previous_correct'][:step+1])

    def test_student_boundary_padding_and_shuffled_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'students.csv'
            path.write_text('3\n1,1,2\n1,1,2\n0,1,1\n2\n2,1\n2,1\n1,1\n')
            ds = PersonalDataset(path, 3, 2, personal=False, question_concepts=[[0], [1]])
            batch = collate_personal([ds[1], ds[0]])
            self.assertEqual(batch['history_type'].tolist(), [[0, H.NEW_CONCEPT, 0],
                                                              [0, H.IMMEDIATE_REPEAT, H.NEW_CONCEPT]])
            self.assertEqual(batch['previous_correct'].tolist(), [[-1, -1, -1], [-1, 0, -1]])
