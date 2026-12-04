"""Target-aligned evidence from the student's own past interactions."""
from enum import IntEnum

import numpy as np
import pandas as pd


class HistoryType(IntEnum):
    NO_HISTORY = 0
    IMMEDIATE_REPEAT = 1
    SPACED_REPEAT = 2
    REPEAT_OUTSIDE_CHUNK = 3
    NEW_RELATED = 4
    NEW_RELATED_OUTSIDE_CHUNK = 5
    NEW_CONCEPT = 6


HISTORY_LABELS = tuple(kind.name.lower() for kind in HistoryType)


def load_question_concepts(path, num_questions, num_concepts):
    """Return each zero-based question's static tags, independent of its response."""
    incidence = pd.read_csv(path, header=None, dtype=np.float32).to_numpy()
    if not np.isfinite(incidence).all() or (incidence < 0).any():
        raise ValueError(f'{path}: question–concept memberships must be finite and non-negative')
    tags = incidence > 0
    if tags.shape == (2 * num_questions, 2 * num_concepts):
        # A custom signed H may differ between polarities. Union across both
        # row and column polarities before observing any student's answer.
        tags = tags.reshape(2, num_questions, 2, num_concepts).any(axis=(0, 2))
    elif tags.shape != (num_questions, num_concepts):
        raise ValueError(f'{path}: expected {(num_questions, num_concepts)} or '
                         f'{(2 * num_questions, 2 * num_concepts)}, got {tags.shape}')
    return [np.flatnonzero(row).tolist() for row in tags]


def iter_target_history(questions, answers, question_concepts, max_step):
    """Annotate a student's 1-based question sequence before shuffling its chunks.

    Each position describes that target *before* its response. Identity history
    spans chunks; observed evidence and its zero-based position are chunk-local.
    Chunk starts and padding have no scored target and carry no evidence.
    """
    last_question, last_concept = {}, {}
    prev_question = -1
    prev_fail_streak = 0
    for start in range(0, len(questions), max_step):
        history_type = np.zeros(max_step, dtype=np.int8)
        previous_correct = np.full(max_step, -1, dtype=np.int8)
        evidence_step = np.full(max_step, -1, dtype=np.int32)
        consec_fails = np.zeros(max_step, dtype=np.int32)
        for step, question in enumerate(questions[start:start + max_step]):
            pos = start + step
            concepts = question_concepts[question - 1]
            if step:
                same = last_question.get(question, -1)
                if same >= 0:
                    evidence = same
                    if same < start:
                        kind = HistoryType.REPEAT_OUTSIDE_CHUNK
                    elif same == pos - 1:
                        kind = HistoryType.IMMEDIATE_REPEAT
                    else:
                        kind = HistoryType.SPACED_REPEAT
                else:
                    # A student's first attempt on this question: any prior
                    # encounter with a shared tag necessarily came from another item.
                    evidence = max((last_concept.get(tag, -1) for tag in concepts), default=-1)
                    if evidence >= start:
                        kind = HistoryType.NEW_RELATED
                    elif evidence >= 0:
                        kind = HistoryType.NEW_RELATED_OUTSIDE_CHUNK
                    else:
                        kind = HistoryType.NEW_CONCEPT
                history_type[step] = kind
                if question == prev_question:
                    consec_fails[step] = prev_fail_streak
                if evidence >= start:
                    evidence_step[step] = evidence - start
                    previous_correct[step] = answers[evidence]
            ans = answers[pos]
            if question == prev_question:
                prev_fail_streak = (prev_fail_streak + 1) if ans == 0 else 0
            else:
                prev_question = question
                prev_fail_streak = 1 if ans == 0 else 0
            last_question[question] = pos
            for tag in concepts:
                last_concept[tag] = pos
        yield {'history_type': history_type, 'previous_correct': previous_correct,
               'evidence_step': evidence_step, 'consec_fails': consec_fails}
