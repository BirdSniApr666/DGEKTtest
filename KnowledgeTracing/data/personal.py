"""Indexed DGEKT inputs and causal, student-specific transition counts."""
from collections import Counter, defaultdict

import numpy as np
import torch
from torch.utils.data import Dataset

from KnowledgeTracing.data.split import read_blocks
from KnowledgeTracing.data.target_history import iter_target_history


def _student_chunks(nodes, max_step, personal, warmup_steps=0):
    # These counts live for exactly one student, across all of their chunks.
    in_snapshots = out_snapshots = None
    if personal:
        incoming, outgoing = defaultdict(Counter), defaultdict(Counter)
        in_snapshots, out_snapshots = [], []
        previous = None
        for current in nodes:
            # The prediction at this position has already seen current.
            # Its outcome is used only to predict the following question.
            if previous is not None:
                outgoing[previous][current] += 1
                incoming[current][previous] += 1
            in_snapshots.append(tuple(incoming.get(current, {}).items()))
            out_snapshots.append(tuple(outgoing.get(current, {}).items()))
            previous = current

    total_len = max_step + warmup_steps
    for start in range(0, len(nodes), max_step):
        prefix_start = max(0, start - warmup_steps) if warmup_steps else start
        stop = min(start + max_step, len(nodes))
        observed = nodes[prefix_start:stop]
        chunk = np.full(total_len, -1, dtype=np.int64)
        chunk[:len(observed)] = observed
        sample = {'nodes': chunk}
        if warmup_steps:
            sample['warmup_len'] = np.int64(start - prefix_start)
        if personal:
            in_edges, out_edges = [], []
            for step, pos in enumerate(range(prefix_start, stop)):
                in_edges.extend((step, other, count) for other, count in in_snapshots[pos])
                out_edges.extend((step, other, count) for other, count in out_snapshots[pos])
            # Snapshot only nonzero neighbors of the current node at each step.
            # Storing numeric arrays avoids retaining counters or a dense graph.
            sample['in'] = np.asarray(in_edges, dtype=np.int32).reshape(-1, 3)
            sample['out'] = np.asarray(out_edges, dtype=np.int32).reshape(-1, 3)
        yield sample


class PersonalDataset(Dataset):
    """Build each student's causal prefixes before the DataLoader shuffles chunks.

    Node IDs are zero-based, with incorrect responses in the second half of
    the node table. A padding position has ID -1 and no incident edges.
    With personal=False this supplies the same indexed chunks without edges.
    """

    def __init__(self, path, max_step, num_questions, personal=True, *,
                 question_concepts=None, warmup_steps=0):
        if max_step < 1 or num_questions < 1:
            raise ValueError('max_step and num_questions must be positive')
        if not isinstance(warmup_steps, int) or isinstance(warmup_steps, bool) or warmup_steps < 0:
            raise ValueError('warmup_steps must be a non-negative integer')
        if question_concepts is not None and len(question_concepts) != num_questions:
            raise ValueError('Expected one list of concept tags per question')
        self.samples = []
        for block in read_blocks(path):
            questions, answers = block['questions'], block['answers']
            if len(questions) != block['seq_len'] or len(answers) != len(questions):
                raise ValueError(f"Incorrect sequence length in {path}, block {block['block_id']}")
            if any(q < 1 or q > num_questions for q in questions):
                raise ValueError(f"Question ID outside 1..{num_questions} in {path}, block {block['block_id']}")
            if any(a not in (0, 1) for a in answers):
                raise ValueError(f"Expected binary answers in {path}, block {block['block_id']}")
            nodes = [q - 1 + (1 - a) * num_questions for q, a in zip(questions, answers)]
            chunks = _student_chunks(nodes, max_step, personal, warmup_steps=warmup_steps)
            if question_concepts is None:
                self.samples.extend(chunks)
            else:
                history = iter_target_history(questions, answers, question_concepts, max_step)
                for sample, annotations in zip(chunks, history):
                    sample.update(annotations)
                    self.samples.append(sample)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def collate_personal(samples):
    """Return CPU tensors; row b * seq_len + t addresses a single prefix."""
    nodes = torch.from_numpy(np.stack([s['nodes'] for s in samples]))
    batch = {'nodes': nodes}
    if 'warmup_len' in samples[0]:
        batch['warmup_len'] = torch.tensor([int(s['warmup_len']) for s in samples], dtype=torch.long)
    if 'history_type' in samples[0]:
        for field in ('history_type', 'previous_correct', 'evidence_step', 'consec_fails'):
            if field in samples[0]:
                batch[field] = torch.from_numpy(np.stack([s[field] for s in samples])).long()
    if 'in' not in samples[0]:
        return batch

    for direction in ('in', 'out'):
        edges = [s[direction] for s in samples]
        combined = np.concatenate(edges)
        row_offsets = np.repeat(np.arange(len(samples)) * nodes.shape[1],
                                [len(edge_list) for edge_list in edges])
        batch[direction + '_rows'] = torch.from_numpy(combined[:, 0] + row_offsets).long()
        batch[direction + '_neighbors'] = torch.from_numpy(combined[:, 1].astype(np.int64))
        batch[direction + '_counts'] = torch.from_numpy(combined[:, 2].astype(np.float32))
    return batch
