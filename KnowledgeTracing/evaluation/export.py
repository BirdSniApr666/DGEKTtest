# -*- coding: utf-8 -*-
"""Export aligned next-question probabilities. Step 1 predicts the chunk's second answer."""
from __future__ import annotations

import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss, roc_auc_score

from KnowledgeTracing.Constant import Constants as C
from KnowledgeTracing.data.split import iter_chunks
from KnowledgeTracing.data.target_history import (
    FAIL_STREAK_BUCKET_LABELS, HISTORY_LABELS, bucketize_consec_fails,
)
from KnowledgeTracing.evaluation import eval as kt_eval
from KnowledgeTracing.evaluation import pipeline

COLUMNS = ['split', 'sample_idx', 'block_id', 'chunk_id', 'step',
           'question_id', 'concept_id', 'y_true',
           'prob_cahg', 'prob_dtg', 'prob_ens', 'prob_mean', 'y_pred']

logger = pipeline.logger


def _load_model(device: torch.device, ckpt: str):
    model = pipeline.build_model(device)
    model, _, _ = pipeline.load_checkpoint(ckpt, model)
    model.eval()
    return model


def _summarize_history(frame):
    """Report calibration and ranking for each disjoint scenario and evidence outcome."""
    rows = []

    def add_group(label, previous, group):
        y, p = group['y_true'], group['prob_mean']
        positives = int(y.sum())
        rows.append({
            'history_type': label, 'previous_correct': previous, 'n': len(y),
            'n_positive': positives, 'n_negative': len(y) - positives,
            'actual_correct_rate': y.mean(), 'mean_predicted_probability': p.mean(),
            'auc': roc_auc_score(y, p) if 0 < positives < len(y) else np.nan,
            'acc': (group['y_pred'] == y).mean(),
            'log_loss': log_loss(y, p.to_numpy(dtype=np.float64), labels=[0, 1]) if len(y) else np.nan,
        })

    add_group('overall', None, frame)
    for label in HISTORY_LABELS[1:]:
        group = frame.loc[frame['history_type'] == label]
        add_group(label, None, group)
        if group['previous_correct'].notna().any():
            for previous in (0, 1):
                add_group(label, previous, group.loc[group['previous_correct'] == previous])
    summary = pd.DataFrame(rows)
    summary['previous_correct'] = summary['previous_correct'].astype('Int64')
    return summary


def _metric_row(name, group):
    y, p = group['y_true'], group['prob_mean']
    n = len(y)
    positives = int(y.sum()) if n else 0
    actual_rate = float(y.mean()) if n else np.nan
    pred_mean = float(p.mean()) if n else np.nan
    return {
        'metric_group': name,
        'n': n,
        'n_positive': positives,
        'n_negative': n - positives,
        'actual_correct_rate': actual_rate,
        'mean_predicted_probability': pred_mean,
        'calibration_error': (pred_mean - actual_rate) if n else np.nan,
        'auc': roc_auc_score(y, p) if 0 < positives < n else np.nan,
        'acc': float((group['y_pred'] == y).mean()) if n else np.nan,
        'log_loss': log_loss(y, p.to_numpy(dtype=np.float64), labels=[0, 1]) if n else np.nan,
    }


def _summarize_paper_metrics(frame):
    """Aggregate paper-level metrics: overall, NAUC (MHAKT), RPT (GRKT), and repeat/context views."""
    new_types = {'new_related', 'new_related_outside_chunk', 'new_concept'}
    repeat_types = {'immediate_repeat', 'spaced_repeat', 'repeat_outside_chunk'}
    outside_types = {'repeat_outside_chunk', 'new_related_outside_chunk'}
    slices = [
        ('overall', frame),
        ('NAUC', frame.loc[frame['history_type'].isin(new_types)]),
        ('RPT_immediate_repeat', frame.loc[frame['history_type'] == 'immediate_repeat']),
        ('any_repeat', frame.loc[frame['history_type'].isin(repeat_types)]),
        ('spaced_repeat', frame.loc[frame['history_type'] == 'spaced_repeat']),
        ('outside_chunk', frame.loc[frame['history_type'].isin(outside_types)]),
    ]
    return pd.DataFrame([_metric_row(name, group) for name, group in slices])


def _summarize_fail_streaks(frame):
    """Stratify immediate retries by causal consecutive prior failure count (1..5, 6+)."""
    retries = frame.loc[(frame['history_type'] == 'immediate_repeat') & (frame['consec_fails'] >= 1)]
    rows = []
    for k in range(1, 6):
        row = _metric_row(str(k), retries.loc[retries['consec_fails'] == k])
        row['consec_fails_bucket'] = row.pop('metric_group')
        rows.append(row)
    row_6p = _metric_row('6+', retries.loc[retries['consec_fails'] >= 6])
    row_6p['consec_fails_bucket'] = row_6p.pop('metric_group')
    rows.append(row_6p)
    cols = ['consec_fails_bucket', 'n', 'n_positive', 'n_negative',
            'actual_correct_rate', 'mean_predicted_probability', 'calibration_error',
            'auc', 'acc', 'log_loss']
    return pd.DataFrame(rows, columns=cols)


def _summarize_fail_streaks_fine(frame):
    """Fine consecutive-failure stratification (0..7, 8-10, 11-15, 16+) plus 6+ and 12+ rollups."""
    cf = frame['consec_fails'].to_numpy(dtype=np.int64)
    bucket_ids = bucketize_consec_fails(cf)
    rows = []
    for bid, label in enumerate(FAIL_STREAK_BUCKET_LABELS):
        row = _metric_row(label, frame.loc[bucket_ids == bid])
        row['consec_fails_bucket'] = row.pop('metric_group')
        rows.append(row)
    for label, mask in (('6+_all', cf >= 6), ('12+_memo', cf >= 12)):
        row = _metric_row(label, frame.loc[mask])
        row['consec_fails_bucket'] = row.pop('metric_group')
        rows.append(row)
    cols = ['consec_fails_bucket', 'n', 'n_positive', 'n_negative',
            'actual_correct_rate', 'mean_predicted_probability', 'calibration_error',
            'auc', 'acc', 'log_loss']
    return pd.DataFrame(rows, columns=cols)


def _summarize_outside_visibility(frame, warmup_steps):
    """Stratify outside-chunk targets by whether prior evidence lies inside the warmup prefix."""
    gap = frame['evidence_global_gap'].to_numpy(dtype=np.int64)
    step = frame['step'].to_numpy(dtype=np.int64)
    visible = (gap >= 0) & (gap <= step + int(warmup_steps))
    ht = frame['history_type'].to_numpy()
    slices = [
        ('repeat_outside_visible', (ht == 'repeat_outside_chunk') & visible),
        ('repeat_outside_invisible', (ht == 'repeat_outside_chunk') & (~visible)),
        ('new_related_outside_visible', (ht == 'new_related_outside_chunk') & visible),
        ('new_related_outside_invisible', (ht == 'new_related_outside_chunk') & (~visible)),
        ('outside_chunk_visible', np.isin(ht, ['repeat_outside_chunk', 'new_related_outside_chunk']) & visible),
        ('outside_chunk_invisible', np.isin(ht, ['repeat_outside_chunk', 'new_related_outside_chunk']) & (~visible)),
    ]
    return pd.DataFrame([_metric_row(name, frame.loc[mask]) for name, mask in slices])


def export_split(model, loader, loss_func, device, data_path: str,
                 out_path: str, split_name: str) -> Dict:
    """在单个 split 上导出逐时间步预测。"""
    if not isinstance(loader.sampler, torch.utils.data.SequentialSampler):
        raise ValueError('Prediction export requires a sequential loader to align CSV rows')
    auc, acc, details = kt_eval.test_epoch(model, loader, loss_func, device, collect=True)

    chunks = list(iter_chunks(data_path, C.MAX_STEP))
    if len(chunks) != len(loader.dataset):
        raise AssertionError(
            f'chunk 数不一致：iter_chunks={len(chunks)} vs dataset={len(loader.dataset)} '
            f'(path={data_path})')

    seen = {item['sample_idx'] for item in details}
    if seen != set(range(len(chunks))):
        raise AssertionError('导出的样本索引未完整覆盖数据集，预测对齐已失效')

    blocks, chunk_ids, steps, sample_ids = [], [], [], []
    qids, cids, ys = [], [], []
    pcs, pts, pes, mean_probs = [], [], [], []
    history_chunks = []
    first_sample = loader.dataset[0]
    has_history = isinstance(first_sample, dict) and 'history_type' in first_sample
    has_consec_fails = has_history and 'consec_fails' in first_sample
    has_global_gap = has_history and 'evidence_global_gap' in first_sample
    padded_chunks = 0

    for item in details:
        idx = item['sample_idx']
        length = int(item['valid_len'])
        chunk = chunks[idx]

        step_idx = item['steps'].numpy()
        answers = np.asarray(chunk['answers'], dtype=np.int64)
        expected_steps = np.flatnonzero((answers[:-1] >= 0) & (answers[1:] >= 0)) + 1
        if not np.array_equal(step_idx, expected_steps):
            raise AssertionError(f'Sample {idx}: predicted steps disagree with source CSV')
        if not length:
            padded_chunks += 1
            continue
        q = np.asarray(chunk['questions'], dtype=np.int64)[step_idx]
        c = np.asarray(chunk['concepts'], dtype=np.int64)[step_idx]
        y = answers[step_idx]
        if not np.array_equal(item['a'].numpy(), y) or (q <= 0).any():
            raise AssertionError(f'Sample {idx}: targets disagree with source CSV')
        n = length
        blocks.extend([chunk['block_id']] * n)
        chunk_ids.extend([chunk['chunk_id']] * n)
        steps.extend(step_idx.tolist())
        sample_ids.extend([idx] * n)
        qids.append(q)
        cids.append(c)
        ys.append(y)
        pcs.append(item['pc'].numpy())
        pts.append(item['pt'].numpy())
        pes.append(item['penm'].numpy())
        mean_probs.append(item['p_mean'].numpy())
        if has_history:
            sample = loader.dataset[idx]
            keys = ('history_type', 'previous_correct', 'evidence_step')
            if has_consec_fails:
                keys = keys + ('consec_fails',)
            if has_global_gap:
                keys = keys + ('evidence_global_gap',)
            history_chunks.append(np.column_stack([sample[key][step_idx] for key in keys]))

    if not qids:
        raise AssertionError(f'{split_name} 没有可导出的有效时间步')

    prob_c = np.concatenate(pcs)
    prob_t = np.concatenate(pts)
    prob_e = np.concatenate(pes)
    y_true = np.concatenate(ys)

    prob_mean = np.concatenate(mean_probs)
    frame = pd.DataFrame({
        'split': split_name,
        'sample_idx': sample_ids,
        'block_id': blocks,
        'chunk_id': chunk_ids,
        'step': steps,
        'question_id': np.concatenate(qids),
        'concept_id': np.concatenate(cids),
        'y_true': y_true,
        'prob_cahg': prob_c,
        'prob_dtg': prob_t,
        'prob_ens': prob_e,
        'prob_mean': prob_mean,
        'y_pred': np.rint(prob_mean).astype(np.int64),
    }, columns=COLUMNS)

    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    if has_history:
        cols = np.concatenate(history_chunks).T
        scenario, previous, evidence = cols[:3]
        frame['history_type'] = np.asarray(HISTORY_LABELS)[scenario]
        for column, values in [('previous_correct', previous), ('evidence_step', evidence)]:
            series = pd.Series(values, dtype='Int64')
            frame[column] = series.mask(series < 0)
        frame['evidence_gap'] = frame['step'] - frame['evidence_step']
        col_cursor = 3
        if has_consec_fails:
            frame['consec_fails'] = cols[col_cursor].astype(np.int64)
            col_cursor += 1
        if has_global_gap:
            frame['evidence_global_gap'] = cols[col_cursor].astype(np.int64)
    frame.to_csv(out_path, index=False)

    summary = {'split': split_name, 'csv': os.path.abspath(out_path),
               'rows': int(len(frame)), 'auc': float(auc), 'acc': float(acc),
               'excluded_padding_chunks': padded_chunks}
    if has_history:
        groups_path = os.path.join(out_dir, f'history_groups_{split_name}.csv')
        _summarize_history(frame).to_csv(groups_path, index=False)
        summary['history_groups_csv'] = groups_path
        paper_path = os.path.join(out_dir, f'paper_metrics_{split_name}.csv')
        _summarize_paper_metrics(frame).to_csv(paper_path, index=False)
        summary['paper_metrics_csv'] = paper_path
        if has_consec_fails:
            streak_path = os.path.join(out_dir, f'fail_streak_{split_name}.csv')
            _summarize_fail_streaks(frame).to_csv(streak_path, index=False)
            summary['fail_streak_csv'] = streak_path
            streak_fine_path = os.path.join(out_dir, f'fail_streak_fine_{split_name}.csv')
            _summarize_fail_streaks_fine(frame).to_csv(streak_fine_path, index=False)
            summary['fail_streak_fine_csv'] = streak_fine_path
        if has_global_gap:
            vis_path = os.path.join(out_dir, f'outside_chunk_visibility_{split_name}.csv')
            _summarize_outside_visibility(frame, getattr(model, 'warmup_steps', C.WARMUP_STEPS)).to_csv(
                vis_path, index=False,
            )
            summary['outside_chunk_visibility_csv'] = vis_path
    logger.info('导出 %s: %s', split_name, summary)
    print(f'[export] {split_name}: {len(frame)} rows -> {out_path} (auc={auc:.6f})')
    return summary


def export_all(train_loader, valid_loader, test_loader, device,
               ckpt: Optional[str] = None, out_dir: Optional[str] = None) -> List[Dict]:
    """导出提供的 split；仅导出验证集时传入 test_loader=None。"""
    out_dir = out_dir or C.OUT_DIR
    ckpt = ckpt or os.path.join(C.CKPT_DIR, 'best.pt')
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f'找不到模型权重: {ckpt}。请通过 --ckpt 指定该配置的已有权重，或用 --stage train 生成。')

    model = _load_model(device, ckpt)
    loss_func = kt_eval.lossFunc(C.HIDDEN, C.MAX_STEP, device)

    results = []
    if valid_loader is not None:
        results.append(export_split(model, valid_loader, loss_func, device,
                                    C.VALID_PATH,
                                    os.path.join(out_dir, 'predictions_valid.csv'),
                                    'valid'))
    if test_loader is not None:
        results.append(export_split(model, test_loader, loss_func, device,
                                    C.TEST_PATH, os.path.join(out_dir, 'predictions_test.csv'),
                                    'test'))
    return results
