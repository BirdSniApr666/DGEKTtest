# -*- coding: utf-8 -*-
# @Time : 2022/4/28 19:18
# @Author : Yumo
# @File : Constant.py
# @Project: GOODKT
# @Comment :
"""全局配置。

与原版相比的改动：
1. 所有路径改为基于 ``__file__`` 的绝对路径，不再依赖 ``cwd``；
2. 新增 train/valid/test 三份数据路径（valid 来自 block 级切分）；
3. 新增 ``apply_overrides()``，供命令行入口覆盖 epoch / lr / batch size 等；
4. 删除原 ``set_seed`` 中把 ``CUDA_VISIBLE_DEVICES`` 设成 ``'0,2'`` 的无效逻辑。
"""
import sys
import math
from pathlib import Path

# /workspace  —— KnowledgeTracing/Constant/Constants.py 向上两级
ROOT_DIR = Path(__file__).resolve().parents[2]

datasets = {
    'assist2009' : 'assist2009',
    'assist2012' : 'assist2012',
    'assist2017' : 'assist2017',
    'assistednet': 'assistednet',
}

# question number of each dataset
numbers = {
    'assist2009' : 16891,
    'assist2012' : 37125,
    'assist2017' : 3162,
    'assistednet': 10795,
}

skill = {
    'assist2009' : 101,
    'assist2012' : 188,
    'assist2017' : 102,
    'assistednet': 1676,   # 188
}


DATASET = datasets['assist2017']
NUM_OF_QUESTIONS = numbers['assist2017']
NUM_OF_CONCEPTS = skill['assist2017']
H = '2017'

MAX_STEP = 50
BATCH_SIZE = 128
LR = 0.001
EPOCH = 20
EMB = 256
HIDDEN = 128  # sequence model's
kd_loss = 5.00E-06
LAYERS = 1
TRANSITION = 'static'
PERSONAL_ALPHA = 5.0
CAHG_MODES = ('original', 'difficulty', 'first_diff_concat')
CAHG = 'original'
CAHG_CLUSTERS = 3
DTG_MODES = ('original', 'disentangled')
DTG_MODE = 'original'
SEQ_DIFF = False
SEQ_DIFF_BRANCHES = ('both', 'cahg', 'dtg')
SEQ_DIFF_BRANCH = 'both'
HISTORY_MODES = ('none', 'route', 'shared', 'separate')
HISTORY_MODE = 'none'
FAIL_STREAK_MODES = ('none', 'bias', 'interact')
FAIL_STREAK_MODE = 'none'
FAIL_STREAK_DIM = 32
WARMUP_STEPS = 0
PATIENCE = 0
MAX_CLUSTERS = 2
SMOOTHING = 20

# ---------------------------------------------------------------------------
# 路径（绝对路径，任意 cwd 均可运行）
# ---------------------------------------------------------------------------
Dpath = str(ROOT_DIR / 'Dataset')

# 训练随机种子（可被 CLI 覆盖），与切分种子分开以便单独控制
SEED = 216
SPLIT_SEED = 216
DATASET_DIR = ROOT_DIR / 'Dataset' / DATASET
SPLIT_DIR = DATASET_DIR / f'split_seed{SPLIT_SEED}'

# block 级 90/10 切分后的训练集与独立验证集
TRAIN_PATH = str(SPLIT_DIR / 'train.csv')
VALID_PATH = str(SPLIT_DIR / 'valid.csv')
# 原始训练集（不切分时的退化选项，仅用于对齐论文/复现历史结果）
FULL_TRAIN_PATH = str(DATASET_DIR / f'{DATASET}_pid_train.csv')
# 原始测试集，全程留白，只在最后评估一次
TEST_PATH = str(DATASET_DIR / f'{DATASET}_pid_test.csv')
# 题目-概念关联矩阵
H_PATH = str(ROOT_DIR / 'Dataset' / 'H' / f'{H}.csv')

# 产物目录
CKPT_DIR = str(ROOT_DIR / 'KnowledgeTracing' / 'model' / 'checkpoints')
OUT_DIR = str(ROOT_DIR / 'outputs')
LOG_DIR = str(ROOT_DIR / 'KnowledgeTracing' / 'evaluation' / 'log')

# 仓库自带的参照权重（论文代码 epoch 10，AUC≈0.7745），重训时不得覆盖
REF_CKPT_PATH = str(ROOT_DIR / 'KnowledgeTracing' / 'model' / 'save2017model.pkl')


def apply_overrides(**kwargs):
    """覆盖模块级超参，供 CLI 调用。

    仅接受已存在的配置名，避免拼写错误被静默忽略。
    """
    module = sys.modules[__name__]
    applied = {}
    for key, value in kwargs.items():
        if value is None:
            continue
        if key not in module.__dict__:
            raise AttributeError(f'未知配置项: {key}')
        setattr(module, key, value)
        applied[key] = value
    return applied


def configure_experiment(dataset, transition, alpha, seed, cahg='original',
                         history_mode='none', warmup_steps=0, dtg_mode='original',
                         cahg_clusters=None, seq_diff=False, seq_diff_branch='both',
                         fail_streak_mode='none'):
    """Set all dataset paths together and isolate named experiment artifacts."""
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError('alpha must be finite and strictly positive')
    if transition not in ('static', 'personal'):
        raise ValueError(f'Unknown transition mode: {transition}')
    if cahg not in CAHG_MODES:
        raise ValueError(f'Unknown CAHG mode: {cahg}')
    clusters = CAHG_CLUSTERS if cahg_clusters is None else cahg_clusters
    if not isinstance(clusters, int) or isinstance(clusters, bool) or clusters < 1:
        raise ValueError('cahg_clusters must be a positive integer')
    if dtg_mode not in DTG_MODES:
        raise ValueError(f'Unknown DTG mode: {dtg_mode}')
    if transition == 'personal' and dtg_mode != 'original':
        raise ValueError('Disentangled DTG does not support --transition personal')
    if not isinstance(seq_diff, bool):
        raise ValueError('seq_diff must be a boolean')
    if seq_diff_branch not in SEQ_DIFF_BRANCHES:
        raise ValueError(f'Unknown seq_diff_branch: {seq_diff_branch}')
    if not seq_diff and seq_diff_branch != 'both':
        raise ValueError('seq_diff_branch requires seq_diff=True')
    if history_mode not in HISTORY_MODES:
        raise ValueError(f'Unknown target history mode: {history_mode}')
    if fail_streak_mode not in FAIL_STREAK_MODES:
        raise ValueError(f'Unknown fail_streak_mode: {fail_streak_mode}')
    if not isinstance(warmup_steps, int) or isinstance(warmup_steps, bool) or warmup_steps < 0:
        raise ValueError('warmup_steps must be a non-negative integer')
    year = {'assist2009': '2009', 'assist2017': '2017', 'assistednet': 'ednet'}[dataset]
    data_dir = ROOT_DIR / 'Dataset' / dataset
    split_dir = data_dir / f'split_seed{SPLIT_SEED}'
    variant = 'static' if transition == 'static' else f'personal_alpha{alpha}'
    if cahg == 'difficulty':
        variant += f'_cahg_difficulty_k{MAX_CLUSTERS}_m{SMOOTHING}'
    elif cahg == 'first_diff_concat':
        variant += f'_cahg_first_diff_concat_k{clusters}_m{SMOOTHING}'
    if dtg_mode != 'original':
        variant += f'_dtg_{dtg_mode}'
    if seq_diff:
        variant += '_seq_diff' if seq_diff_branch == 'both' else f'_seq_diff_{seq_diff_branch}'
    if warmup_steps > 0:
        variant += f'_warmup{warmup_steps}'
    if history_mode != 'none':
        variant += f'_history_{history_mode}'
    if fail_streak_mode != 'none':
        variant += f'_fstreak_{fail_streak_mode}'
    run_dir = Path(dataset) / variant / f'seed{seed}'
    apply_overrides(
        DATASET=dataset, DATASET_DIR=data_dir, SPLIT_DIR=split_dir,
        NUM_OF_QUESTIONS=numbers[dataset], NUM_OF_CONCEPTS=skill[dataset], H=year,
        H_PATH=str(ROOT_DIR / 'Dataset' / 'H' / f'{year}.csv'),
        FULL_TRAIN_PATH=str(data_dir / f'{dataset}_pid_train.csv'),
        TRAIN_PATH=str(split_dir / 'train.csv'), VALID_PATH=str(split_dir / 'valid.csv'),
        TEST_PATH=str(data_dir / f'{dataset}_pid_test.csv'),
        TRANSITION=transition, PERSONAL_ALPHA=alpha, CAHG=cahg,
        CAHG_CLUSTERS=clusters, DTG_MODE=dtg_mode, SEQ_DIFF=seq_diff,
        SEQ_DIFF_BRANCH=seq_diff_branch,
        HISTORY_MODE=history_mode, FAIL_STREAK_MODE=fail_streak_mode,
        WARMUP_STEPS=warmup_steps, SEED=seed,
        OUT_DIR=str(ROOT_DIR / 'outputs' / run_dir),
        CKPT_DIR=str(ROOT_DIR / 'KnowledgeTracing' / 'model' / 'checkpoints' / run_dir),
    )
