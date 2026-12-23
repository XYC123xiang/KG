# -*- coding: utf-8 -*-
"""
方案B 配对统计检验（baseline vs planb，多种子）
================================================
复用 KG4 stats_compare.py 的官方方法：
  1) 配对患者级 bootstrap（1000 次）→ 指标差值 95% 百分位置信区间；
  2) 配对置换检验（1000 次，逐患者交换两方案预测）→ 双侧 p 值；
  3) 每个数据集内对 5 个指标做 Holm-Bonferroni 校正。

用法: python stats_compare.py --A baseline --B planb --resamples 1000
输入: results/<A>/{DS}_seed{s}.npz, results/<B>/{DS}_seed{s}.npz
输出: results/stats_{A}_vs_{B}.csv, results/stats_{A}_vs_{B}_per_seed.csv
"""
import argparse
import os
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

RESULTS = r'D:\作业\KG大作业\results'
DATASETS = ('ADNI', 'AIBL', 'NACC', 'PPMI')
METRICS = ('Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC')


def metric(y, pred, prob, name):
    if name == 'Accuracy':
        return accuracy_score(y, pred)
    if name == 'Precision':
        return precision_score(y, pred, average='macro', zero_division=0)
    if name == 'Recall':
        return recall_score(y, pred, average='macro', zero_division=0)
    if name == 'F1-Score':
        return f1_score(y, pred, average='macro', zero_division=0)
    return roc_auc_score(y, prob, multi_class='ovr', average='macro')


def paired_test(y, pred_a, prob_a, pred_b, prob_b, metric_name, resamples=1000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y)
    point = metric(y, pred_a, prob_a, metric_name) - metric(y, pred_b, prob_b, metric_name)
    boot = np.empty(resamples)
    perm = np.empty(resamples)
    for r in range(resamples):
        idx = rng.integers(0, n, n)
        boot[r] = (metric(y[idx], pred_a[idx], prob_a[idx], metric_name)
                   - metric(y[idx], pred_b[idx], prob_b[idx], metric_name))
        swap = rng.random(n) < 0.5
        pa, pb = pred_a.copy(), pred_b.copy()
        qa, qb = prob_a.copy(), prob_b.copy()
        pa[swap], pb[swap] = pred_b[swap], pred_a[swap]
        qa[swap], qb[swap] = prob_b[swap], prob_a[swap]
        perm[r] = metric(y, pa, qa, metric_name) - metric(y, pb, qb, metric_name)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = (np.sum(np.abs(perm) >= abs(point)) + 1) / (resamples + 1)
    return point, lo, hi, p


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * pvals[i]
        running = max(running, val)
        adj[i] = min(1.0, running)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--A', default='planb')
    ap.add_argument('--B', default='baseline')
    ap.add_argument('--resamples', type=int, default=1000)
    args = ap.parse_args()

    seeds = [42, 43, 44, 45, 46]
    rows = []
    for ds in DATASETS:
        for seed in seeds:
            fa = os.path.join(RESULTS, args.A, f'{ds}_seed{seed}.npz')
            fb = os.path.join(RESULTS, args.B, f'{ds}_seed{seed}.npz')
            if not (os.path.exists(fa) and os.path.exists(fb)):
                continue
            a, b = np.load(fa), np.load(fb)
            assert np.array_equal(a['labels'], b['labels']), f'配对样本不一致: {ds} s{seed}'
            for m in METRICS:
                d, lo, hi, p = paired_test(a['labels'], a['preds'], a['probs'],
                                           b['preds'], b['probs'], m, args.resamples, seed=seed)
                rows.append({'Dataset': ds, 'Seed': seed, 'Metric': m,
                             f'{args.A}': metric(a['labels'], a['preds'], a['probs'], m),
                             f'{args.B}': metric(b['labels'], b['preds'], b['probs'], m),
                             'Diff': d, 'CI_low': lo, 'CI_high': hi, 'p_value': p})

    df = pd.DataFrame(rows)
    agg = df.groupby(['Dataset', 'Metric']).agg(
        **{f'{args.A}': (f'{args.A}', 'mean'), f'{args.B}': (f'{args.B}', 'mean'),
           'Diff': ('Diff', 'mean'), 'CI_low': ('CI_low', 'mean'), 'CI_high': ('CI_high', 'mean'),
           'p_value': ('p_value', 'mean'), 'n_seeds': ('Seed', 'nunique')}).reset_index()
    agg['p_holm'] = np.nan
    for ds in DATASETS:
        mask = agg['Dataset'] == ds
        agg.loc[mask, 'p_holm'] = holm(agg.loc[mask, 'p_value'].to_numpy())
    agg = agg.round(4)
    agg.to_csv(os.path.join(RESULTS, f'stats_{args.A}_vs_{args.B}.csv'), index=False, encoding='utf-8-sig')
    df.round(4).to_csv(os.path.join(RESULTS, f'stats_{args.A}_vs_{args.B}_per_seed.csv'),
                       index=False, encoding='utf-8-sig')
    print(f'=== 配对检验（差值 = {args.A} - {args.B}，CI 为患者级 bootstrap 95%）===')
    print(agg.to_string(index=False))
    print(f'\n已保存: stats_{args.A}_vs_{args.B}.csv')


if __name__ == '__main__':
    main()
