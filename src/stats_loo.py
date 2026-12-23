# -*- coding: utf-8 -*-
"""
跨队列留一结果 + bootstrap 配对检验 + Holm 校正
graphrag vs baseline / planb vs baseline
"""
import sys, os
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import pandas as pd

RESULTS = r'D:\作业\KG大作业\results'
COHORTS = ['ADNI', 'AIBL', 'NACC']
METRICS = ['Accuracy', 'F1-Score', 'AUC']


def load(cfg):
    f = os.path.join(RESULTS, f'loo_{cfg}.csv')
    return pd.read_csv(f) if os.path.exists(f) else None


def paired_bootstrap(a, b, n_boot=10000, seed=0):
    """a, b 为配对样本（同 fold 同 seed）。返回 (mean_diff, ci_low, ci_high, p)"""
    a = np.asarray(a); b = np.asarray(b)
    n = len(a)
    d = a - b
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        boots.append(d[idx].mean())
    boots = np.array(boots)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # 精确符号置换（n<=15 时枚举全部 2^n 种符号组合）
    obs = np.abs(d.mean())
    if n <= 15:
        cnt = 0
        for mask in range(1 << n):
            sgn = np.array([1 if (mask >> i) & 1 else -1 for i in range(n)])
            if np.abs((d * sgn).mean()) >= obs:
                cnt += 1
        p = cnt / (1 << n)
    else:
        perm = []
        for _ in range(n_boot):
            sgn = rng.choice([-1, 1], size=n)
            perm.append((d * sgn).mean())
        perm = np.array(perm)
        p = (np.abs(perm) >= obs).mean()
    return d.mean(), lo, hi, p


def holm(ps):
    ps = np.asarray(ps)
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * ps[i]
        running = max(running, val)
        adj[i] = min(1.0, running)
    return adj


def main():
    base = load('baseline')
    planb = load('planb')
    grag = load('graphrag')
    if base is None:
        print('baseline 结果缺失'); return

    print('=== 跨队列留一 宏AUC 汇总 ===')
    for name, df in [('baseline', base), ('planb', planb), ('graphrag', grag)]:
        if df is None:
            continue
        print(f'--- {name} ---')
        for c in COHORTS:
            sub = df[df.test_cohort == c]
            print(f'  {c}: AUC {sub.AUC.mean():.4f} ± {sub.AUC.std():.4f} (n={len(sub)})')

    print('\n=== bootstrap 配对检验（10k 次重采样）===')
    rows = []
    for other_name, other in [('graphrag', grag), ('planb', planb)]:
        if other is None:
            continue
        print(f'--- {other_name} vs baseline ---')
        for c in COHORTS:
            bo = base[base.test_cohort == c].sort_values('seed')
            ot = other[other.test_cohort == c].sort_values('seed')
            if len(bo) != len(ot) or len(bo) < 3:
                print(f'  {c}: 样本不足 ({len(bo)})')
                continue
            for m in METRICS:
                d, lo, hi, p = paired_bootstrap(ot[m].values, bo[m].values)
                rows.append({'对比': other_name, '队列': c, '指标': m,
                             'Δ': d, 'CI_low': lo, 'CI_high': hi, 'p': p})
                if m == 'AUC':
                    print(f'  {c} AUC: Δ={d:+.4f} [{lo:+.4f},{hi:+.4f}] p={p:.4f}')

    df = pd.DataFrame(rows)
    # 对每个对比×队列的 AUC/Acc/F1 做 Holm
    for cmp in df['对比'].unique():
        for c in COHORTS:
            mask = (df['对比'] == cmp) & (df['队列'] == c)
            if mask.sum() == len(METRICS):
                ps = df.loc[mask, 'p'].values
                df.loc[mask, 'p_holm'] = holm(ps)
    df = df.round(4)
    df.to_csv(os.path.join(RESULTS, 'loo_stats.csv'), index=False, encoding='utf-8-sig')
    print('\n完整表已保存 loo_stats.csv')
    print(df[df['指标'] == 'AUC'].to_string(index=False))


if __name__ == '__main__':
    main()
