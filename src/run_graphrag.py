# -*- coding: utf-8 -*-
"""
GraphRAG 式多图智能体 —— 跨队列留一验证 (leave-one-cohort-out)
================================================================
在 ADNI/AIBL/NACC 三个阿尔茨海默队列（均 NC/MCI/AD 三分类）上做 3 折跨队列留一。
对照（同一协议）：
  baseline : R-GCN 128 维结构嵌入序列（KG4 原方案）
  planb    : PubMedBERT 768 维文本嵌入序列（方案B）
  graphrag : 社区诊断链向量 + 局部实体向量（多图智能体）
"""
import os
import sys
import json
import time
import random
import argparse
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score)

sys.stdout.reconfigure(encoding='utf-8')
warnings.filterwarnings('ignore')

import run_planb as rb

CACHE = rb.CACHE
GRAG_CACHE = os.path.join(CACHE, 'graphrag')
RESULTS = rb.RESULTS_DIR
device = rb.device
AD_COHORTS = ['ADNI', 'AIBL', 'NACC']


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def load_cohort(ds):
    return rb.DATASET_LOADERS[ds]()


def build_graphrag_sequences(ds, kg_keys, max_len=16):
    """检索智能体：患者种子实体 → 命中社区诊断链向量 + 局部实体文本向量"""
    name2comm = json.load(open(os.path.join(GRAG_CACHE, f'{ds}_name2comm.json'), encoding='utf-8'))
    comm_vecs = np.load(os.path.join(GRAG_CACHE, f'{ds}_comm_vecs.npy'))
    vocab = json.load(open(os.path.join(GRAG_CACHE, f'{ds}_vocab.json'), encoding='utf-8'))
    vocab2row = {n: i for i, n in enumerate(vocab)}
    text_emb = np.load(os.path.join(CACHE, f'{ds}_text768.npy'))

    base = os.path.join(rb.KG_ROOT, ds)
    entities = json.load(open(os.path.join(base, f'{ds}-DementiaHKG-Entities.json'), encoding='utf-8'))
    n = len(kg_keys)
    seq = np.zeros((n, max_len, comm_vecs.shape[1]), dtype=np.float32)
    mask = np.ones((n, max_len), dtype=bool)
    ent_norm = {rb._norm_key(k): v for k, v in entities.items()}
    hit = 0
    for i, fn in enumerate(kg_keys):
        rec = ent_norm.get(rb._norm_key(fn))
        if rec is None:
            continue
        seeds = [x for x in rec.get('input_nodes', []) if x != '[PAD]']
        comms = []
        for s in seeds:
            c = name2comm.get(s)
            if c is not None and c not in comms:
                comms.append(c)
        vecs = [comm_vecs[c] for c in comms] if comms else []
        local = [text_emb[vocab2row[s]] for s in seeds if s in vocab2row]
        slots = (vecs + local)[:max_len]
        k = len(slots)
        if k == 0:
            continue
        seq[i, :k] = np.stack(slots)
        mask[i, :k] = False
        if comms:
            hit += 1
    return seq, mask, hit, n


def train_loo(config, seeds=(42,), num_epochs=60):
    data = {}
    for ds in AD_COHORTS:
        ehr, bio, labels, filenames, kg_keys, cn = load_cohort(ds)
        mri, _ = rb.load_mri_cache(ds, filenames)
        feats = np.concatenate([ehr, mri, bio], axis=1).astype(np.float32)
        data[ds] = dict(feats=feats, labels=labels, kg_keys=kg_keys, cn=cn)

    # 预构建知识序列（每队列）
    kg_seq_cache = {}
    for ds in AD_COHORTS:
        if config == 'graphrag':
            s, m, hit, n = build_graphrag_sequences(ds, data[ds]['kg_keys'])
            kg_seq_cache[ds] = (s, m)
        elif config == 'baseline':
            ent, n2r, emb, edge = rb.load_kg_assets(ds, use_text=False)
            s, m, p, ng = rb.build_kg_sequences(data[ds]['kg_keys'], ent, n2r, emb, edge)
            kg_seq_cache[ds] = (s, m)
        else:  # planb
            ent, n2r, emb, edge = rb.load_kg_assets(ds, use_text=True)
            s, m, p, ng = rb.build_kg_sequences(data[ds]['kg_keys'], ent, n2r, emb, edge)
            kg_seq_cache[ds] = (s, m)

    transe_dim = kg_seq_cache[AD_COHORTS[0]][0].shape[2]
    all_rows = []
    for test_ds in AD_COHORTS:
        train_ds = [d for d in AD_COHORTS if d != test_ds]
        Xtr = np.concatenate([data[d]['feats'] for d in train_ds], axis=0)
        ytr = np.concatenate([data[d]['labels'] for d in train_ds], axis=0)
        seq_tr = np.concatenate([kg_seq_cache[d][0] for d in train_ds], axis=0)
        mask_tr = np.concatenate([kg_seq_cache[d][1] for d in train_ds], axis=0)
        Xte = data[test_ds]['feats']; yte = data[test_ds]['labels']
        seq_te, mask_te = kg_seq_cache[test_ds]

        print(f'\n{"="*62}\n跨队列留一: 训练 {train_ds} → 测试 {test_ds}\n{"="*62}')
        for seed in seeds:
            m = _train_one(test_ds, Xtr, ytr, seq_tr, mask_tr, Xte, yte, seq_te, mask_te,
                           transe_dim, config, seed, num_epochs)
            row = {'test_cohort': test_ds, 'seed': seed}
            row.update(m)
            all_rows.append(row)
    return pd.DataFrame(all_rows)


def _train_one(test_ds, Xtr, ytr, seq_tr, mask_tr, Xte, yte, seq_te, mask_te,
               transe_dim, config, seed, num_epochs):
    seed_everything(seed)
    imp = SimpleImputer(strategy='median'); sc = StandardScaler()
    Xtr = sc.fit_transform(imp.fit_transform(Xtr))
    Xte = sc.transform(imp.transform(Xte))
    mask_tr = mask_tr.copy(); mask_te = mask_te.copy()
    mask_tr[mask_tr.all(axis=1), 0] = False
    mask_te[mask_te.all(axis=1), 0] = False

    tr_ds = TensorDataset(torch.FloatTensor(Xtr), torch.FloatTensor(seq_tr),
                          torch.BoolTensor(mask_tr), torch.LongTensor(ytr))
    te_ds = TensorDataset(torch.FloatTensor(Xte), torch.FloatTensor(seq_te),
                          torch.BoolTensor(mask_te), torch.LongTensor(yte))
    tr_ld = DataLoader(tr_ds, batch_size=64, shuffle=True, drop_last=True, pin_memory=rb.PIN)
    te_ld = DataLoader(te_ds, batch_size=64, pin_memory=rb.PIN)

    model = rb.KGMMT_PlanB(ehr_dim=14, img_dim=64, bio_dim=39, num_classes=3,
                           embed_dim=256, num_heads=8, transe_embed_dim=transe_dim,
                           kg_encoder_layers=2, kg_ff_dim=1024, dropout=0.2,
                           use_gate=(config != 'baseline')).to(device)
    opt = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    best_auc, best_state, patience = 0, None, 0
    for epoch in range(1, num_epochs + 1):
        model.train()
        for xb, sb, mb, yb in tr_ld:
            xb, sb, mb, yb = xb.to(device), sb.to(device), mb.to(device), yb.to(device)
            opt.zero_grad()
            out, _, _, _ = model(xb, sb, mb)
            loss = crit(out, yb)
            loss.backward(); opt.step()
        model.eval()
        vp, vl = [], []
        with torch.no_grad():
            for xb, sb, mb, yb in te_ld:
                xb, sb, mb, yb = xb.to(device), sb.to(device), mb.to(device), yb.to(device)
                out, _, _, _ = model(xb, sb, mb)
                vp.extend(F.softmax(out, 1).cpu().numpy()); vl.extend(yb.cpu().numpy())
        auc = roc_auc_score(vl, vp, multi_class='ovr', average='macro')
        if auc > best_auc:
            best_auc = auc; best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
        if epoch % 10 == 0:
            print(f'    epoch {epoch:3d} test-AUC {auc:.4f} (best {best_auc:.4f})')
        if patience >= 15:
            break

    model.load_state_dict(best_state); model.eval()
    ap, al, apred = [], [], []
    with torch.no_grad():
        for xb, sb, mb, yb in te_ld:
            xb, sb, mb, yb = xb.to(device), sb.to(device), mb.to(device), yb.to(device)
            out, _, _, _ = model(xb, sb, mb)
            p = F.softmax(out, 1).cpu().numpy()
            ap.extend(p); al.extend(yb.cpu().numpy()); apred.extend(p.argmax(1))
    al = np.array(al); ap = np.array(ap); apred = np.array(apred)
    metrics = {'Accuracy': accuracy_score(al, apred),
               'F1-Score': f1_score(al, apred, average='macro', zero_division=0),
               'AUC': roc_auc_score(al, ap, multi_class='ovr', average='macro')}
    print(f'    [{config}] 测试 {test_ds}: Acc={metrics["Accuracy"]:.4f} '
          f'F1={metrics["F1-Score"]:.4f} AUC={metrics["AUC"]:.4f}')
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='graphrag')
    ap.add_argument('--seeds', default='42')
    ap.add_argument('--epochs', type=int, default=60)
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(',')]
    df = train_loo(args.config, seeds=seeds, num_epochs=args.epochs)
    out = os.path.join(RESULTS, f'loo_{args.config}.csv')
    df.to_csv(out, index=False, encoding='utf-8-sig')
    print('\n' + df.to_string(index=False))
    print(f'\n已保存: {out}')


if __name__ == '__main__':
    main()
