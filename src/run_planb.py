# -*- coding: utf-8 -*-
"""
方案B 主实验：Graph-LLM 文本化图编码 + 柔性对齐门控 + 因果感知约束
================================================================
重构 KG4 基线（Relational GCN 128 维结构嵌入），改用：
  (1) Graph-LLM 文本化图编码：PubMedBERT 对 PrimeKG 子图实体名称(+类型)编码 → 768 维语义嵌入；
  (2) 柔性对齐门控：每样本、每模态学习一个知识注入门控，避免"一刀切"硬约束；
  (3) 因果感知约束：以图边(疾病-症状/关联/PPI 等)为监督，重建实体间高阶关联结构。

配置(位开关):
  baseline  : text=0 gate=0 causal=0   (复现 KG4 的 R-GCN 基线)
  planb     : text=1 gate=1 causal=1   (完整方案 B)
  notext    : text=0 gate=1 causal=1   (消融: 去除文本化图编码)
  nogate    : text=1 gate=0 causal=1   (消融: 去除柔性门控)
  nocausal  : text=1 gate=1 causal=0   (消融: 去除因果约束)

运行:
  python run_planb.py --config planb --cohorts ADNI --seeds 42 --smoke
  python run_planb.py --config planb --cohorts ADNI,AIBL,NACC,PPMI --seeds 42
"""
import os
import sys
import json
import math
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
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score)

sys.stdout.reconfigure(encoding='utf-8')
warnings.filterwarnings('ignore')

# ========= 全局路径 =========
KG4 = r'D:\作业\KG4'
CLINICAL_ROOT = os.path.join(KG4, 'data', 'clinical')
KG_ROOT = os.path.join(KG4, 'data', 'KG_graph', 'DemRKGL')   # R-GCN 基线嵌入
MRI_CACHE = os.path.join(KG4, 'data', 'mri_cache')
CACHE = r'D:\作业\KG大作业\code\cache'                        # 文本编码缓存
RESULTS_DIR = r'D:\作业\KG大作业\results'
os.makedirs(RESULTS_DIR, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if device.type == 'cuda':
    torch.backends.cudnn.benchmark = True
PIN = device.type == 'cuda'

CONFIGS = {
    'baseline': dict(use_text=False, use_gate=False, use_causal=False, hybrid=False, use_aux=False),
    'planb':    dict(use_text=True,  use_gate=True,  use_causal=True,  hybrid=False, use_aux=False),
    'aux':      dict(use_text=True,  use_gate=True,  use_causal=True,  hybrid=False, use_aux=True),
    'hybrid':   dict(use_text=True,  use_gate=True,  use_causal=True,  hybrid=True,  use_aux=False),
    'notext':   dict(use_text=False, use_gate=True,  use_causal=True,  hybrid=False, use_aux=False),
    'nogate':   dict(use_text=True,  use_gate=False, use_causal=True,  hybrid=False, use_aux=False),
    'nocausal': dict(use_text=True,  use_gate=True,  use_causal=False, hybrid=False, use_aux=False),
}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================
# 临床数据加载（复刻 KG4 基线，保证可比）
# ============================================================
def load_adni_data():
    files = {'AD': 'AD.csv', 'MCI': 'mci.csv', 'NC': 'normal.csv'}
    replace_dict = {'female': '0', 'male': '1', 'whi': '0', 'blk': '1', '': '0', 'ind': '3', 'ans': '4'}
    dfs = []
    for label, path in files.items():
        df = pd.read_csv(os.path.join(CLINICAL_ROOT, 'ADNI', path))
        df['_label'] = {'AD': 2, 'MCI': 1, 'NC': 0}[label]
        df['_filename'] = df['filename'].astype(str)
        dfs.append(df)
    data = pd.concat(dfs, ignore_index=True)
    ehr_cols = [2, 3, 4, 5, 6, 57, 58, 59, 60, 61, 62, 63, 64, 65]
    bio_cols = [7, 20, 21, 22, 66, 67] + list(range(24, 57))

    def preprocess(data, cols):
        result = []
        for _, row in data.iterrows():
            row_vals = [row.iloc[c] if c < len(row) else np.nan for c in cols]
            row_vals = [replace_dict.get(str(v), v) for v in row_vals]
            numeric = []
            for v in row_vals:
                try:
                    val = float(v)
                    numeric.append(np.nan if math.isnan(val) else val)
                except (ValueError, TypeError):
                    numeric.append(np.nan)
            result.append(numeric)
        return np.array(result)

    ehr = preprocess(data, ehr_cols)
    bio = preprocess(data, bio_cols)
    return ehr, bio, data['_label'].values, data['_filename'].values, data['_filename'].values, ['NC', 'MCI', 'AD']


def load_aibl_data():
    files = {'NC': 'NC.csv', 'MCI': 'MCI.csv', 'AD': 'AD.csv'}
    dfs = []
    for label, fname in files.items():
        df = pd.read_csv(os.path.join(CLINICAL_ROOT, 'AIBL', fname))
        df['_label'] = {'NC': 0, 'MCI': 1, 'AD': 2}[label]
        df['_filename'] = df['filename'].astype(str)
        dfs.append(df)
    data = pd.concat(dfs, ignore_index=True)
    exclusion = {'NC', 'MCI', 'AD', 'DE', 'COG', 'PD', 'FTD', 'VD', 'DLB', 'PDD', 'ADD', 'OTHER'}
    ehr = data[['age', 'gender']].copy()
    ehr['gender'] = ehr['gender'].map({'female': 0, 'male': 1, 'F': 0, 'M': 1}).fillna(0)
    ehr = ehr.values.astype(float)
    ehr = np.pad(ehr, ((0, 0), (0, 12)), mode='constant', constant_values=0)
    bio_candidates = ['apoe', 'mmse', 'cdr', 'lm_imm', 'lm_del']
    bio_cols = [c for c in bio_candidates if c in data.columns and c not in exclusion]
    bio = data[bio_cols].apply(pd.to_numeric, errors='coerce').fillna(0).values
    bio = np.pad(bio, ((0, 0), (0, 39 - bio.shape[1])), mode='constant', constant_values=0)
    return ehr, bio, data['_label'].values, data['_filename'].values, data['_filename'].values, ['NC', 'MCI', 'AD']


def load_nacc_data():
    files = {'NACC_normal.csv': 0, 'NACC_mci.csv': 1, 'NACC_ad.csv': 2}
    dfs = []
    for fname, label in files.items():
        df = pd.read_csv(os.path.join(CLINICAL_ROOT, 'NACC', fname))
        df['_label'] = label
        df['_filename'] = df['filename'].astype(str)
        dfs.append(df)
    data = pd.concat(dfs, ignore_index=True)
    ehr_cols = ['age', 'gender', 'education', 'hispanic', 'race']
    ehr_available = [c for c in ehr_cols if c in data.columns]
    ehr = data[ehr_available].apply(pd.to_numeric, errors='coerce').fillna(0).values
    ehr = np.pad(ehr, ((0, 0), (0, 14 - ehr.shape[1])), mode='constant', constant_values=0)
    nac_exclusion = {'NC', 'MCI', 'AD', 'DE', 'COG', 'PD', 'FTD', 'VD', 'DLB', 'PDD', 'ADD', 'OTHER', 'ID'}
    bio_prefixes = ('apoe', 'mmse', 'moca', 'cdr', 'gds', 'npiq_', 'faq_', 'trail', 'lm_',
                    'animal', 'vege', 'digit', 'boston', 'Fwords', 'craft_', 'mint', 'number')
    bio_available = [c for c in data.columns
                     if any(str(c).startswith(p) for p in bio_prefixes) and c not in nac_exclusion][:39]
    if not bio_available:
        bio_available = [c for c in data.columns[8:-1] if data[c].dtype in ['float64', 'int64']][:10]
    bio = data[bio_available].apply(pd.to_numeric, errors='coerce').fillna(0).values
    bio = np.pad(bio, ((0, 0), (0, 39 - bio.shape[1])), mode='constant', constant_values=0)
    return ehr, bio, data['_label'].values, data['_filename'].values, data['_filename'].values, ['NC', 'MCI', 'AD']


def load_ppmi_data():
    files = {'control.csv': 0, 'prodromal.csv': 1, 'swedd.csv': 2, 'PD1.csv': 3}
    dfs = []
    for fname, label in files.items():
        df = pd.read_csv(os.path.join(CLINICAL_ROOT, 'PPMI', fname))
        df['_label'] = label
        if 'filename' in df.columns:
            df['_filename'] = df['filename'].astype(str)
        else:
            df['_filename'] = df.iloc[:, 1].astype(str)
        dfs.append(df)
    data = pd.concat(dfs, ignore_index=True)
    numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c not in ('_label', 'Subject', 'Image Data ID')]
    if 'Subject' in data.columns:
        data['_kgkey'] = data['Subject'].astype(str)
    else:
        data['_kgkey'] = data['_filename']
    if 'Sex' in data.columns:
        data['Sex'] = data['Sex'].map({'Female': 0, 'Male': 1, 'F': 0, 'M': 1})
    ehr_features = []
    for col in ['Age', 'Sex', 'age', 'gender']:
        if col in data.columns:
            ehr_features.append(col)
    for col in numeric_cols[:12 - len(ehr_features)]:
        if col not in ehr_features:
            ehr_features.append(col)
    if len(ehr_features) < 2:
        ehr_features = numeric_cols[:14]
    ehr = data[ehr_features[:14]].apply(pd.to_numeric, errors='coerce').fillna(0).values
    if ehr.shape[1] < 14:
        ehr = np.pad(ehr, ((0, 0), (0, 14 - ehr.shape[1])), mode='constant', constant_values=0)
    bio_candidates = [c for c in numeric_cols if c not in ehr_features][:39]
    bio = data[bio_candidates].apply(pd.to_numeric, errors='coerce').fillna(0).values if bio_candidates else data[numeric_cols[-39:]].apply(pd.to_numeric, errors='coerce').fillna(0).values
    if bio.shape[1] < 39:
        bio = np.pad(bio, ((0, 0), (0, 39 - bio.shape[1])), mode='constant', constant_values=0)
    return ehr, bio, data['_label'].values, data['_filename'].values, data['_kgkey'].values, ['Control', 'Prodromal', 'SWEDD', 'PD']


DATASET_LOADERS = {'ADNI': load_adni_data, 'AIBL': load_aibl_data,
                   'NACC': load_nacc_data, 'PPMI': load_ppmi_data}


def _norm_key(name):
    low = str(name).strip().lower()
    for suf in ('.nii.gz', '.nii', '.gz', '.dcm', '.mgz'):
        if low.endswith(suf):
            return str(name).strip()[:-len(suf)]
    return str(name).strip()


# ============================================================
# MRI 特征缓存加载（最小实现，不依赖 nibabel）
# ============================================================
def load_mri_cache(dataset, filenames, num_features=64):
    feats = np.load(os.path.join(MRI_CACHE, f'{dataset}_mri64.npy'))
    hit = np.load(os.path.join(MRI_CACHE, f'{dataset}_mri_hit.npy'))
    with open(os.path.join(MRI_CACHE, f'{dataset}_mri_files.json'), encoding='utf-8') as f:
        cached_names = json.load(f)
    if len(cached_names) == len(filenames) and all(str(a) == str(b) for a, b in zip(cached_names, filenames)):
        return feats, hit
    pos = {name: i for i, name in enumerate(cached_names)}
    out = np.zeros((len(filenames), num_features), dtype=np.float32)
    out_hit = np.zeros(len(filenames), dtype=bool)
    for i, fn in enumerate(filenames):
        j = pos.get(str(fn))
        if j is not None:
            out[i] = feats[j]
            out_hit[i] = hit[j]
    return out, out_hit


# ============================================================
# 知识图谱资产加载（R-GCN 基线 或 PubMedBERT 文本编码）
# ============================================================
def load_kg_assets(cohort, use_text, hybrid=False):
    base = os.path.join(KG_ROOT, cohort)
    with open(os.path.join(base, f'{cohort}-DementiaHKG-Entities.json'), encoding='utf-8') as f:
        entities = json.load(f)
    with open(os.path.join(base, f'{cohort}-DementiaHKG-Entity2ID.json'), encoding='utf-8') as f:
        e2id = json.load(f)
    if hybrid:
        # 文本语义(768) + 图结构(R-GCN 128) 双编码融合，二者按同一词表顺序对齐
        with open(os.path.join(CACHE, f'{cohort}_vocab.json'), encoding='utf-8') as f:
            vocab = json.load(f)
        text_emb = np.load(os.path.join(CACHE, f'{cohort}_text768.npy'))
        rgcn_emb = np.load(os.path.join(base, f'{cohort}-DementiaHKG-Embeddings.npy'))
        assert len(vocab) == len(e2id) and list(vocab) == list(e2id.keys()), '文本/结构词表未对齐'
        emb = np.concatenate([text_emb, rgcn_emb], axis=1).astype(np.float32)
        name2row = e2id
    elif use_text:
        with open(os.path.join(CACHE, f'{cohort}_vocab.json'), encoding='utf-8') as f:
            vocab = json.load(f)
        emb = np.load(os.path.join(CACHE, f'{cohort}_text768.npy'))
        name2row = {n: i for i, n in enumerate(vocab)}
    else:
        name2row = e2id
        emb = np.load(os.path.join(base, f'{cohort}-DementiaHKG-Embeddings.npy'))
    with open(os.path.join(CACHE, f'{cohort}_edges.json'), encoding='utf-8') as f:
        edges = json.load(f)
    edge_set = set()
    for h, rel, t in edges:
        edge_set.add((h, t))
        edge_set.add((t, h))
    return entities, name2row, emb, edge_set


def build_kg_sequences(kg_keys, entities, name2row, emb, edge_set,
                       max_len=35, max_pairs=32):
    n = len(kg_keys)
    D = emb.shape[1]
    seq = np.zeros((n, max_len, D), dtype=np.float32)
    mask = np.ones((n, max_len), dtype=bool)
    pos = np.full((n, max_pairs, 2), -1, dtype=np.int64)
    neg = np.full((n, max_pairs, 2), -1, dtype=np.int64)
    rng = np.random.default_rng(0)  # 数据准备固定种子，与模型种子无关
    ent_norm = {_norm_key(k): v for k, v in entities.items()}
    for i, fn in enumerate(kg_keys):
        rec = ent_norm.get(_norm_key(fn))
        if rec is None:
            continue
        nodes = [x for x in rec.get('input_nodes', []) if x != '[PAD]']
        slot_names, rows = [], []
        for node in nodes:
            r = name2row.get(node)
            if r is None:
                continue
            if len(rows) >= max_len:
                break
            slot_names.append(node)
            rows.append(r)
        k = len(rows)
        if k == 0:
            continue
        seq[i, :k] = emb[rows]
        mask[i, :k] = False
        pos_pairs = [(a, b) for a in range(k) for b in range(a + 1, k)
                     if (slot_names[a], slot_names[b]) in edge_set]
        if len(pos_pairs) > max_pairs:
            pos_pairs = rng.choice(pos_pairs, max_pairs, replace=False).tolist()
        for pi, (a, b) in enumerate(pos_pairs):
            pos[i, pi] = [a, b]
        pos_set = set(pos_pairs)
        nonedge = [(a, b) for a in range(k) for b in range(a + 1, k)
                   if (a, b) not in pos_set]
        if nonedge and len(pos_pairs) > 0:
            n_neg = min(len(pos_pairs), len(nonedge), max_pairs)
            chosen = rng.choice(nonedge, n_neg, replace=False).tolist()
            for pi, (a, b) in enumerate(chosen):
                neg[i, pi] = [a, b]
    return seq, mask, pos, neg


# ============================================================
# 模型：KGMultiModalTransformer (方案B 扩展版)
# ============================================================
class KGMMT_PlanB(nn.Module):
    def __init__(self, ehr_dim=14, img_dim=64, bio_dim=39, num_classes=3,
                 embed_dim=256, num_heads=8, transe_embed_dim=128,
                 kg_encoder_layers=2, kg_ff_dim=1024, dropout=0.2,
                 use_gate=True):
        super().__init__()
        self.ehr_dim, self.img_dim, self.bio_dim = ehr_dim, img_dim, bio_dim
        self.use_gate = use_gate

        self.ehr_encoder = nn.Sequential(
            nn.Linear(ehr_dim, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, embed_dim), nn.BatchNorm1d(embed_dim), nn.ReLU())
        self.img_encoder = nn.Sequential(
            nn.Linear(img_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, embed_dim), nn.BatchNorm1d(embed_dim), nn.ReLU())
        self.bio_encoder = nn.Sequential(
            nn.Linear(bio_dim, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, embed_dim), nn.BatchNorm1d(embed_dim), nn.ReLU())

        # Graph-LLM 知识编码器：输入投影(文本 768 / R-GCN 128 -> 256) + Transformer
        self.kg_input_proj = nn.Sequential(
            nn.Linear(transe_embed_dim, embed_dim), nn.LayerNorm(embed_dim),
            nn.ReLU(), nn.Dropout(dropout))
        kg_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=kg_ff_dim,
            dropout=dropout, batch_first=True)
        self.kg_encoder = nn.TransformerEncoder(kg_layer, num_layers=kg_encoder_layers)

        self.ehr_kg_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True, dropout=0.2)
        self.bio_kg_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True, dropout=0.2)
        self.img_kg_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True, dropout=0.2)
        self.norm_ehr_kg = nn.LayerNorm(embed_dim)
        self.norm_bio_kg = nn.LayerNorm(embed_dim)
        self.norm_img_kg = nn.LayerNorm(embed_dim)

        if use_gate:
            self.gate_ehr = nn.Sequential(nn.Linear(2 * embed_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, 1))
            self.gate_bio = nn.Sequential(nn.Linear(2 * embed_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, 1))
            self.gate_img = nn.Sequential(nn.Linear(2 * embed_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, 1))

        self.bio_q = nn.Linear(embed_dim, embed_dim); self.bio_k = nn.Linear(embed_dim, embed_dim); self.bio_v = nn.Linear(embed_dim, embed_dim)
        self.ehr_q = nn.Linear(embed_dim, embed_dim); self.ehr_k = nn.Linear(embed_dim, embed_dim); self.ehr_v = nn.Linear(embed_dim, embed_dim)
        self.img_q = nn.Linear(embed_dim, embed_dim)
        self.cross_attention = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True, dropout=0.2)
        self.norm_bio_ehr = nn.LayerNorm(embed_dim)
        self.norm_ehr_bio = nn.LayerNorm(embed_dim)
        self.norm_img = nn.LayerNorm(embed_dim)
        self.ab_proj = nn.Sequential(nn.Linear(2 * embed_dim, embed_dim), nn.ReLU(), nn.Dropout(0.2))
        self.fusion = nn.Sequential(
            nn.Linear(embed_dim * 2, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, num_classes))
        # 知识辅助头：用标签直接监督知识池化特征，强制知识通路学会自身判别信号
        self.kg_head = nn.Sequential(
            nn.Linear(embed_dim, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, num_classes))

    def forward(self, x, kg_seq, kg_mask):
        ehr = x[:, :self.ehr_dim]
        img = x[:, self.ehr_dim:self.ehr_dim + self.img_dim]
        bio = x[:, self.ehr_dim + self.img_dim:self.ehr_dim + self.img_dim + self.bio_dim]

        ehr_feat = self.ehr_encoder(ehr).unsqueeze(1)
        img_feat = self.img_encoder(img).unsqueeze(1)
        bio_feat = self.bio_encoder(bio).unsqueeze(1)

        kg_feat = self.kg_input_proj(kg_seq)
        kg_feat = self.kg_encoder(kg_feat, src_key_padding_mask=kg_mask)
        # 知识池化（掩码均值）
        valid = (~kg_mask).unsqueeze(-1).float()
        pooled_kg = (kg_feat * valid).sum(1) / valid.sum(1).clamp(min=1e-6)

        ehr_kg_out, _ = self.ehr_kg_attn(ehr_feat, kg_feat, kg_feat, key_padding_mask=kg_mask)
        bio_kg_out, _ = self.bio_kg_attn(bio_feat, kg_feat, kg_feat, key_padding_mask=kg_mask)
        img_kg_out, _ = self.img_kg_attn(img_feat, kg_feat, kg_feat, key_padding_mask=kg_mask)

        if self.use_gate:
            ge = torch.sigmoid(self.gate_ehr(torch.cat([ehr_feat.squeeze(1), pooled_kg], -1))).unsqueeze(1)
            gb = torch.sigmoid(self.gate_bio(torch.cat([bio_feat.squeeze(1), pooled_kg], -1))).unsqueeze(1)
            gi = torch.sigmoid(self.gate_img(torch.cat([img_feat.squeeze(1), pooled_kg], -1))).unsqueeze(1)
            gate_mean = torch.cat([ge, gb, gi]).mean().detach()
            ehr_enhanced = self.norm_ehr_kg(ehr_feat + ge * ehr_kg_out)
            bio_enhanced = self.norm_bio_kg(bio_feat + gb * bio_kg_out)
            img_enhanced = self.norm_img_kg(img_feat + gi * img_kg_out)
        else:
            gate_mean = None
            ehr_enhanced = self.norm_ehr_kg(ehr_feat + ehr_kg_out)
            bio_enhanced = self.norm_bio_kg(bio_feat + bio_kg_out)
            img_enhanced = self.norm_img_kg(img_feat + img_kg_out)

        Qa = self.bio_q(bio_enhanced); Ka = self.bio_k(bio_enhanced); Va = self.bio_v(bio_enhanced)
        Qb = self.ehr_q(ehr_enhanced); Kb = self.ehr_k(ehr_enhanced); Vb = self.ehr_v(ehr_enhanced)
        bio_ehr_attn, _ = self.cross_attention(query=Qa, key=Kb, value=Vb)
        ehr_bio_attn, _ = self.cross_attention(query=Qb, key=Ka, value=Va)
        bio_ehr_out = self.norm_bio_ehr(bio_enhanced + bio_ehr_attn)
        ehr_bio_out = self.norm_ehr_bio(ehr_enhanced + ehr_bio_attn)
        ab_combined = torch.cat([bio_ehr_out, ehr_bio_out], dim=1)
        ab_combined = ab_combined.view(ab_combined.size(0), -1)
        ab_combined = self.ab_proj(ab_combined).unsqueeze(1)

        Qc = self.img_q(img_enhanced)
        img_ab_attn, _ = self.cross_attention(query=Qc, key=ab_combined, value=ab_combined)
        img_out = self.norm_img(img_enhanced + img_ab_attn)

        final = torch.cat([ab_combined.squeeze(1), img_out.squeeze(1)], dim=1)
        logits = self.fusion(final)
        kg_logits = self.kg_head(pooled_kg)
        return logits, kg_feat, gate_mean, kg_logits


def causal_structure_loss(kg_feat, pos_pairs, neg_pairs):
    """因果/高阶关联结构重建损失（链接预测式监督）"""
    B, L, D = kg_feat.shape
    h = F.normalize(kg_feat, dim=-1)

    def scores(pairs):
        i = pairs[..., 0].clamp(min=0)
        j = pairs[..., 1].clamp(min=0)
        valid = (pairs[..., 0] >= 0) & (pairs[..., 1] >= 0)
        hi = torch.gather(h, 1, i.unsqueeze(-1).expand(-1, -1, D))
        hj = torch.gather(h, 1, j.unsqueeze(-1).expand(-1, -1, D))
        s = (hi * hj).sum(-1)
        return s, valid

    sp, vp = scores(pos_pairs)
    sn, vn = scores(neg_pairs)
    logit = torch.cat([sp, sn], dim=1)
    label = torch.cat([torch.ones_like(sp), torch.zeros_like(sn)], dim=1)
    valid = torch.cat([vp, vn], dim=1)
    if valid.sum() == 0:
        return torch.tensor(0.0, device=kg_feat.device)
    return F.binary_cross_entropy_with_logits(logit[valid], label[valid])


# ============================================================
# 训练与评估
# ============================================================
def train_and_evaluate(dataset_name, ehr, bio, labels, filenames, kg_keys, class_names,
                       cfg, seed=42, num_epochs=60, batch_size=64, lr=1e-4,
                       causal_lambda=0.1, kg_lambda=0.3):
    seed_everything(seed)
    use_text, use_gate, use_causal = cfg['use_text'], cfg['use_gate'], cfg['use_causal']
    hybrid = cfg.get('hybrid', False)
    use_aux = cfg.get('use_aux', False)

    mri, mri_hit = load_mri_cache(dataset_name, filenames)
    entities, name2row, emb, edge_set = load_kg_assets(dataset_name, use_text, hybrid)
    kg_seq, kg_mask, kg_pos, kg_neg = build_kg_sequences(kg_keys, entities, name2row, emb, edge_set)
    dim = emb.shape[1]

    features = np.concatenate([ehr, mri, bio], axis=1).astype(np.float32)
    y = labels.copy()
    kg_mask[kg_mask.all(axis=1), 0] = False

    indices = np.arange(len(y))
    train_idx, temp_idx = train_test_split(indices, test_size=0.36, stratify=y, random_state=32)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.55, stratify=y[temp_idx], random_state=30)

    X_train, X_val, X_test = features[train_idx], features[val_idx], features[test_idx]
    seq_train, seq_val, seq_test = kg_seq[train_idx], kg_seq[val_idx], kg_seq[test_idx]
    mask_train, mask_val, mask_test = kg_mask[train_idx], kg_mask[val_idx], kg_mask[test_idx]
    pos_train = kg_pos[train_idx]
    neg_train = kg_neg[train_idx]
    y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]

    imputer = SimpleImputer(strategy='median')
    scaler = StandardScaler()
    X_train = scaler.fit_transform(imputer.fit_transform(X_train))
    X_val = scaler.transform(imputer.transform(X_val))
    X_test = scaler.transform(imputer.transform(X_test))

    train_ds = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(seq_train),
                             torch.BoolTensor(mask_train), torch.LongTensor(y_train),
                             torch.LongTensor(pos_train), torch.LongTensor(neg_train))
    val_ds = TensorDataset(torch.FloatTensor(X_val), torch.FloatTensor(seq_val),
                           torch.BoolTensor(mask_val), torch.LongTensor(y_val))
    test_ds = TensorDataset(torch.FloatTensor(X_test), torch.FloatTensor(seq_test),
                            torch.BoolTensor(mask_test), torch.LongTensor(y_test))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=PIN)
    val_loader = DataLoader(val_ds, batch_size=batch_size, pin_memory=PIN)
    test_loader = DataLoader(test_ds, batch_size=batch_size, pin_memory=PIN)

    num_classes = len(np.unique(labels))
    model = KGMMT_PlanB(
        ehr_dim=ehr.shape[1], img_dim=64, bio_dim=bio.shape[1],
        num_classes=num_classes, embed_dim=256, num_heads=8,
        transe_embed_dim=dim, kg_encoder_layers=2, kg_ff_dim=1024,
        dropout=0.2, use_gate=use_gate).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    train_losses, train_aucs, train_f1s, val_losses, val_aucs, val_f1s = [], [], [], [], [], []
    train_accs, val_accs, gate_hist = [], [], []
    best_val_auc, best_state, best_epoch, patience_counter = 0, None, 0, 0
    patience = 15
    t_start = time.time()

    for epoch in range(1, num_epochs + 1):
        model.train()
        t_loss, t_probs, t_labels, t_preds = 0, [], [], []
        for batch in train_loader:
            xb, sb, mb, yb = batch[0].to(device), batch[1].to(device), batch[2].to(device), batch[3].to(device)
            pos_b = batch[4].to(device)
            neg_b = batch[5].to(device)
            optimizer.zero_grad()
            out, kg_feat, gate_mean, kg_logits = model(xb, sb, mb)
            ce = criterion(out, yb)
            if use_aux:
                # 知识辅助头损失：标签直接监督知识池化特征，强制知识通路学会自身判别信号
                kg_ce = criterion(kg_logits, yb)
                loss = ce + kg_lambda * kg_ce
            else:
                loss = ce
            if use_causal:
                cl = causal_structure_loss(kg_feat, pos_b, neg_b)
                loss = loss + causal_lambda * cl
            loss.backward()
            optimizer.step()
            t_loss += ce.item() * xb.size(0)
            prob = F.softmax(out, dim=1).detach().cpu().numpy()
            pred = prob.argmax(axis=1)
            t_probs.extend(prob); t_labels.extend(yb.cpu().numpy()); t_preds.extend(pred)
            if gate_mean is not None:
                gate_hist.append(float(gate_mean.cpu()))

        t_loss /= len(train_loader.dataset)
        t_acc = accuracy_score(t_labels, t_preds)
        t_auc = roc_auc_score(t_labels, t_probs, multi_class='ovr', average='macro')
        t_f1 = f1_score(t_labels, t_preds, average='macro')

        model.eval()
        v_loss, v_probs, v_labels, v_preds = 0, [], [], []
        with torch.no_grad():
            for xb, sb, mb, yb in val_loader:
                xb, sb, mb, yb = xb.to(device), sb.to(device), mb.to(device), yb.to(device)
                out, _, _, _ = model(xb, sb, mb)
                v_loss += criterion(out, yb).item() * xb.size(0)
                prob = F.softmax(out, dim=1).cpu().numpy()
                pred = prob.argmax(axis=1)
                v_probs.extend(prob); v_labels.extend(yb.cpu().numpy()); v_preds.extend(pred)
        v_loss /= len(val_loader.dataset)
        v_acc = accuracy_score(v_labels, v_preds)
        v_auc = roc_auc_score(v_labels, v_probs, multi_class='ovr', average='macro')
        v_f1 = f1_score(v_labels, v_preds, average='macro')

        train_losses.append(t_loss); train_aucs.append(t_auc); train_f1s.append(t_f1)
        val_losses.append(v_loss); val_aucs.append(v_auc); val_f1s.append(v_f1)
        train_accs.append(t_acc); val_accs.append(v_acc)

        if v_auc > best_val_auc:
            best_val_auc = v_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1

        print(f"  Epoch {epoch:3d}/{num_epochs} | TrainLoss {t_loss:.4f} AUC {t_auc:.4f} | "
              f"ValLoss {v_loss:.4f} AUC {v_auc:.4f} F1 {v_f1:.4f} | {time.time()-t_start:5.1f}s")
        if patience_counter >= patience:
            print(f"  早停 @ epoch {epoch}, best val AUC {best_val_auc:.4f} @ {best_epoch}")
            break

    model.load_state_dict(best_state)
    model.to(device)
    model.eval()
    all_probs, all_labels, all_preds = [], [], []
    with torch.no_grad():
        for xb, sb, mb, yb in test_loader:
            xb, sb, mb, yb = xb.to(device), sb.to(device), mb.to(device), yb.to(device)
            out, _, _, _ = model(xb, sb, mb)
            prob = F.softmax(out, dim=1).cpu().numpy()
            pred = prob.argmax(axis=1)
            all_probs.extend(prob); all_labels.extend(yb.cpu().numpy()); all_preds.extend(pred)

    all_probs = np.array(all_probs); all_labels = np.array(all_labels); all_preds = np.array(all_preds)
    metrics = {
        'Accuracy': accuracy_score(all_labels, all_preds),
        'Precision': precision_score(all_labels, all_preds, average='macro', zero_division=0),
        'Recall': recall_score(all_labels, all_preds, average='macro', zero_division=0),
        'F1-Score': f1_score(all_labels, all_preds, average='macro', zero_division=0),
        'AUC': roc_auc_score(all_labels, all_probs, multi_class='ovr', average='macro'),
    }
    print(f"  【{dataset_name}】{metrics}")
    return {
        'metrics': metrics, 'labels': all_labels, 'probs': all_probs, 'preds': all_preds,
        'n_params': n_params, 'best_epoch': best_epoch, 'epochs_run': len(train_losses),
        'best_val_auc': best_val_auc, 'kg_dim': dim,
        'gate_mean': float(np.mean(gate_hist)) if gate_hist else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='planb')
    ap.add_argument('--cohorts', default='ADNI,AIBL,NACC,PPMI')
    ap.add_argument('--seeds', default='42')
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--causal-lambda', type=float, default=0.1)
    ap.add_argument('--kg-lambda', type=float, default=0.3)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()

    cfg = CONFIGS[args.config]
    cohorts = args.cohorts.split(',')
    seeds = [int(s) for s in args.seeds.split(',')]
    epochs = 3 if args.smoke else args.epochs

    dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
    print('=' * 70)
    print(f'方案B 主实验 | config={args.config} text={cfg["use_text"]} gate={cfg["use_gate"]} causal={cfg["use_causal"]}')
    print(f'PyTorch {torch.__version__} | {dev} | cohorts={cohorts} seeds={seeds} epochs={epochs}')
    print('=' * 70)

    out_dir = os.path.join(RESULTS_DIR, args.config)
    os.makedirs(out_dir, exist_ok=True)
    summary_rows = []

    for ds in cohorts:
        ehr, bio, labels, filenames, kg_keys, class_names = DATASET_LOADERS[ds]()
        print(f'\n### {ds}: 样本 {len(labels)}, 标签分布 {np.bincount(labels)}')
        for seed in seeds:
            res = train_and_evaluate(ds, ehr, bio, labels, filenames, kg_keys, class_names,
                                     cfg, seed=seed, num_epochs=epochs,
                                     causal_lambda=args.causal_lambda, kg_lambda=args.kg_lambda)
            row = {'Dataset': ds, 'Seed': seed}
            row.update(res['metrics'])
            row.update({'n_params': res['n_params'], 'best_epoch': res['best_epoch'],
                        'kg_dim': res['kg_dim'], 'gate_mean': res['gate_mean']})
            summary_rows.append(row)
            np.savez(os.path.join(out_dir, f'{ds}_seed{seed}.npz'),
                     labels=res['labels'], probs=res['probs'], preds=res['preds'])
        if args.smoke:
            break

    df = pd.DataFrame(summary_rows)
    df.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    print('\n' + df.to_string(index=False))
    print(f'\n结果已保存: {out_dir}')


if __name__ == '__main__':
    main()
