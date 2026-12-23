# -*- coding: utf-8 -*-
"""
方案B — 图语言模型文本化图编码 (Graph-LLM Text Encoding)
=====================================================
用生物医学预训练语言模型 PubMedBERT 对 PrimeKG 子图实体名称(+类型)做文本编码，
得到 768 维语义嵌入，替代原 Relational GCN 的 128 维结构嵌入。
同时导出实体词表与图边(含关系类型)，供因果感知约束模块使用。

输出 (code/cache/):
  {cohort}_text768.npy   (V, 768) 实体文本嵌入（按 Entity2ID 词表顺序）
  {cohort}_vocab.json    词表（实体名列表）
  {cohort}_type.json     实体名 -> 类型
  {cohort}_edges.json    [(head, relation, tail), ...]  图边（用于因果结构约束）
"""
import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel

sys.stdout.reconfigure(encoding='utf-8')

KG_ROOT = r'D:\作业\KG4\data\KG_graph\DemRKGL'
CACHE = r'D:\作业\KG大作业\code\cache'
PLM = r'D:\作业\KG大作业\models\pubmedbert'
os.makedirs(CACHE, exist_ok=True)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# 临床/因果相关关系（用于报告中的因果网络分析；结构重建用全部边）
CAUSAL_RELS = {
    'disease_phenotype_positive', 'disease_phenotype_negative',
    'disease_disease', 'phenotype_phenotype', 'disease_protein',
    'phenotype_protein',
}


def build_type_map(dataset):
    sub = os.path.join(KG_ROOT, dataset, f'{dataset}_DementiaHKG_PrimeKG_Sub.csv')
    tmap = {}
    if os.path.exists(sub):
        df = pd.read_csv(sub)
        for _, r in df.iterrows():
            tmap[str(r['x_name'])] = str(r['x_type'])
            tmap[str(r['y_name'])] = str(r['y_type'])
    return tmap


def build_edges(dataset):
    """从 G.csv 读取图边 (head, relation, tail)，实体名对齐"""
    g = os.path.join(KG_ROOT, dataset, f'{dataset}-DementiaHKG-G.csv')
    edges = []
    if os.path.exists(g):
        df = pd.read_csv(g)
        for _, r in df.iterrows():
            edges.append([str(r['head']), str(r['relation']), str(r['tail'])])
    return edges


def encode_texts(texts, tok, model, batch_size=256):
    emb = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            enc = tok(batch, padding=True, truncation=True, max_length=64,
                      return_tensors='pt').to(DEVICE)
            out = model(**enc).last_hidden_state
            mask = enc['attention_mask'].unsqueeze(-1).float()
            pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
            emb.append(pooled.cpu().numpy().astype(np.float32))
    return np.vstack(emb) if emb else np.zeros((0, 768), dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default=None, help='只处理指定 cohort，如 ADNI')
    args = ap.parse_args()

    print(f'加载 PubMedBERT: {PLM} (device={DEVICE})')
    tok = AutoTokenizer.from_pretrained(PLM)
    model = AutoModel.from_pretrained(PLM).to(DEVICE)
    model.eval()

    cohorts = ['ADNI', 'AIBL', 'NACC', 'PPMI'] if args.only is None else [args.only]

    for ds in cohorts:
        e2id_path = os.path.join(KG_ROOT, ds, f'{ds}-DementiaHKG-Entity2ID.json')
        with open(e2id_path, encoding='utf-8') as f:
            e2id = json.load(f)
        names = list(e2id.keys())

        tmap = build_type_map(ds)
        edges = build_edges(ds)

        texts = [f"{tmap.get(n, 'entity')}: {n}" for n in names]
        emb = encode_texts(texts, tok, model)

        np.save(os.path.join(CACHE, f'{ds}_text768.npy'), emb)
        with open(os.path.join(CACHE, f'{ds}_vocab.json'), 'w', encoding='utf-8') as f:
            json.dump(names, f, ensure_ascii=False)
        with open(os.path.join(CACHE, f'{ds}_type.json'), 'w', encoding='utf-8') as f:
            json.dump(tmap, f, ensure_ascii=False)
        with open(os.path.join(CACHE, f'{ds}_edges.json'), 'w', encoding='utf-8') as f:
            json.dump(edges, f, ensure_ascii=False)

        n_causal = sum(1 for e in edges if e[1] in CAUSAL_RELS)
        print(f'{ds}: vocab={len(names)} emb={emb.shape} edges={len(edges)} '
              f'(临床/因果边 {n_causal}) typed={len(tmap)}')
    print('文本编码完成')


if __name__ == '__main__':
    main()
