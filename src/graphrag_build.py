# -*- coding: utf-8 -*-
"""
GraphRAG 式多图智能体 —— 构建阶段（每队列独立社区 + LLM 诊断链摘要）
====================================================================
多智能体：
  1. 社区智能体 : 在每队列认知症子图上 greedy_modularity 社区检测
  2. 摘要智能体 : LLM(Qwen2.5-1.5B) 对每个大社区生成英文诊断链（因果关联）
  3. 编码智能体 : PubMedBERT 编码诊断链文本 → 队列无关的语义知识向量
  4. 检索智能体 : 患者种子实体 → 命中社区 → 诊断链向量 + 局部实体向量
诊断链文本是英文句子，经 PubMedBERT 编码后语义空间跨队列统一，支撑跨队列泛化。
"""
import os
import sys
import json
import time
import numpy as np
import pandas as pd
import networkx as nx

sys.stdout.reconfigure(encoding='utf-8')

KG4 = r'D:\作业\KG4'
KG_ROOT = os.path.join(KG4, 'data', 'KG_graph', 'DemRKGL')
CACHE = r'D:\作业\KG大作业\code\cache'
GRAG_CACHE = os.path.join(CACHE, 'graphrag')
PLM = r'D:\作业\KG大作业\models\pubmedbert'
LLM = r'D:\作业\KG大作业\models\qwen2.5-1.5b-instruct'
os.makedirs(GRAG_CACHE, exist_ok=True)

COHORTS = ['ADNI', 'AIBL', 'NACC', 'PPMI']
REL_READABLE = {
    'disease_phenotype_positive': 'disease causes phenotype',
    'disease_phenotype_negative': 'disease protects against phenotype',
    'disease_protein': 'disease associated with protein',
    'disease_disease': 'disease related to disease',
    'phenotype_phenotype': 'phenotype related to phenotype',
    'phenotype_protein': 'phenotype associated with protein',
    'protein_protein': 'protein interacts with protein',
}


def load_cohort_graph(ds, vocab2row):
    """按队列构建子图（节点 = 队列词表行号）"""
    g = pd.read_csv(os.path.join(KG_ROOT, ds, f'{ds}-DementiaHKG-G.csv'))
    G = nx.Graph()
    for _, r in g.iterrows():
        h, t = str(r['head']), str(r['tail'])
        hi, ti = vocab2row.get(h), vocab2row.get(t)
        if hi is None or ti is None:
            continue
        if G.has_edge(hi, ti):
            continue
        G.add_edge(hi, ti, rel=r['relation'])
    return G


def build_stage(max_communities=40, min_size=5):
    import torch
    from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM

    tok_plm = AutoTokenizer.from_pretrained(PLM)
    plm = AutoModel.from_pretrained(PLM).to('cuda' if torch.cuda.is_available() else 'cpu')
    plm.eval()
    tok_llm = AutoTokenizer.from_pretrained(LLM)
    llm = AutoModelForCausalLM.from_pretrained(LLM, dtype=torch.float16, device_map='auto')
    llm.eval()

    def llm_gen(prompt):
        text = tok_llm.apply_chat_template([{'role': 'user', 'content': prompt}],
                                           tokenize=False, add_generation_prompt=True)
        inp = tok_llm([text], return_tensors='pt').to(llm.device)
        with torch.no_grad():
            out = llm.generate(**inp, max_new_tokens=90, do_sample=False)
        return tok_llm.decode(out[0][inp.input_ids.shape[1]:], skip_special_tokens=True).strip()

    def encode(texts):
        if not texts:
            return np.zeros((0, 768), dtype=np.float32)
        enc = tok_plm(texts, padding=True, truncation=True, max_length=96,
                      return_tensors='pt').to(plm.device)
        with torch.no_grad():
            h = plm(**enc).last_hidden_state
        m = enc['attention_mask'].unsqueeze(-1).float()
        return ((h * m).sum(1) / m.sum(1).clamp(min=1e-6)).cpu().numpy().astype(np.float32)

    for ds in COHORTS:
        vocab = json.load(open(os.path.join(CACHE, f'{ds}_vocab.json'), encoding='utf-8'))
        vocab2row = {n: i for i, n in enumerate(vocab)}
        G = load_cohort_graph(ds, vocab2row)
        t0 = time.time()
        comms = list(nx.algorithms.community.greedy_modularity_communities(G))
        comms = sorted(comms, key=len, reverse=True)
        # 规模>=min_size 的社区做 LLM 摘要，其余用实体名拼接
        big = [c for c in comms if len(c) >= min_size][:max_communities]
        small = [c for c in comms if len(c) < min_size or c not in big]
        print(f'{ds}: {G.number_of_nodes()}节点/{G.number_of_edges()}边 → '
              f'{len(comms)}社区, 大社区{len(big)}, 耗时{time.time()-t0:.1f}s')

        chains, members = [], []
        t0 = time.time()
        for c in big:
            deg = dict(G.subgraph(c).degree())
            top = sorted(c, key=lambda i: deg.get(i, 0), reverse=True)[:15]
            names = [vocab[i] for i in top]
            rels = set()
            for u, v in G.subgraph(c).edges():
                rels.add(G[u][v].get('rel', ''))
            rel_readable = [REL_READABLE.get(r, r) for r in rels if r][:6]
            prompt = ("Given these biomedical entities from a knowledge graph community: "
                      + ", ".join(names) + ". Key relationships: " + "; ".join(rel_readable)
                      + ". Write ONE concise diagnostic chain sentence describing the causal "
                        "pathway (e.g. 'X leads to Y via Z'). Answer in English, one sentence only:")
            chains.append(llm_gen(prompt))
            members.append(list(c))
        # 小社区：用成员实体名拼接作为摘要（不调 LLM，省时）
        for c in small:
            names = [vocab[i] for i in list(c)[:10]]
            chains.append('Community entities: ' + ', '.join(names) + '.')
            members.append(list(c))
        vecs = encode(chains)
        print(f'  LLM 摘要 {len(big)} + 实体拼接 {len(small)} = {len(chains)} 条, '
              f'耗时 {time.time()-t0:.0f}s')

        # 保存：社区诊断链 + 实体名→社区 id
        np.save(os.path.join(GRAG_CACHE, f'{ds}_comm_vecs.npy'), vecs)
        json.dump(chains, open(os.path.join(GRAG_CACHE, f'{ds}_comm_chains.json'), 'w', encoding='utf-8'))
        json.dump(members, open(os.path.join(GRAG_CACHE, f'{ds}_comm_members.json'), 'w', encoding='utf-8'))
        name2comm = {}
        for ci, c in enumerate(members):
            for i in c:
                name2comm[vocab[i]] = ci
        json.dump(name2comm, open(os.path.join(GRAG_CACHE, f'{ds}_name2comm.json'), 'w', encoding='utf-8'))
        json.dump(vocab, open(os.path.join(GRAG_CACHE, f'{ds}_vocab.json'), 'w', encoding='utf-8'))
    print('全部构建完成')


if __name__ == '__main__':
    build_stage()
