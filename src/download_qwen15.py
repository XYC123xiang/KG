# -*- coding: utf-8 -*-
"""下载纯文本小 LLM（Qwen2.5-1.5B-Instruct，兼容 transformers 5.14，8GB 可跑）"""
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
from huggingface_hub import snapshot_download

MODEL = 'Qwen/Qwen2.5-1.5B-Instruct'
DEST = r'D:\作业\KG大作业\models\qwen2.5-1.5b-instruct'
os.makedirs(DEST, exist_ok=True)
print('Downloading', MODEL)
snapshot_download(repo_id=MODEL, local_dir=DEST, local_dir_use_symlinks=False)
print('DONE')
