# -*- coding: utf-8 -*-
"""Download PubMedBERT (biomedical PLM) via hf-mirror for entity text encoding."""
import os
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
from huggingface_hub import snapshot_download

MODEL = 'microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext'
DEST = r'D:\作业\KG大作业\models\pubmedbert'
os.makedirs(DEST, exist_ok=True)

print('Downloading', MODEL, '->', DEST)
snapshot_download(repo_id=MODEL, local_dir=DEST, local_dir_use_symlinks=False)
print('DONE')
