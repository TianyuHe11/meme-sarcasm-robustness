"""Record the local environment and integrity evidence for an image reproduction."""
from pathlib import Path
from zipfile import ZipFile
import datetime as dt
import hashlib
import importlib.metadata as md
import json
import os
import platform
import subprocess
import sys

import torch

root = Path(__file__).resolve().parents[1]
out = root / 'outputs/reproduction/20261001_zhihan_rtx3080'
out.mkdir(parents=True, exist_ok=True)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

archive = root.parent / 'meme-sarcasm-robustness_for_mac(1).zip'
original = {}
with ZipFile(archive) as z:
    for info in z.infolist():
        if info.is_dir():
            continue
        relative = Path(info.filename).relative_to('meme-sarcasm-robustness')
        local = root / relative
        original[str(relative)] = {
            'archive_sha256': hashlib.sha256(z.read(info)).hexdigest(),
            'local_sha256': sha(local),
        }
assert all(v['archive_sha256'] == v['local_sha256'] for v in original.values())
assert torch.cuda.is_available(), 'CUDA is not available'
a = torch.tensor([[1.,2.],[3.,4.]], device='cuda')
assert torch.equal(a @ a, torch.tensor([[7.,10.],[15.,22.]], device='cuda'))
torch.cuda.synchronize()
packages = {n:md.version(n) for n in ['torch','torchvision','transformers','numpy','pandas','pillow','scikit-learn','huggingface-hub']}
env = {
    'recorded_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
    'experiment_date_local': '2026-10-01', 'timezone': 'America/Los_Angeles',
    'operator': 'Zhihan Zhu, executed with agent assistance',
    'python': sys.version, 'python_executable': sys.executable,
    'platform': platform.platform(), 'machine': platform.machine(),
    'packages': packages, 'torch_cuda_build': torch.version.cuda,
    'cuda_available': torch.cuda.is_available(), 'gpu': torch.cuda.get_device_name(0),
    'gpu_memory_bytes': torch.cuda.get_device_properties(0).total_memory,
    'gpu_compute_capability': list(torch.cuda.get_device_capability(0)),
    'nvidia_smi': subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv'], text=True).strip(),
    'cuda_matmul_smoke_test': 'passed',
    'source_archive': str(archive), 'source_archive_sha256': sha(archive),
    'original_files_unchanged_at_start': True,
    'dataset_metadata_sha256': {s:sha(root.parent/s/'metadata.csv') for s in ['train','validation','test']},
    'hf_home': os.environ.get('HF_HOME'),
}
(out/'environment.json').write_text(json.dumps(env, indent=2, ensure_ascii=False), encoding='utf-8')
(out/'original_file_hashes.json').write_text(json.dumps(original, indent=2), encoding='utf-8')
freeze = subprocess.check_output([sys.executable,'-m','pip','freeze'], text=True)
(out/'requirements-local-freeze.txt').write_text(freeze, encoding='utf-8')
print(json.dumps(env, indent=2, ensure_ascii=False))
