"""Record the reproduction machine / interpreter / library build details as JSON (stdout)."""
import importlib.metadata as md, json, os, platform, sys
info = {'python': sys.version, 'python_version': platform.python_version(), 'executable': sys.executable,
        'implementation': platform.python_implementation(), 'platform': platform.platform(),
        'machine': platform.machine(), 'processor': platform.processor(),
        'cpu_count_logical': os.cpu_count()}
import torch, numpy, sklearn, pandas, transformers, tokenizers, scipy
info['torch'] = torch.__version__
info['torch_cuda_build'] = torch.version.cuda
info['torch_cpu_capability'] = torch.backends.cpu.get_cpu_capability()
info['torch_mkl_available'] = torch.backends.mkl.is_available()
info['torch_mkldnn_available'] = torch.backends.mkldnn.is_available()
info['torch_num_threads_default'] = torch.get_num_threads()
info['torch_parallel_info'] = torch.__config__.parallel_info()
info['torch_config'] = torch.__config__.show()
info['packages'] = {d.metadata['Name']: d.version for d in sorted(md.distributions(), key=lambda d: d.metadata['Name'].lower())}
try:
    info['numpy_config'] = {k: v for k, v in numpy.show_config(mode='dicts').items() if k in ('Build Dependencies', 'SIMD Extensions')}
except Exception as e:
    info['numpy_config'] = f'unavailable: {e}'
print(json.dumps(info, indent=2, ensure_ascii=False))
