"""Install missing tagger libraries without resolving or replacing Forge packages."""
import importlib.util
from importlib import metadata

ORT_VARIANTS = ('onnxruntime', 'onnxruntime-gpu', 'onnxruntime-directml', 'onnxruntime-training', 'onnxruntime-openvino', 'onnxruntime-qnn')
COMMON = {'numpy':'numpy', 'PIL':'Pillow', 'psutil':'psutil', 'timm':'timm', 'safetensors':'safetensors', 'transformers':'transformers', 'tokenizers':'tokenizers', 'huggingface_hub':'huggingface-hub', 'yaml':'PyYAML', 'packaging':'packaging', 'google.protobuf':'protobuf', 'flatbuffers':'flatbuffers', 'coloredlogs':'coloredlogs', 'humanfriendly':'humanfriendly', 'sympy':'sympy', 'mpmath':'mpmath'}

def present(name):
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False

def installed_dist(name):
    try:
        metadata.version(name)
        return True
    except metadata.PackageNotFoundError:
        return False

def ort_package(cuda):
    try:
        major, minor = map(int, cuda.split('.')[:2])
    except (AttributeError, ValueError):
        return 'onnxruntime'
    if major == 13:
        return 'onnxruntime-gpu>=1.27,<2'
    if major == 12:
        return 'onnxruntime-gpu>=1.19,<1.27' if minor >= 8 else 'onnxruntime-gpu>=1.19,<1.21'
    return 'onnxruntime'

def startup_install(runtime):
    log = []
    missing = [(mod, pkg) for mod,pkg in COMMON.items() if not present(mod) and not installed_dist(pkg)]
    variants = [name for name in ORT_VARIANTS if installed_dist(name)]
    if len(variants) > 1:
        log.append('WARNING: multiple ONNX Runtime distributions detected: '+', '.join(variants)+'. Existing packages left untouched.')
    if not present('onnxruntime') and not variants:
        import torch
        missing.append(('onnxruntime', ort_package(torch.version.cuda)))
    elif not present('onnxruntime'):
        log.append('WARNING: existing ONNX Runtime distribution cannot be located; repair it manually to avoid overwriting shared files.')
    if missing:
        runtime._install_packages(missing, log)
        unresolved = [mod for mod,_ in missing if not present(mod)]
        if unresolved:
            raise RuntimeError('Tagger dependencies still missing: '+', '.join(unresolved))
    return '\n'.join(log)
