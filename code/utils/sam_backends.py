"""按显式后端构建 SAM 预测器，统一保留提示分割接口。"""

from importlib import import_module
from pathlib import Path
import sys

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def create_sam_predictor(backend, model_type, checkpoint, device, preserve_rng=False):
    """可选地隔离模型初始化的随机数消耗，保持相同测试流顺序。"""
    if preserve_rng:
        target = torch.device(device)
        devices = []
        if target.type == 'cuda':
            devices = [target.index if target.index is not None else torch.cuda.current_device()]
        with torch.random.fork_rng(devices=devices):
            return _create_sam_predictor(backend, model_type, checkpoint, device)
    return _create_sam_predictor(backend, model_type, checkpoint, device)


def _create_sam_predictor(backend, model_type, checkpoint, device):
    """仅替换模型与预测器来源，不改变图像、提示、掩码或分数的处理流程。"""
    if backend != 'sam':
        raise ValueError(f'不支持的 SAM 后端：{backend}')
    module_name = 'segment_anything'
    repository = PROJECT_ROOT / 'segment-anything-main'
    model_types = ('vit_b', 'vit_l', 'vit_h')
    if model_type not in model_types:
        raise ValueError(f'{backend} 后端支持的模型类型为 {model_types}，收到 {model_type}')
    checkpoint_path = Path(checkpoint).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f'{backend} 权重不存在：{checkpoint_path}')
    if not (repository / module_name / '__init__.py').is_file():
        raise ImportError(f'{backend} 本地源码不存在：{repository}')

    # 只允许使用此项目中附带的 SAM 源码，避免误载环境中的同名包。
    repository_path = str(repository.resolve())
    if repository_path not in sys.path:
        sys.path.insert(0, repository_path)
    module = import_module(module_name)
    if not Path(module.__file__).resolve().is_relative_to(repository.resolve()):
        raise ImportError(f'{module_name} 已从其他位置加载：{module.__file__}；预期仓库为 {repository}')

    model = module.sam_model_registry[model_type](checkpoint=str(checkpoint_path))
    model.to(device)
    model.eval()
    predictor = module.SamPredictor(model)
    print(f'+++ SAM backend: {backend}; model: {model_type}; checkpoint: {checkpoint_path}')
    print(f'+++ SAM repository: {repository_path}')
    return model, predictor
