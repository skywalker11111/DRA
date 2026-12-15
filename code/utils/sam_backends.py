"""Load the bundled SAM predictor for box-prompted mask refinement."""

from importlib import import_module
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def create_sam_predictor(backend, model_type, checkpoint, device):
    """Build the predictor from the local SAM source and checkpoint."""
    if backend != 'sam':
        raise ValueError(f'Unsupported SAM backend: {backend}')
    module_name = 'segment_anything'
    repository = PROJECT_ROOT / 'segment-anything-main'
    model_types = ('vit_b',)
    if model_type not in model_types:
        raise ValueError(f'Expected SAM ViT-B, got {model_type}')
    checkpoint_path = Path(checkpoint).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f'SAM checkpoint not found: {checkpoint_path}')
    if not (repository / module_name / '__init__.py').is_file():
        raise ImportError(f'SAM source directory not found: {repository}')

    # Avoid loading a different segment_anything package from the environment.
    repository_path = str(repository.resolve())
    if repository_path not in sys.path:
        sys.path.insert(0, repository_path)
    module = import_module(module_name)
    if not Path(module.__file__).resolve().is_relative_to(repository.resolve()):
        raise ImportError(f'{module_name} loaded from {module.__file__}, expected a module under {repository}')

    model = module.sam_model_registry[model_type](checkpoint=str(checkpoint_path))
    model.to(device)
    model.eval()
    predictor = module.SamPredictor(model)
    print(f'+++ SAM backend: {backend}; model: {model_type}; checkpoint: {checkpoint_path}')
    print(f'+++ SAM repository: {repository_path}')
    return model, predictor
