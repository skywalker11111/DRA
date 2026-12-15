"""Build DRA from the shared command-line arguments."""

from inspect import signature

from .dra import DRA

# Keep the package-level import used by earlier scripts.
MLMP = DRA


def get_method(args, device):
    """Forward supported options and preserve defaults for omitted arguments."""
    if args.method not in ('dra', 'mlmp'):
        raise ValueError(f'Unsupported adaptation method: {args.method}')

    params = signature(DRA).parameters
    kwargs = {key: value for key, value in vars(args).items() if key in params}
    kwargs['patch_size'] = tuple(args.patch_size or (224, 224))
    kwargs['patch_stride'] = args.patch_stride if args.patch_stride is not None else 112
    if kwargs['patch_stride'] <= 0:
        raise ValueError('Patch stride must be positive')
    return DRA(device=device, **kwargs)
