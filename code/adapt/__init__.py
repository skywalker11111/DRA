"""Build the MLMP instance used by all seven launchers."""

from inspect import signature

from .mlmp import MLMP


def get_method(args, device):
    """Forward supported options and keep constructor defaults for omitted arguments."""
    if args.method != 'mlmp':
        raise ValueError(f'Unsupported adaptation method: {args.method}')

    params = signature(MLMP).parameters
    kwargs = {key: value for key, value in vars(args).items() if key in params}
    kwargs['patch_size'] = tuple(args.patch_size or (224, 224))
    kwargs['patch_stride'] = args.patch_stride if args.patch_stride is not None else 112
    if kwargs['patch_stride'] <= 0:
        raise ValueError('Patch stride must be positive')
    return MLMP(device=device, **kwargs)
