"""从启动参数构建七个入口共用的 MLMP。"""

from inspect import signature

from .mlmp import MLMP


def get_method(args, device):
    """仅转发 MLMP 构造函数使用的参数，保留未指定选项的默认值。"""
    if args.method != 'mlmp':
        raise ValueError(f'不支持的适应方法：{args.method}')

    params = signature(MLMP).parameters
    kwargs = {key: value for key, value in vars(args).items() if key in params}
    kwargs['patch_size'] = tuple(args.patch_size or (224, 224))
    kwargs['patch_stride'] = args.patch_stride if args.patch_stride is not None else 112
    if kwargs['patch_stride'] <= 0:
        raise ValueError('图像块步长必须大于零')
    return MLMP(device=device, **kwargs)
