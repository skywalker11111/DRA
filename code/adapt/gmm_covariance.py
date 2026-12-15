"""管理协方差消融的在线统计、稳定求解和高斯判别；原共享对角分支独立保留。"""

import math

import torch


GMM_COVARIANCE_TYPES = (
    'shared_diag', 'identity', 'shared_full', 'class_specific_full', 'low_rank',
)


def validate_covariance_config(mode, rank, regularization):
    """在加载大模型前检查实验配置，避免无效模式或非正正则导致长任务失败。"""
    if mode not in GMM_COVARIANCE_TYPES:
        raise ValueError(f'不支持的 GMM 协方差模式：{mode}')
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
        raise ValueError('GMM 低秩维数必须是正整数')
    if not math.isfinite(regularization) or regularization <= 0:
        raise ValueError('GMM 协方差正则必须是有限正数')


class OnlineCovariance:
    """只负责新增四种协方差；均值、先验和 token 选择仍由原 MLMP 更新。"""

    def __init__(self, mode, classes, dimension, device, rank=16,
                 regularization=1e-4, var_min=1e-4, var_max=10.0):
        validate_covariance_config(mode, rank, regularization)
        if mode == 'shared_diag':
            raise ValueError('shared_diag 应使用原 MLMP 分支')
        if classes < 1 or dimension < 1:
            raise ValueError('GMM 类别数和特征维数必须为正数')
        if mode == 'low_rank' and rank >= dimension:
            raise ValueError(f'低秩维数 {rank} 必须小于特征维数 {dimension}')
        self.mode = mode
        self.classes = classes
        self.dimension = dimension
        self.rank = rank
        self.regularization = float(regularization)
        self.var_min = var_min
        self.var_max = var_max
        self.device = torch.device(device)
        self.update_count = 0
        self.last_jitter = 0.0
        self._cache = None
        eye = torch.eye(dimension, device=self.device, dtype=torch.float32)
        self.matrix = None
        self.diag = None
        self.factor = None
        if mode == 'low_rank':
            self.diag = torch.ones(dimension, device=self.device)
            self.factor = torch.empty(dimension, 0, device=self.device)
        elif mode == 'class_specific_full':
            self.matrix = eye.expand(classes, -1, -1).clone()
            # 每类累计加权二阶矩；仅此分支校准协方差尺度，其他模式保持原更新规则。
            self.class_mass = torch.zeros(classes, device=self.device)
            self.class_square_mass = torch.zeros(classes, device=self.device)
            self.class_center = torch.zeros(classes, dimension, device=self.device)
            self.class_scatter = torch.zeros_like(self.matrix)
            self.class_covariance_radius = 0.25
        else:
            self.matrix = eye

    def _stabilize_diagonal(self, matrix):
        """维持原方差上下界；归一化 token 的上界不会裁掉有效相关项。"""
        diagonal = matrix.diagonal(dim1=-2, dim2=-1)
        diagonal.copy_(diagonal.clamp(self.var_min, self.var_max))
        return 0.5 * (matrix + matrix.transpose(-1, -2))

    @torch.no_grad()
    def update(self, X, weights, responsibilities, counts, effective_count, eps=1e-6):
        """使用与原分支一致的更新预算；类别独立矩阵改用各类的有效计数。"""
        if X.numel() == 0 or self.mode == 'identity':
            return False
        X, weights, responsibilities = X.float(), weights.float(), responsibilities.float()
        if not all(torch.isfinite(t).all() for t in (X, weights, responsibilities)):
            raise ValueError('协方差更新包含非有限观测或权重')
        if (weights < 0).any() or (responsibilities < 0).any():
            raise ValueError('协方差更新权重不能为负数')
        dN = responsibilities.sum(0)
        total = dN.sum()
        if total.item() < 1e-8 or weights.sum().item() < 1e-8:
            return False
        if self.mode == 'class_specific_full':
            self._update_class_specific(X, responsibilities, dN, eps)
        else:
            # 共享完整与低秩使用原共享对角分支的整体中心化统计口径。
            sum_w = weights.sum().clamp_min(eps)
            mean = (weights[:, None] * X).sum(0) / sum_w
            centered = X - mean
            momentum = (total / (effective_count + total + eps)).clamp(0, 1).item()
            if self.mode == 'shared_full':
                batch = centered.t() @ (weights[:, None] * centered) / sum_w
                batch = self._stabilize_diagonal(batch)
                self.matrix = self._stabilize_diagonal(
                    (1 - momentum) * self.matrix + momentum * batch)
            else:
                # 合并旧因子与本批观测后截断，不保存 D×D 的完整二阶矩。
                observed = centered.t() * (momentum * weights / sum_w).sqrt()[None, :]
                merged = torch.cat(((1 - momentum) ** 0.5 * self.factor, observed), dim=1)
                vectors, values, _ = torch.linalg.svd(merged, full_matrices=False)
                keep = min(self.rank, values.numel())
                factor = vectors[:, :keep] * values[:keep][None, :]
                remainder = (merged.square().sum(1) - factor.square().sum(1)).clamp_min(0)
                self.diag = ((1 - momentum) * self.diag + remainder).clamp(
                    min=max(self.var_min, self.regularization), max=self.var_max)
                self.factor = factor
        self.update_count += 1
        self._cache = None
        return True

    @torch.no_grad()
    def _update_class_specific(self, X, responsibilities, dN, eps):
        """估计每类完整形状矩阵，以单位尺度和有限可信域抑制高维小样本体积塌缩。"""
        eye = torch.eye(self.dimension, device=self.device, dtype=torch.float32)
        for begin in range(0, self.classes, 8):
            end = min(begin + 8, self.classes)
            mass = dN[begin:end]
            valid = mass > 1e-8
            if not valid.any():
                continue
            r = responsibilities[:, begin:end].t()
            batch_center = (r @ X) / mass.clamp_min(1e-8)[:, None]
            centered = X[None] - batch_center[:, None]
            batch_scatter = centered.transpose(1, 2) @ (r[:, :, None] * centered)
            old_mass = self.class_mass[begin:end]
            new_mass = old_mass + mass
            delta = batch_center - self.class_center[begin:end]
            # 加权 Welford 合并包含批次间均值变化，不把每批协方差直接当作累计统计。
            correction = old_mass * mass / new_mass.clamp_min(eps)
            scatter = (self.class_scatter[begin:end] + batch_scatter
                       + correction[:, None, None] * delta[:, :, None] * delta[:, None, :])
            center = (self.class_center[begin:end]
                      + (mass / new_mass.clamp_min(eps))[:, None] * delta)
            square_mass = self.class_square_mass[begin:end] + r.square().sum(1)
            empirical = scatter / new_mass.clamp_min(eps)[:, None, None]
            empirical = 0.5 * (empirical + empirical.transpose(-1, -2))
            average_variance = empirical.diagonal(dim1=-2, dim2=-1).mean(-1)
            supported = valid & (average_variance > 1e-12)
            # CLIP token 已单位归一化；只估计相对形状，保持 trace=特征维数的评分尺度。
            shape = empirical / average_variance.clamp_min(1e-12)[:, None, None]
            deviation = shape - eye
            deviation = torch.where(supported[:, None, None], deviation, torch.zeros_like(deviation))
            # 软分配质量也限制有效样本数，避免极小责任度在高维中产生虚假的高置信度。
            effective_samples = torch.minimum(new_mass, new_mass.square() / square_mass.clamp_min(1e-12))
            confidence = effective_samples / (effective_samples + self.dimension)
            norm = torch.linalg.matrix_norm(deviation, ord='fro', dim=(-2, -1))
            shrinkage = torch.minimum(confidence, self.class_covariance_radius / norm.clamp_min(1e-12))
            matrix = eye + shrinkage[:, None, None] * deviation
            # Frobenius 半径 0.25 保证特征值位于 [0.75,1.25]，仍保留每类非零相关项。
            self.matrix[begin:end] = torch.where(valid[:, None, None], matrix, self.matrix[begin:end])
            self.class_scatter[begin:end] = scatter
            self.class_center[begin:end] = torch.where(valid[:, None], center, self.class_center[begin:end])
            self.class_mass[begin:end] = new_mass
            self.class_square_mass[begin:end] = square_mass

    def _cholesky(self, matrix):
        """逐级增加对角正则并记录实际值，失败时不静默切换协方差模式。"""
        if not torch.isfinite(matrix).all():
            raise RuntimeError(f'{self.mode} 协方差包含非有限值')
        eye = torch.eye(matrix.shape[-1], device=matrix.device, dtype=matrix.dtype)
        for attempt in range(6):
            jitter = self.regularization * 10 ** attempt
            chol, info = torch.linalg.cholesky_ex(matrix + jitter * eye)
            if (info == 0).all() and torch.isfinite(chol).all():
                self.last_jitter = jitter
                if attempt:
                    print(f'+++ GMM 协方差 {self.mode} 的正则调整为 {jitter:g}', flush=True)
                return chol
        raise RuntimeError(f'{self.mode} 协方差 Cholesky 分解失败，最大正则为 {jitter:g}')

    def _decomposition(self):
        """在协方差改变后重算分解；文本均值校准不影响分解缓存。"""
        if self._cache is None:
            if self.mode == 'low_rank':
                scaled = self.factor / self.diag[:, None]
                capacitance = torch.eye(self.factor.shape[1], device=self.device) + self.factor.t() @ scaled
                chol = torch.linalg.cholesky(capacitance)
                logdet = self.diag.log().sum() + 2 * chol.diagonal().log().sum()
                self._cache = (chol, logdet)
            elif self.mode == 'identity':
                self._cache = (None, torch.zeros((), device=self.device))
            else:
                chol = self._cholesky(self.matrix)
                logdet = 2 * chol.diagonal(dim1=-2, dim2=-1).log().sum(-1)
                self._cache = (chol, logdet)
        return self._cache

    def solve(self, rhs):
        """求共享协方差的线性系统；低秩通过小矩阵求解而非显式求逆。"""
        rhs = rhs.float()
        if self.mode == 'identity':
            return rhs
        chol, _ = self._decomposition()
        if self.mode == 'class_specific_full':
            raise ValueError('类别独立矩阵应通过 mahalanobis 分块求解')
        if self.mode == 'low_rank':
            scaled = rhs / self.diag[:, None]
            return scaled - (self.factor / self.diag[:, None]) @ torch.cholesky_solve(
                self.factor.t() @ scaled, chol)
        return torch.cholesky_solve(rhs, chol)

    def logdet(self):
        return self._decomposition()[1]

    def mahalanobis(self, X, means):
        """计算所有观测到各类均值的距离，避免构造 B×C×D×D 张量。"""
        X, means = X.float(), means.float()
        if self.mode == 'class_specific_full':
            chol, _ = self._decomposition()
            distances = []
            for begin in range(0, self.classes, 8):
                end = min(begin + 8, self.classes)
                delta = (X[None] - means[begin:end, None]).transpose(1, 2)
                solved = torch.cholesky_solve(delta, chol[begin:end])
                distances.append((delta * solved).sum(1).t())
            return torch.cat(distances, dim=1).clamp_min(0)
        solved = self.solve(torch.cat((X.t(), means.t()), dim=1))
        solved_x, solved_means = solved[:, :len(X)], solved[:, len(X):]
        return ((X * solved_x.t()).sum(1)[:, None]
                + (means * solved_means.t()).sum(1)[None]
                - 2 * X @ solved_means).clamp_min(0)

    def discriminant(self, X, means, priors, eps=1e-6):
        """共享矩阵保留线性 GDA；类别独立矩阵使用完整二次判别和体积项。"""
        X, means, priors = X.float(), means.float(), priors.float()
        if self.mode == 'class_specific_full':
            distances = self.mahalanobis(X, means)
            logdet = self.logdet()
            # 减去所有类别共用的零均值单位高斯参考能量，与原线性 GDA 的融合尺度对齐。
            # 这是类别无关项，不改变高斯后验；每类真实的 log-determinant 仍完整保留。
            reference_variance = 1.0 + self.last_jitter
            reference = (X.square().sum(1) / reference_variance
                         + self.dimension * math.log(reference_variance))
            return (priors + eps).log()[None] - 0.5 * (distances + logdet[None] - reference[:, None])
        precision_means = self.solve(means.t()).t()
        bias = (priors + eps).log() - 0.5 * (means * precision_means).sum(1)
        return X @ precision_means.t() + bias[None]
