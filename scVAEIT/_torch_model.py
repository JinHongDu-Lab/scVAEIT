"""PyTorch layers and objective for the scVAEIT model."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Dense(nn.Linear):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__(int(in_features), int(out_features), bias=bias)

    def reset_parameters(self):
        if self.weight.numel():
            nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)


class BatchNorm(nn.Module):
    """Normalize the last axis using Keras's population variance and moving average."""

    def __init__(self, features):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(features))
        self.bias = nn.Parameter(torch.zeros(features))
        self.register_buffer('running_mean', torch.zeros(features))
        self.register_buffer('running_var', torch.ones(features))

    def forward(self, x, training):
        if training:
            variance, mean = torch.var_mean(x, dim=tuple(range(x.ndim - 1)), correction=0)
            with torch.no_grad():
                self.running_mean.lerp_(mean, 0.01)
                self.running_var.lerp_(variance, 0.01)
        else:
            mean, variance = self.running_mean, self.running_var
        return (x - mean) * torch.rsqrt(variance + 1e-3) * self.weight + self.bias


class Encoder(nn.Module):
    def __init__(self, config, n_covariates):
        super().__init__()
        self.widths = tuple(map(int, config.dim_block))
        self.embedding_widths = tuple(map(int, config.dim_block_embed))
        in_widths = [a + b + n_covariates for a, b in zip(self.widths, self.embedding_widths)]
        self.input_layers = nn.ModuleList(
            Dense(width, dim, bias=False) if dim else nn.Identity()
            for width, dim in zip(in_widths, config.dim_block_enc)
        )
        input_width = sum(int(dim) or width for width, dim in zip(in_widths, config.dim_block_enc))
        hidden = list(map(int, config.dimensions))
        self.dense_layers = nn.ModuleList(Dense(a, b) for a, b in zip([input_width] + hidden, hidden))
        self.batch_norm_layers = nn.ModuleList(BatchNorm(d) for d in [*hidden, config.dim_latent])
        self.latent_mean = Dense((hidden or [input_width])[-1], config.dim_latent)
        self.latent_log_var = Dense((hidden or [input_width])[-1], config.dim_latent)
        self.register_buffer('center', torch.as_tensor(config.mean_vals))

    def forward(self, x, visible, embedding, batches, L, training, epsilon=None, generator=None):
        centered = torch.where(visible, x - self.center, 0.)
        blocks = []
        for layer, values, embedded in zip(
            self.input_layers, centered.split(self.widths, dim=-1),
            embedding.split(self.embedding_widths, dim=-1),
        ):
            block = layer(torch.cat((values, embedded, batches), dim=-1))
            blocks.append(block if isinstance(layer, nn.Identity) else F.leaky_relu(block, 0.3))
        skip = hidden = torch.cat(blocks, dim=-1)
        for layer, norm in zip(self.dense_layers, self.batch_norm_layers):
            hidden = norm(F.leaky_relu(layer(hidden), 0.3), training)
        mean = self.batch_norm_layers[-1](self.latent_mean(hidden), training)
        log_var = self.latent_log_var(hidden)
        if epsilon is None:
            shape = (x.shape[0], L, mean.shape[-1])
            epsilon = torch.randn(shape, dtype=mean.dtype, device=mean.device, generator=generator)
        z = (mean[:, None] + torch.exp(0.5 * log_var[:, None]) * epsilon).clamp(-1e6, 1e6)
        return mean, log_var, z, skip


def clip(x, low, high):
    # Match TFP's clipping rule for the backward pass.
    return x.clamp(min=low, max=high).detach() + (x - x.detach())


def negative_binomial_log_prob(x, mean, r):
    log_mean = torch.where(x == 0, 1., mean).log()
    normalization = (x + r).lgamma() - r.lgamma() - (x + 1.).lgamma()
    return normalization + x * (log_mean - r.log()) - (x + r) * torch.log1p(mean / r)


class OutputBlock(nn.Module):
    def __init__(self, dist, hidden, latent_width, width, n_covariates, center, low, high, max_disp):
        super().__init__()
        if dist not in ('Gaussian', 'NB', 'ZINB', 'Bernoulli', 'Poisson'):
            raise ValueError(f'Unknown likelihood {dist!r}')
        self.dist = dist
        self.projection = Dense(hidden, latent_width) if latent_width else nn.Identity()
        self.output = Dense(latent_width or hidden, width)
        self.dispersion = None if dist == 'Bernoulli' else Dense(n_covariates, width, bias=False)
        self.max_disp = float(max_disp)
        self.register_buffer('center', center)
        self.register_buffer('low', low)
        self.register_buffer('high', high)

    def forward(self, hidden, skip, batches, x, mask, reconstruct):
        hidden = self.projection(hidden)
        if not isinstance(self.projection, nn.Identity):
            hidden = F.leaky_relu(hidden, 0.3)
        if skip is not None:
            hidden = hidden + skip[:, None]
        raw = self.output(hidden)
        if not reconstruct:
            # A masked input does not contribute to the likelihood or its gradients.
            x = torch.where(mask, x, 0.)
        if self.dist == 'Gaussian':
            mean = clip(raw + self.center, self.low, self.high)
            if reconstruct:
                return mean
            scale = clip(F.softplus(self.dispersion(batches))[:, None], 0., self.max_disp)
            log_prob = -0.5 * (((x - mean) / scale).square() + math.log(2 * math.pi)) - scale.log()
        elif self.dist == 'Bernoulli':
            mean = clip(raw.sigmoid(), self.low, self.high)
            if reconstruct:
                return mean
            log_prob = -F.binary_cross_entropy(mean, x.expand_as(mean), reduction='none')
        elif self.dist == 'Poisson':
            log_rate = clip(raw, self.low.log(), self.high.log())
            if reconstruct:
                return log_rate.exp()
            log_prob = torch.where(x == 0., 0., log_rate) * x - log_rate.exp() - (x + 1.).lgamma()
        else:
            mean = self.low + raw.sigmoid() * (self.high - self.low)
            if reconstruct:
                return mean * 0.5 if self.dist == 'ZINB' else mean
            dispersion = clip(F.softplus(self.dispersion(batches))[:, None], 0., self.max_disp)
            log_prob = negative_binomial_log_prob(x, mean, dispersion.reciprocal())
            if self.dist == 'ZINB':
                log_half = -math.log(2.)
                log_prob = log_prob + log_half
                log_prob = torch.where(x == 0., torch.logaddexp(log_prob, log_prob.new_tensor(log_half)), log_prob)
        return torch.where(mask, log_prob, 0.).sum(dim=-1)


class Decoder(nn.Module):
    def __init__(self, config, n_covariates):
        super().__init__()
        self.widths = tuple(map(int, config.dim_block))
        self.skip_widths = tuple(map(int, config.dim_block_dec))
        hidden = list(map(int, config.dimensions[::-1]))
        width = config.dim_latent + sum(map(int, config.dim_block_embed)) + n_covariates
        self.dense_layers = nn.ModuleList(Dense(a, b) for a, b in zip([width] + hidden, hidden))
        self.batch_norm_layers = nn.ModuleList(BatchNorm(d) for d in hidden)
        stats = [torch.as_tensor(getattr(config, name)).split(self.widths) for name in ('mean_vals', 'min_vals', 'max_vals')]
        self.blocks = nn.ModuleList(
            OutputBlock(dist, (hidden or [width])[-1], dim, features, n_covariates,
                        center, low, high, config.max_disp)
            for dist, dim, features, center, low, high in zip(config.dist_block, self.skip_widths, self.widths, *stats)
        )

    def forward(self, x, embedding, mask, batches, z, skip, training, reconstruct=False):
        covariates = torch.cat((embedding, batches), dim=-1)[:, None].expand(-1, z.shape[1], -1)
        hidden = torch.cat((z, covariates), dim=-1)
        for layer, norm in zip(self.dense_layers, self.batch_norm_layers):
            hidden = norm(F.leaky_relu(layer(hidden), 0.3), training)
        x_blocks = x[:, None].split(self.widths, dim=-1)
        mask_blocks = mask[:, None].split(self.widths, dim=-1)
        skip_blocks = [None] * len(self.blocks) if skip is None else skip.split(self.skip_widths, dim=-1)
        outputs = [
            block(hidden, connection, batches, values, observed, reconstruct)
            for block, connection, values, observed in zip(self.blocks, skip_blocks, x_blocks, mask_blocks)
        ]
        return torch.cat(outputs, dim=-1) if reconstruct else torch.stack(outputs, dim=-1)


def kl_normal(mu_0, log_var_0, mu_1, log_var_1):
    ratio = torch.exp((log_var_0 - log_var_1).clamp(-6., 6.))
    distance = (mu_1 - mu_0).square() / torch.exp(log_var_1.clamp(-6., 6.))
    return 0.5 * (ratio + distance - 1. + log_var_1 - log_var_0).sum(dim=-1).mean()


class TorchVAE(nn.Module):
    def __init__(self, config, masks, n_covariates):
        super().__init__()
        self.config = config
        self.embed_layer = Dense(sum(map(int, config.dim_input_arr)), sum(map(int, config.dim_block_embed)))
        self.encoder = Encoder(config, n_covariates)
        self.decoder = Decoder(config, n_covariates)
        self.modality_widths = tuple(map(int, config.dim_input_arr))
        self.register_buffer('masks', masks if len(self.modality_widths) == 1 else None, persistent=False)
        modal_probs = np.asarray(self.modality_widths if config.p_modal is None else config.p_modal, dtype='float32')
        self.register_buffer('modal_probs', torch.from_numpy(modal_probs / modal_probs.sum()), persistent=False)
        modalities = torch.arange(len(self.modality_widths)).repeat_interleave(torch.tensor(self.modality_widths))
        self.register_buffer('modalities', modalities, persistent=False)
        names = np.asarray(config.block_names)
        membership = np.column_stack([names == name for name in config.uni_block_names])
        self.register_buffer('modality_weights', torch.as_tensor(membership) * torch.as_tensor(config.beta_modal), persistent=False)
        sigmas = torch.tensor([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 5, 10, 15, 20, 25, 30, 35, 100, 1e3, 1e4, 1e5, 1e6])
        self.register_buffer('rbf_beta', (0.5 / sigmas)[:, None, None], persistent=False)
        self.generator = None

    def generate_mask(self, x, missing_mask, p=None):
        p = self.config.p_feat if p is None else p
        mask = (torch.rand_like(x) < p) & (torch.rand_like(x[:, :1]) < 0.5)
        if len(self.modality_widths) > 1:
            selected = torch.multinomial(self.modal_probs, len(x), replacement=True)
            available = torch.stack([(m != -1.).any(-1) for m in missing_mask.split(self.modality_widths, dim=-1)], dim=-1)
            other_available = available.sum(-1) > available.gather(1, selected[:, None]).squeeze(-1)
            mask = mask | ((self.modalities == selected[:, None]) & other_available[:, None])
        else:
            ids = torch.randint(len(self.masks), (len(x),), device=x.device)
            mask = mask | (self.masks[ids] == -1.)
        return torch.where(missing_mask == -1., -1., mask.to(x.dtype))

    def reconstruction_loss(self, x, visible, targets, batches, L, training, epsilon=None):
        embedding = self.embed_layer((~visible).to(x.dtype)).tanh()
        z_mean, z_log_var, z, skip = self.encoder(x, visible, embedding, batches, L, training, epsilon, self.generator)
        if not self.config.skip_conn:
            skip = None
        likelihood = self.decoder(x, embedding, targets, batches, z, skip, training).mean(dim=0)
        return z_mean, z_log_var, likelihood

    def mmd(self, conditions, z):
        def kernel_mean(a, b):
            distances = torch.cdist(a, b, compute_mode='donot_use_mm_for_euclid_dist').square()
            return torch.exp(-self.rbf_beta * distances).mean()

        result = z.new_zeros(())
        for column in conditions.unbind(dim=1):
            groups = [z[column == group] for group in column.unique().tolist() if group != 0]
            within = [kernel_mean(group, group) for group in groups]
            for i, group in enumerate(groups):
                for j, other in enumerate(groups[:i]):
                    result = result + (within[i] + within[j] - 2. * kernel_mean(group, other)).nan_to_num(nan=0.)
        return result

    def forward(self, x, masks, batches, conditions=None, gamma=0., L=1, training=True, epsilon=None):
        draws = (None, None, None) if epsilon is None else epsilon
        observed = masks != -1.
        z_obs, var_obs, log_obs = self.reconstruction_loss(x, observed, observed, batches, L, training, draws[0])
        z_unobs, var_unobs, log_unobs = self.reconstruction_loss(x, masks == 0., masks == 1., batches, L, training, draws[1])
        kl = kl_normal(z_unobs, var_unobs, z_obs, var_obs)
        reverse = self.config.beta_reverse
        if reverse > 0.:
            z_reverse, var_reverse, log_reverse = self.reconstruction_loss(x, masks == 1., masks == 0., batches, L, training, draws[2])
            log_unobs = (1. - reverse) * log_unobs + reverse * log_reverse
            kl = (1. - reverse) * kl + reverse * kl_normal(z_reverse, var_reverse, z_obs, var_obs)
        weight = self.config.beta_unobs
        weights = self.modality_weights.to(x.dtype)
        observed_losses = -(1. - weight) * (log_obs.sum(dim=0) @ weights)
        masked_losses = -weight * (log_unobs.sum(dim=0) @ weights)
        mmd = gamma * self.mmd(conditions, z_obs) if gamma else x.new_zeros(())
        return torch.cat((observed_losses, masked_losses, (self.config.beta_kl * kl)[None], mmd[None]))

    def predict_batch(self, x, batches, observed, zero_out, L, training, reconstruct, epsilon=None):
        visible = observed if zero_out else torch.ones_like(observed)
        embedding = self.embed_layer((~(observed if reconstruct else visible)).to(x.dtype)).tanh()
        mean, _, z, skip = self.encoder(x, visible, embedding, batches, L, training, epsilon, self.generator)
        if not reconstruct:
            return mean
        if not self.config.skip_conn:
            skip = None
        return self.decoder(x, embedding, torch.ones_like(visible), batches, z, skip, training, reconstruct=True)
