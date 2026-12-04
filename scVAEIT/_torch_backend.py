"""Batching, training and checkpoints for the PyTorch backend."""

import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import torch

from scVAEIT._common import Early_Stopping
from scVAEIT._torch_model import TorchVAE


def create_model(config, masks, n_covariates, device):
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    model = TorchVAE(config, masks, n_covariates).to(device)
    if device.type in ('cpu', 'cuda'):
        model.generator = torch.Generator(device=device).manual_seed(0)
    return model


class Dataset:
    """Shuffle row indices while keeping the source tensors in their original order."""

    def __init__(self, tensors, indices, batch_size, repeat=1, shuffle=False, drop_remainder=False, mask_table=None):
        self.tensors = tensors
        self.indices = torch.as_tensor(indices, dtype=torch.long)
        self.batch_size = int(batch_size)
        self.repeat = int(repeat)
        self.shuffle = shuffle
        self.drop_remainder = drop_remainder
        self.mask_table = mask_table
        self.generator = torch.Generator().manual_seed(torch.initial_seed())

    def __iter__(self):
        order = torch.cat([
            self.indices[torch.randperm(len(self.indices), generator=self.generator)]
            if self.shuffle else self.indices for _ in range(self.repeat)
        ])
        if self.drop_remainder:
            order = order[:len(order) // self.batch_size * self.batch_size]
        for indices in order.split(self.batch_size):
            if len(indices):
                yield tuple(tensor[indices] for tensor in self.tensors)


def _model_device(model):
    return next(model.parameters()).device


def _checkpoint_files(directory):
    return [path for path in Path(directory).glob('checkpoint-*.pt')
            if path.is_file() and path.stem.removeprefix('checkpoint-').isdecimal()]


def _write_checkpoint(path, state):
    # Publish only complete checkpoints, including when training is interrupted.
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix='.pt', delete=False) as temp:
        temporary = Path(temp.name)
    try:
        torch.save(state, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _model_state(model):
    state = {'model': model.state_dict()}
    if model.generator is not None:
        state['sampling_rng'] = model.generator.get_state()
    return state


def _restore_model(model, state):
    model.load_state_dict(state['model'])
    if model.generator is not None and 'sampling_rng' in state:
        model.generator.set_state(state['sampling_rng'].cpu())


def save_model(model, path):
    path = Path(path)
    if path.suffix != '.pt':
        path = path / 'model.pt'
    _write_checkpoint(path, _model_state(model))


def load_model(model, path):
    path = Path(path)
    if path.is_dir():
        checkpoints = _checkpoint_files(path)
        if (path / 'model.pt').is_file():
            checkpoints.append(path / 'model.pt')
        if not checkpoints:
            raise FileNotFoundError(f'No PyTorch checkpoints found in {path}')
        path = max(checkpoints, key=lambda checkpoint: checkpoint.stat().st_mtime_ns)
    _restore_model(model, torch.load(path, map_location=_model_device(model), weights_only=True))


def prepare_checkpoint_dir(path, delete_existing):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if delete_existing:
        for checkpoint in _checkpoint_files(path):
            checkpoint.unlink()


def adamw_step(optimizer, step):
    # Keras applies epsilon before correcting the second moment for initialization bias.
    for group in optimizer.param_groups:
        group['eps'] = 1e-7 / math.sqrt(1. - group['betas'][1] ** step)
        for parameter in group['params']:
            if parameter.grad is None:
                parameter.grad = torch.zeros_like(parameter)
    optimizer.step()


def train(dataset_train, dataset_valid, vae, checkpoint_dir, learning_rate, L, num_epoch,
          num_step_per_epoch, save_every_epoch, init_epoch, es_patience, es_tolerance,
          es_relative, full_masks, verbose, eval_func):
    device = _model_device(vae)
    optimizer = torch.optim.AdamW(vae.parameters(), lr=learning_rate, weight_decay=1e-4,
                                  fused=True if device.type == 'cuda' else None)
    stopping = Early_Stopping(patience=es_patience, tolerance=es_tolerance, relative=es_relative)
    step = 0
    if checkpoint_dir is not None:
        checkpoints = _checkpoint_files(checkpoint_dir)
        if checkpoints:
            latest = max(checkpoints, key=lambda path: int(path.stem.split('-')[-1]))
            state = torch.load(latest, map_location=device, weights_only=True)
            _restore_model(vae, state)
            optimizer.load_state_dict(state['optimizer'])
            step = state['step']
            init_epoch = max(init_epoch, state['epoch'] + 1)
            torch.set_rng_state(state['cpu_rng'].cpu())
            if device.type == 'cuda' and 'cuda_rng' in state:
                torch.cuda.set_rng_state(state['cuda_rng'].cpu(), device)
            dataset_train.generator.set_state(state['batch_rng'].cpu())
            if dataset_valid is not None and 'validation_rng' in state:
                dataset_valid.generator.set_state(state['validation_rng'].cpu())
            if dataset_valid is not None and 'early_stopping' in state:
                stopping.step, stopping.best_step, stopping.best_metric = state['early_stopping']

    modalities = range(len(vae.config.uni_block_names))
    names = ['total', *[f'obs_{i}' for i in modalities], *[f'unobs_{i}' for i in modalities], 'kl', 'mmd']
    datasets = [('train', dataset_train)]
    if dataset_valid is not None:
        datasets.append(('val', dataset_valid))
    history = {name: {metric: [] for metric in names} for name, _ in datasets}
    start = perf_counter()

    for epoch in range(init_epoch, num_epoch + 1):
        gamma = vae.config.gamma if np.isscalar(vae.config.gamma) else vae.config.gamma(epoch)
        for name, dataset in datasets:
            training = name == 'train'
            totals = torch.zeros(len(names), device=device)
            steps = 0
            with torch.set_grad_enabled(training):
                for inputs, batches, mask, conditions in dataset:
                    if not full_masks:
                        mask = dataset.mask_table[mask]
                    inputs, batches, mask, conditions = (value.to(device) for value in (inputs, batches, mask, conditions))
                    mask = vae.generate_mask(inputs, mask, p=None if training else 0.)
                    if training:
                        optimizer.zero_grad(set_to_none=False)
                    losses = vae(inputs, mask, batches, conditions, gamma=gamma if training else 0., L=L, training=training)
                    loss = losses.sum()
                    if training:
                        loss.backward()
                        step += 1
                        adamw_step(optimizer, step)
                    totals += torch.cat((loss.detach()[None], losses.detach()))
                    steps += 1
            values = (totals / max(steps, 1)).cpu().tolist()
            for metric, value in zip(names, values):
                history[name][metric].append(value)

        if verbose:
            elapsed = (perf_counter() - start) / 60.
            print(f"Epoch {epoch}, Time elapsed: {elapsed:.2f} minutes, Loss: {history['train']['total'][-1]:.4f}", flush=True)
        should_stop = dataset_valid is not None and stopping(history['val']['total'][-1])
        if checkpoint_dir is not None and (dataset_valid is not None or epoch % save_every_epoch == 0):
            state = _model_state(vae)
            state.update(optimizer=optimizer.state_dict(), step=step, epoch=epoch,
                         cpu_rng=torch.get_rng_state(), batch_rng=dataset_train.generator.get_state())
            if device.type == 'cuda':
                state['cuda_rng'] = torch.cuda.get_rng_state(device)
            if dataset_valid is not None:
                state['validation_rng'] = dataset_valid.generator.get_state()
                state['early_stopping'] = (stopping.step, stopping.best_step, stopping.best_metric)
            _write_checkpoint(Path(checkpoint_dir) / f'checkpoint-{epoch}.pt', state)
            if eval_func is not None and dataset_valid is None:
                eval_func(vae)
        if should_stop:
            break
    return vae, history


@torch.no_grad()
def infer(model, dataset, masks, full_masks, n_obs, reconstruct, zero_out, training, return_mean=True, L=1):
    device = _model_device(model)
    width = sum(model.modality_widths) if reconstruct else model.config.dim_latent
    trailing = (width,) if return_mean else (L, width)
    result = np.zeros((n_obs, *trailing))
    counts = np.zeros(n_obs, dtype=np.int64)
    for x, batches, mask, indices in dataset:
        mask = masks[indices] if full_masks else masks[mask]
        output = model.predict_batch(x.to(device), batches.to(device), (mask == 0.).to(device),
                                     zero_out, L, training, reconstruct)
        if reconstruct and return_mean:
            output = output.mean(dim=1)
        indices = indices.numpy()
        # A shuffled repeat can put the same cell twice in a batch.
        np.add.at(result, indices, output.cpu().numpy())
        np.add.at(counts, indices, 1)
    result /= counts.clip(1).reshape((n_obs,) + (1,) * len(trailing))
    return result
