"""Import TensorFlow-trained scVAEIT inference weights into PyTorch."""

import os
from copy import copy

import torch


def weight_pairs(source, target):
    """Yield TensorFlow variables, PyTorch tensors, and the layout conversion."""
    def linear(src, dst):
        if isinstance(dst, torch.nn.Identity) or dst is None:
            return
        yield src.kernel, dst.weight, True
        if dst.bias is not None:
            yield src.bias, dst.bias, False

    yield from linear(source.embed_layer, target.embed_layer)
    for src, dst in zip(source.encoder.input_layer.linear_layers, target.encoder.input_layers):
        yield from linear(src, dst)
    yield from linear(source.encoder.latent_mean, target.encoder.latent_mean)
    yield from linear(source.encoder.latent_log_var, target.encoder.latent_log_var)
    for src, dst in ((source.encoder, target.encoder), (source.decoder, target.decoder)):
        for tf_dense, torch_dense in zip(src.dense_layers, dst.dense_layers):
            yield from linear(tf_dense, torch_dense)
        for tf_norm, torch_norm in zip(src.batch_norm_layers, dst.batch_norm_layers):
            yield tf_norm.gamma, torch_norm.weight, False
            yield tf_norm.beta, torch_norm.bias, False
            yield tf_norm.moving_mean, torch_norm.running_mean, False
            yield tf_norm.moving_variance, torch_norm.running_var, False
    output = source.decoder.output_layer
    for i, block in enumerate(target.decoder.blocks):
        yield from linear(output.linear_layers[i], block.projection)
        yield from linear(output.output_layers[i], block.output)
        yield from linear(output.disp[i], block.dispersion)


@torch.no_grad()
def copy_weights(source, target):
    for variable, tensor, transpose in weight_pairs(source, target):
        values = torch.from_numpy(variable.numpy())
        tensor.copy_(values.T if transpose else values)


def import_checkpoint(model, path):
    try:
        import tensorflow as tf
    except ImportError as error:
        raise ImportError("Install scVAEIT[tensorflow] to import TensorFlow checkpoints.") from error

    from scVAEIT.model import VariationalAutoEncoder

    path = os.fspath(path)
    if os.path.isdir(path):
        path = tf.train.latest_checkpoint(path)
        if path is None:
            raise FileNotFoundError('No TensorFlow checkpoint found in this directory.')
    config = copy(model.config)
    with tf.device('/CPU:0'):
        for field in ('mean_vals', 'min_vals', 'max_vals'):
            setattr(config, field, tf.convert_to_tensor(getattr(config, field).numpy()))
        # The input shape is sufficient to create the variables before restoring them.
        x = tf.zeros((1, model.data.shape[1]))
        reference = VariationalAutoEncoder(config, tf.zeros_like(x))
        reference._predict_batch(x, tf.zeros((1, model.batches.shape[1])), tf.ones_like(x, dtype=tf.bool),
                                 tf.constant(True), tf.constant(1), tf.constant(False), True)
        status = tf.train.Checkpoint(net=reference).restore(path)
        status.assert_existing_objects_matched().expect_partial()
        copy_weights(reference, model.vae)
