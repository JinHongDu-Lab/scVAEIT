import importlib.util
import tempfile
import unittest

import numpy as np

from scVAEIT import VAEIT, reset_random_seeds

HAS_TORCH = importlib.util.find_spec('torch') is not None
HAS_TF = importlib.util.find_spec('tensorflow') is not None


def fixture(backend):
    rng = np.random.default_rng(7)
    distributions = ['Gaussian', 'NB', 'ZINB', 'Bernoulli', 'Poisson']
    widths = np.repeat(3, len(distributions))
    data = np.column_stack((rng.normal(size=(17, 3)), rng.poisson(2.5, size=(17, 6)),
                            rng.integers(0, 2, size=(17, 3)), rng.poisson(1.5, size=(17, 3)))).astype(np.float32)
    masks = np.zeros_like(data)
    masks[::2, 0] = -1.
    masks[::3, 7] = -1.
    data[masks == -1.] = 0.
    covariates = np.arange(17) % 2
    config = dict(dim_input_arr=widths, dimensions=[10, 6], dim_latent=4,
                  dim_block_enc=[5] * len(widths), dim_block_dec=[5] * len(widths), dim_block_embed=[2] * len(widths),
                  dist_block=distributions, skip_conn=True, beta_reverse=0.2,
                  beta_modal=np.arange(1, 6, dtype=np.float32) / 15.)
    return VAEIT(config, data, masks, batches_cate=covariates[:, None], conditions=covariates,
                 backend=backend, device='cpu' if backend == 'torch' else None)


@unittest.skipUnless(HAS_TORCH, 'requires PyTorch')
class TorchTests(unittest.TestCase):
    def test_training_resumes_with_optimizer_and_random_state(self):
        import torch

        torch.set_num_threads(2)
        reset_random_seeds(17, 'torch')
        uninterrupted = fixture('torch')
        expected = uninterrupted.train(num_epoch=3, batch_size=8, valid=True, test_size=3)
        reset_random_seeds(17, 'torch')
        model = fixture('torch')
        with tempfile.TemporaryDirectory() as directory:
            model.train(num_epoch=2, batch_size=8, valid=True, test_size=3,
                        checkpoint_dir=directory, save_every_epoch=2)
            resumed = fixture('torch')
            actual = resumed.train(num_epoch=3, init_epoch=3, batch_size=8, valid=True, test_size=3,
                                   checkpoint_dir=directory)
            for split in ('train', 'val'):
                np.testing.assert_array_equal(expected[split]['total'][-1:], actual[split]['total'])
            for name, tensor in uninterrupted.vae.state_dict().items():
                torch.testing.assert_close(resumed.vae.state_dict()[name], tensor, atol=0., rtol=0.)
            resumed.save_model(directory)
            reloaded = fixture('torch')
            reloaded.load_model(directory)
            options = dict(num_repeat=1, training=False, L=3, return_mean=False, batch_size_inference=8)
            samples = resumed.get_denoised_data(**options)
            restored = reloaded.get_denoised_data(**options)
            self.assertEqual(samples.shape, (17, 3, 15))
            np.testing.assert_array_equal(samples, restored)


@unittest.skipUnless(HAS_TORCH and HAS_TF, 'requires both backends')
class ParityTests(unittest.TestCase):
    def setUp(self):
        import tensorflow as tf

        placement = tf.device('/CPU:0')
        placement.__enter__()
        self.addCleanup(placement.__exit__, None, None, None)

    def test_fixed_weights_loss_gradient_and_adam_update(self):
        import tensorflow as tf
        import torch
        from scVAEIT._torch_backend import adamw_step
        from scVAEIT._torch_checkpoint import copy_weights, weight_pairs

        torch.set_num_threads(2)
        reset_random_seeds(17, 'tensorflow')
        reference = fixture('tensorflow')
        candidate = fixture('torch')
        epsilon = np.random.default_rng(11).normal(size=(17, 2, 4)).astype(np.float32)

        class FixedNormal(tf.keras.layers.Layer):
            def call(self, mean, log_var):
                return tf.clip_by_value(mean + tf.exp(0.5 * log_var) * tf.constant(epsilon), -1e6, 1e6)

        reference.vae.encoder.sampling = FixedNormal()
        m = reference.masks.numpy()
        m[1::3, 1::2] = 1.
        tf_mask = tf.convert_to_tensor(m)
        torch_mask = torch.from_numpy(m)
        torch_epsilon = torch.from_numpy(epsilon)
        reference.vae(reference.data, tf_mask, reference.batches, reference.conditions, L=2, training=False)
        copy_weights(reference.vae, candidate.vae)
        for zero_out in (False, True):
            for reconstruct in (False, True):
                expected = reference.vae._predict_batch(reference.data, reference.batches, tf_mask == 0.,
                                                        tf.constant(zero_out), tf.constant(2), tf.constant(False), reconstruct)
                actual = candidate.vae.predict_batch(candidate.data, candidate.batches, torch_mask == 0.,
                                                     zero_out, 2, False, reconstruct, torch_epsilon)
                np.testing.assert_allclose(actual.detach().numpy(), expected.numpy(), atol=2e-6, rtol=2e-6)

        tf_optimizer = tf.keras.optimizers.AdamW(learning_rate=3e-4, weight_decay=1e-4)
        torch_optimizer = torch.optim.AdamW(candidate.vae.parameters(), lr=3e-4, weight_decay=1e-4)
        with tf.GradientTape() as tape:
            expected = reference.vae(reference.data, tf_mask, reference.batches, reference.conditions,
                                     gamma=0.5, L=2, training=True)
            total = tf.reduce_sum(expected)
        gradients = tape.gradient(total, reference.vae.trainable_weights, unconnected_gradients=tf.UnconnectedGradients.ZERO)
        actual = candidate.vae(candidate.data, torch_mask, candidate.batches, candidate.conditions,
                               gamma=0.5, L=2, training=True, epsilon=(torch_epsilon,) * 3)
        actual.sum().backward()
        np.testing.assert_allclose(actual.detach().numpy(), tf.stack(expected).numpy(), atol=3e-5, rtol=3e-6)
        by_variable = {id(var): grad for var, grad in zip(reference.vae.trainable_weights, gradients)}
        for variable, parameter, transpose in weight_pairs(reference.vae, candidate.vae):
            if id(variable) not in by_variable:
                continue
            reference_gradient = torch.from_numpy(by_variable[id(variable)].numpy())
            if transpose:
                reference_gradient = reference_gradient.T.contiguous()
            gradient = parameter.grad if parameter.grad is not None else torch.zeros_like(parameter)
            torch.testing.assert_close(gradient, reference_gradient, atol=7e-5, rtol=5e-5)
            # Feed the same gradients to both optimizers to isolate their update rules.
            parameter.grad = reference_gradient
        tf_optimizer.apply_gradients(zip(gradients, reference.vae.trainable_weights))
        adamw_step(torch_optimizer, 1)
        after_step = fixture('torch')
        copy_weights(reference.vae, after_step.vae)
        for name, value in after_step.vae.state_dict().items():
            torch.testing.assert_close(candidate.vae.state_dict()[name], value, atol=4e-6, rtol=4e-6, msg=name)

    def test_import_tensorflow_checkpoint(self):
        reference = fixture('tensorflow')
        reference.train(num_epoch=1, batch_size=8)
        candidate = fixture('torch')
        with tempfile.TemporaryDirectory() as directory:
            reference.save_model(directory)
            candidate.load_tensorflow_checkpoint(directory)
        options = dict(num_repeat=1, batch_size_inference=8, training=False)
        np.testing.assert_allclose(candidate.get_latent_z(**options), reference.get_latent_z(**options), atol=2e-6, rtol=2e-6)
