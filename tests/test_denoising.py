import io
import importlib.util
import logging
import unittest

import numpy as np

from scVAEIT import VAEIT, reset_random_seeds


def make_model():
    data = np.random.default_rng(17).normal(3, 1, size=(17, 4)).astype(np.float32)
    masks = np.zeros_like(data)
    masks[::2, 0] = -1
    data[masks == -1] = 0
    config = dict(dimensions=[8], dim_latent=2, dim_block_embed=3,
                  dim_block_enc=[6], dim_block_dec=[6], skip_conn=True)
    return VAEIT(config, data, masks, backend='tensorflow')


@unittest.skipUnless(importlib.util.find_spec('tensorflow'), 'requires TensorFlow')
class TestDenoising(unittest.TestCase):
    def setUp(self):
        import tensorflow as tf

        reset_random_seeds(17, 'tensorflow')
        self.log = io.StringIO()
        handler = logging.StreamHandler(self.log)
        logger = tf.get_logger()
        logger.addHandler(handler)
        self.addCleanup(logger.removeHandler, handler)

    def test_denoising_reuses_graph_with_varying_batch_and_sample_counts(self):
        model = make_model()
        model.train(num_epoch=1, batch_size=8)
        # The GPU optimizer can trace while training initializes its state.
        self.log.seek(0)
        self.log.truncate()
        model.get_denoised_data(L=1, batch_size_inference=8, num_repeat=1)
        predict = model.vae._predict_batch
        initial_traces = predict.experimental_get_tracing_count()
        for L, batch_size, training in ((2, 8, True), (5, 5, True),
                                         (10, 7, False), (50, 256, False)):
            result = model.get_denoised_data(L=L, batch_size_inference=batch_size,
                                             num_repeat=1, training=training)
            self.assertEqual(result.shape, model.data.shape)
            self.assertTrue(np.isfinite(result).all())
            self.assertEqual(predict.experimental_get_tracing_count(), initial_traces)
        self.assertNotIn('triggered tf.function retracing', self.log.getvalue())

    def test_denoising_several_fresh_models(self):
        for _ in range(6):
            model = make_model()
            model.get_denoised_data(L=3, batch_size_inference=8, num_repeat=1)
        self.assertNotIn('triggered tf.function retracing', self.log.getvalue())
