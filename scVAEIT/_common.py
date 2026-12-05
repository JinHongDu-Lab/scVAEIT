import os
import random
from importlib.util import find_spec

import numpy as np


def resolve_backend(backend=None):
    """Select the installed backend, preferring TensorFlow when both are available."""
    backend = backend or os.environ.get('SCVAEIT_BACKEND')
    if backend is None:
        backend = 'tensorflow' if find_spec('tensorflow') is not None else 'torch'
    if backend not in ('tensorflow', 'torch'):
        raise ValueError("backend must be 'tensorflow' or 'torch'")
    if find_spec(backend) is None:
        raise ImportError(f"Install the selected backend with pip install 'scVAEIT[{backend}]'.")
    return backend


def reset_random_seeds(seed, backend=None):
    """Seed NumPy, Python, and the selected backend."""
    seed = int(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    random.seed(seed)
    if resolve_backend(backend) == 'tensorflow':
        import tensorflow as tf
        tf.random.set_seed(seed)
    else:
        import torch
        torch.manual_seed(seed)


def check_arr_type(arr, dtype):
    if np.isscalar(arr):
        arr = np.array([arr], dtype=dtype)
    else:
        arr = np.array(arr, dtype=dtype)
    return arr


class Early_Stopping():
    '''
    The early-stopping monitor.
    '''
    def __init__(self, warmup=0, patience=10, tolerance=1e-3,
            relative=False, is_minimize=True):
        self.warmup = warmup
        self.patience = patience
        self.tolerance = tolerance
        self.is_minimize = is_minimize
        self.relative = relative

        self.step = 0
        self.best_step = 0
        self.best_metric = np.inf

        if not self.is_minimize:
            self.factor = -1.0
        else:
            self.factor = 1.0

    def __call__(self, metric):
        self.step += 1

        if self.step < self.warmup:
            return False
        elif (self.best_metric==np.inf) or \
                (self.relative and (self.best_metric-metric)/self.best_metric > self.tolerance) or \
                ((not self.relative) and self.factor*metric<self.factor*self.best_metric-self.tolerance):
            self.best_metric = metric
            self.best_step = self.step
            return False
        elif self.step - self.best_step>self.patience:
            print('Best Epoch: %d. Best Metric: %f.'%(self.best_step, self.best_metric))
            return True
        else:
            return False
