[![PyPI](https://img.shields.io/pypi/v/scVAEIT?label=pypi&color=orange)](https://pypi.org/project/scVAEIT)
[![PyPI-Downloads](https://img.shields.io/pepy/dt/scVAEIT?color=green)](https://pepy.tech/project/scVAEIT)

# Variational autoencoder for multimodal mosaic integration and transfer learning

This repository contains implementations of *scVAEIT* for integration and imputation of multi-modal datasets. 
*scVAEIT* (Variational autoencoder for multimodal single-cell mosaic integration and transfer learning) was originally proposed by [[Du22]](#references) for single-cell genomics data.
*scVAEIT* is a deep generative model based on a variational autoencoder (VAE) with masking strategies, which can integrate and impute multi-modal single-cell data, such as single-cell DOGMA-seq, CITE-seq, and ASAP-seq data. 
*scVAEIT* has also been extended to impute single-cell proteomic data in [[Moon24]](#references), though it is also applicable to other types of data.
*scVAEIT* is implemented in Python, and an R wrapper is also available.

For `R` users, `reticulate` can be used to call `scVAEIT` from `R`.
The documentation and tutorials using both `Python` and `R` are available at [scvaeit.readthedocs.io](https://scvaeit.readthedocs.io/en/latest/).

Check out the example folder for illustrations of how to use *scVAEIT*:

Example | Language | Notebooks
---|---|---
Imputation of ADT | ![Python Badge](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=fff&style=flat-square) | [`imputation_1modality.ipynb`](https://github.com/jinhongdu-lab/scVAEIT/blob/main/docs/source/tutorial/python/imputation_1modality.ipynb)
Imputation of RNA and ADT | ![Python Badge](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=fff&style=flat-square) | [`imputation_2modalities.ipynb`](https://github.com/jinhongdu-lab/scVAEIT/blob/main/docs/source/tutorial/python/imputation_2modalities.ipynb)
Integration of RNA, ADT, and peaks | ![Python Badge](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=fff&style=flat-square) | [`integration_3modalities.ipynb`](https://github.com/jinhongdu-lab/scVAEIT/blob/main/docs/source/tutorial/python/integration_3modalities.ipynb)
Imputation of RNA | ![R Badge](https://img.shields.io/badge/R-276DC3?logo=r&logoColor=fff&style=flat-square) | [`imputation_scRNAseq.ipynb`](https://github.com/jinhongdu-lab/scVAEIT/blob/main/docs/source/tutorial/R/imputation_scRNAseq.ipynb)
Imputation of peptides | ![R Badge](https://img.shields.io/badge/R-276DC3?logo=r&logoColor=fff&style=flat-square) | [`imputation_peptide.ipynb`](https://github.com/jinhongdu-lab/scVAEIT/blob/main/docs/source/tutorial/R/imputation_peptide.ipynb)



For preparing your own data to run scVAEIT, please read about:

Example | Language | Notebooks
---|---|---
Prepare input data | ![Python Badge](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=fff&style=flat-square) | [`prepare_data_input.ipynb`](https://github.com/jinhongdu-lab/scVAEIT/blob/main/docs/source/tutorial/python/prepare_data_input.ipynb)


## Reproducibility Materials
The code for reproducing results in the paper [[Du22]](#references) can be found in the folder `Reproducibility materials`.
The large preprocessed dataset that contains DOGMA-seq, CITE-seq, and ASAP-seq data from GSE156478 can be accessed through [Google Drive](https://drive.google.com/drive/folders/19bzIGKex9Cwoy3ZWXra6D2hvqDtZOvfB?usp=drive_link).




## Installation

scVAEIT 2.0.0 offers TensorFlow and PyTorch as optional dependencies.
Once 2.0.0 is on PyPI, choose the extra for your backend.

**TensorFlow**

```bash
python -m pip install 'scVAEIT[tensorflow]>=2.0.0'
```

**PyTorch**

```bash
python -m pip install 'scVAEIT[torch]>=2.0.0'
```

Use `[tensorflow,torch]` to install both in the same environment. A bare
scVAEIT 2.0.0 install assumes you already have a compatible backend.
If you used `pip install scVAEIT` with 1.x and want to keep using TensorFlow,
choose the `tensorflow` extra when upgrading.

The TensorFlow extra requires TensorFlow 2.15.x and TensorFlow Probability
0.23.0.

### Install from a checkout

Before 2.0.0 is published, run the corresponding command from the root of a
checkout containing the 2.0.0 code.

| Backend | Command |
| --- | --- |
| TensorFlow | `python -m pip install '.[tensorflow]'` |
| PyTorch | `python -m pip install '.[torch]'` |

### NVIDIA GPU on Linux

Start in a Python 3.11 environment on a machine with an NVIDIA driver that
supports the CUDA version used by your backend.

**TensorFlow**

Install TensorFlow 2.15.1 with its CUDA 12.2 user-space libraries.
The scVAEIT extra installs the matching TensorFlow Probability 0.23.0.
This combination was tested on an NVIDIA H800.

```bash
python -m pip install 'scVAEIT[tensorflow]>=2.0.0' 'tensorflow[and-cuda]==2.15.1'
python -c 'import tensorflow as tf; gpus = tf.config.list_physical_devices("GPU"); print(gpus); assert gpus'
```

**PyTorch**

Install a [PyTorch CUDA build](https://pytorch.org/get-started/locally/) whose
CUDA version your driver supports, then install the scVAEIT extra. The H800
notebook runs used PyTorch 2.5.1 with CUDA 12.1.

```bash
python -m pip install 'torch==2.5.1' --index-url https://download.pytorch.org/whl/cu121
python -m pip install 'scVAEIT[torch]>=2.0.0'
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
```

From a 2.0.0 checkout, use `'.[tensorflow]'` or `'.[torch]'` in place of the
named scVAEIT requirement in these commands.

### Select a backend

TensorFlow is the default when installed. Otherwise, scVAEIT uses PyTorch.
Set `SCVAEIT_BACKEND=torch` or `SCVAEIT_BACKEND=tensorflow` in the shell before
starting Python, R, or Jupyter to select the backend for that session.

In Python, pass `backend="torch"` or `backend="tensorflow"` to
`VAEIT(config, data, masks, ...)` and use the same value in
`reset_random_seeds()`. An explicit backend takes precedence over
`SCVAEIT_BACKEND`. The R wrapper accepts the same `backend` argument in
`vae()` and uses it for seeding. With PyTorch, scVAEIT uses CUDA when
available and CPU otherwise. Pass `device="cpu"` to run on the CPU explicitly.

### Convert TensorFlow checkpoints

In an environment with both backends, construct the PyTorch model with the
configuration and preprocessing used for the original checkpoint. Import its
weights and normalization statistics, then save a native PyTorch checkpoint.

```python
model = VAEIT(config, data, masks, backend="torch")
model.load_tensorflow_checkpoint("result/tensorflow/checkpoint")
model.save_model("result/torch/checkpoint")
```

Pass the same dataset IDs, covariates, and conditions if the original model
used them. Conversion transfers the inference state. Start a new optimizer
when training from converted weights. The historical paper demo includes a
separate archived TensorFlow model and checkpoint.

### Local Python and R development

From the repository root, create and activate the environment for your
backend. Each environment installs the checkout in editable mode and includes
Python and R notebook support. Use a Conda environment location without
spaces so R can start.

**TensorFlow**

```bash
conda env create --file environment.yml
conda activate scvaeit-tf
```

**PyTorch**

```bash
conda env create --file environment-torch.yml
conda activate scvaeit-torch
```

In the activated environment, point `reticulate` to its Python interpreter
and register the notebook kernels.

```bash
export RETICULATE_PYTHON="$CONDA_PREFIX/bin/python"
python -m ipykernel install --sys-prefix --name scvaeit-python --display-name "Python (scVAEIT)"
Rscript -e 'IRkernel::installspec(sys_prefix = TRUE, name = "scvaeit-r", displayname = "R (scVAEIT)")'
Rscript -e 'reticulate::py_config()'
```

Start Jupyter from the activated environment. Select the scVAEIT kernel for
the notebook's language and run the notebook from its own directory.

### Tests

From the repository root, run these checks in the activated `scvaeit-tf` environment.

```bash
python -m unittest discover -s tests -v
RETICULATE_PYTHON="$(command -v python)" Rscript tests/smoke_reticulate.R \
  docs/source/tutorial/R/R_wrapper.R
```

The PyTorch and backend parity tests also require the `torch` extra. GitHub
Actions runs the full Python suite on Linux and macOS for pull requests and
pushes to `main`. CI builds the source distribution and wheel, tests the
installed wheel with both backends, and checks the R wrapper on Linux.

The code is only tested on Linux and MacOS. If you are using Windows, installing the dependencies `pip` instead of `conda` is more convenient.



# References


- [Du22] Du, J. H., Cai, Z., & Roeder, K. (2022). Robust probabilistic modeling for single-cell multimodal mosaic integration and imputation via scVAEIT. Proceedings of the National Academy of Sciences, 119(49), e2214414119.
- [Moon24] Moon, H., Du, J. H., Lei, J., & Roeder, K. (2024). Augmented Doubly Robust Post-Imputation Inference for Proteomic data. bioRxiv, 2024-03.
