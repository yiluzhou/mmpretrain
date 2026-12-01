# Python 3.13+ and PyTorch 2.10+ (optimize-2026 branch)

The `optimize-2026` branch trains faster and with less reserved GPU memory
than `modernize-2026`, with the same results; see
[Training speed and memory](./user_guides/train.md#training-speed-and-memory).
Like `modernize-2026` it runs on Python 3.13 and 3.14, PyTorch 2.10 to
2.15, CUDA 13, NumPy 2 and albumentations 2. The released MMEngine and MMCV
packages do not support this stack, and MMCV publishes no wheels for it, so
both are built from their `optimize-2026` branches. The sections further
down describe the older stack and do not apply to this branch.

Tested combinations (Linux, RTX 3090):

| Python | PyTorch | torchvision | CUDA |
| ------ | ------- | ----------- | ---- |
| 3.13   | 2.15.0  | 0.29.2      | 13.4 |

Checked against MMPretrain 1.2.0 on Python 3.9 and PyTorch 2.0:

- Eight released ImageNet-1k models (ResNet-50, Swin-T, ConvNeXt-T,
  EfficientNet-B0, MobileNetV3-L, DeiT-S, ViT-B/16 at 384 px, RegNetX-1.6GF)
  give the same top-1 accuracy on the ImageNet classes of Imagenette; at
  most 1 of 3925 images changes its top-1 class.
- Image classification training reaches the same accuracy (two seeds each,
  differences within the seed-to-seed spread): ResNet-18 on CIFAR-10 from
  scratch (93.3 %), ResNet-50 on Imagenette from scratch (86 %), and
  Swin-T, ConvNeXt-T with EMA and EfficientNet-B0 fine-tuned on Imagenette
  as an image folder (99.6 to 99.7 %).
- The multimodal models give the same captions, answers and boxes (with
  Transformers 4, see below).

### Before you start

- **Operating system:** Linux, or Windows through WSL2. The steps were tested
  on Ubuntu under WSL2.
- **GPU and driver:** an NVIDIA GPU of compute capability 7.5 or newer
  (Turing, RTX 20 series, and later; CUDA 13 no longer supports older GPUs)
  and an NVIDIA driver for CUDA 13 (release 580 or newer). Check with
  `nvidia-smi --query-gpu=name,compute_cap --format=csv`. Under WSL2, install
  the driver on Windows only.
- **Tools:** `git` and a C++ compiler (`sudo apt install build-essential` on
  Ubuntu), and a CUDA 13 toolkit for compiling MMCV's CUDA operators, which
  takes 10 to 30 minutes.

`TORCH_CUDA_ARCH_LIST` sets the GPU architectures MMCV compiles for. Use your
GPU's compute capability, for example `7.5` (RTX 20 series, T4), `8.0`
(A100), `8.6` (RTX 30 series), `8.9` (RTX 40 series, L4), `9.0` (H100) or
`12.0` (RTX 50 series); several values separated by spaces build for each.

### Conda

```shell
conda create --name mmpretrain python=3.13 -y
conda activate mmpretrain

# a CUDA 13 toolkit for compiling MMCV, from Conda or one on the system
conda install -y cuda-toolkit=13.4
export CUDA_HOME=$CONDA_PREFIX

pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu134
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"

export TORCH_CUDA_ARCH_LIST="8.6"   # your GPU
export MAX_JOBS=8                    # parallel compile jobs; lower it if memory runs out
pip install -U pip setuptools wheel ninja numpy opencv-python-headless
pip install "mmengine @ git+https://github.com/yiluzhou/mmengine.git@optimize-2026"
FORCE_CUDA=1 pip install --no-build-isolation -v "mmcv @ git+https://github.com/yiluzhou/mmcv.git@optimize-2026"

git clone -b optimize-2026 https://github.com/yiluzhou/mmpretrain.git
cd mmpretrain
pip install --no-build-isolation -e .
```

The PyTorch check should print `2.15.0+cu134 13.4 True`. To use a CUDA
toolkit installed on the system instead of Conda's, skip the
`conda install` line and set `CUDA_HOME` to it (for example
`/usr/local/cuda-13.4`) and add `$CUDA_HOME/bin` to `PATH`. The toolkit's
major version must be 13; another minor version also works.

### uv

With a CUDA 13 toolkit installed on the system:

```shell
export CUDA_HOME=/usr/local/cuda-13.4   # or wherever your toolkit is
export PATH=$CUDA_HOME/bin:$PATH

git clone -b optimize-2026 https://github.com/yiluzhou/mmpretrain.git
cd mmpretrain
uv venv --python 3.13
source .venv/bin/activate

uv pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu134
export TORCH_CUDA_ARCH_LIST="8.6"   # your GPU
export MAX_JOBS=8
uv pip install setuptools wheel ninja numpy opencv-python-headless
uv pip install "mmengine @ git+https://github.com/yiluzhou/mmengine.git@optimize-2026"
FORCE_CUDA=1 uv pip install --no-build-isolation -v "mmcv @ git+https://github.com/yiluzhou/mmcv.git@optimize-2026"
uv pip install --no-build-isolation -e .
```

### Optional extras

```shell
pip install albumentations     # the Albumentations transform
pip install timm               # TimmClassifier
pip install "transformers>=4.28.0,<5" pycocotools   # multimodal models
```

Use `uv pip` instead of `pip` in a uv environment.

The multimodal models (BLIP, BLIP-2, OFA, Chinese CLIP, LLaVA, MiniGPT-4,
Flamingo, Otter, RAM) need Transformers 4 (4.36 and 4.57 tested). Transformers
5 changed the internals they use: with it installed, MMPretrain still works
for every other task, and building a multimodal model raises an error that
asks for Transformers 4. `HuggingFaceClassifier` works with both.

### Check the installation

```shell
python demo/image_demo.py demo/demo.JPEG resnet18_8xb32_in1k --device cuda
```

prints the predicted class of the demo image (`water snake`). Then train a
classifier on your own images as described in
[Train and test](./user_guides/train.md).

# Prerequisites

In this section we demonstrate how to prepare an environment with PyTorch.

MMPretrain works on Linux, Windows and macOS. It requires Python 3.7+, CUDA 10.2+ and PyTorch 1.8+.

```{note}
If you are experienced with PyTorch and have already installed it, just skip this part and jump to the [next section](#installation). Otherwise, you can follow these steps for the preparation.
```

**Step 1.** Download and install Miniconda from the [official website](https://docs.conda.io/en/latest/miniconda.html).

**Step 2.** Create a conda environment and activate it.

```shell
conda create --name openmmlab python=3.8 -y
conda activate openmmlab
```

**Step 3.** Install PyTorch following [official instructions](https://pytorch.org/get-started/locally/), e.g.

On GPU platforms:

```shell
conda install pytorch torchvision -c pytorch
```

```{warning}
This command will automatically install the latest version PyTorch and cudatoolkit, please check whether they match your environment.
```

On CPU platforms:

```shell
conda install pytorch torchvision cpuonly -c pytorch
```

# Installation

## Best Practices

According to your needs, we support two install modes:

- [Install from source (Recommended)](#install-from-source): You want to develop your own network or new features based on MMPretrain framework. For example, adding new datasets or new backbones. And you can use all tools we provided.
- [Install as a Python package](#install-as-a-python-package): You just want to call MMPretrain's APIs or import MMPretrain's modules in your project.

### Install from source

In this case, install mmpretrain from source:

```shell
git clone https://github.com/open-mmlab/mmpretrain.git
cd mmpretrain
pip install -U openmim && mim install -e .
```

```{note}
`"-e"` means installing a project in editable mode, thus any local modifications made to the code will take effect without reinstallation.
```

### Install as a Python package

Just install with mim.

```shell
pip install -U openmim && mim install "mmpretrain>=1.0.0rc8"
```

```{note}
`mim` is a light-weight command-line tool to setup appropriate environment for OpenMMLab repositories according to PyTorch and CUDA version. It also has some useful functions for deep-learning experiments.
```

## Install multi-modality support (Optional)

The multi-modality models in MMPretrain requires extra dependencies. To install these dependencies, you
can add `[multimodal]` during the installation. For example:

```shell
# Install from source
mim install -e ".[multimodal]"

# Install as a Python package
mim install "mmpretrain[multimodal]>=1.0.0rc8"
```

## Verify the installation

To verify whether MMPretrain is installed correctly, we provide some sample codes to run an inference demo.

Option (a). If you install mmpretrain from the source, just run the following command:

```shell
python demo/image_demo.py demo/demo.JPEG resnet18_8xb32_in1k --device cpu
```

You will see the output result dict including `pred_label`, `pred_score` and `pred_class` in your terminal.

Option (b). If you install mmpretrain as a python package, open your python interpreter and copy&paste the following codes.

```python
from mmpretrain import get_model, inference_model

model = get_model('resnet18_8xb32_in1k', device='cpu')  # or device='cuda:0'
inference_model(model, 'demo/demo.JPEG')
```

You will see a dict printed, including the predicted label, score and category name.

```{note}
The `resnet18_8xb32_in1k` is the model name, and you can use [`mmpretrain.list_models`](mmpretrain.apis.list_models) to
explore all models, or search them on the [Model Zoo Summary](./modelzoo_statistics.md)
```

## Customize Installation

### CUDA versions

When installing PyTorch, you need to specify the version of CUDA. If you are
not clear on which to choose, follow our recommendations:

- For Ampere-based NVIDIA GPUs, such as GeForce 30 series and NVIDIA A100, CUDA 11 is a must.
- For older NVIDIA GPUs, CUDA 11 is backward compatible, but CUDA 10.2 offers better compatibility and is more lightweight.

Please make sure the GPU driver satisfies the minimum version requirements. See [this table](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html#cuda-major-component-versions__table-cuda-toolkit-driver-versions) for more information.

```{note}
Installing CUDA runtime libraries is enough if you follow our best practices,
because no CUDA code will be compiled locally. However if you hope to compile
MMCV from source or develop other CUDA operators, you need to install the
complete CUDA toolkit from NVIDIA's [website](https://developer.nvidia.com/cuda-downloads),
and its version should match the CUDA version of PyTorch. i.e., the specified
version of cudatoolkit in `conda install` command.
```

### Install on CPU-only platforms

MMPretrain can be built for CPU only environment. In CPU mode you can train, test or inference a model.

### Install on Google Colab

See [the Colab tutorial](https://colab.research.google.com/github/mzr1996/mmclassification-tutorial/blob/master/1.x/MMClassification_tools.ipynb).

### Using MMPretrain with Docker

We provide a [Dockerfile](https://github.com/open-mmlab/mmpretrain/blob/main/docker/Dockerfile)
to build an image. Ensure that your [docker version](https://docs.docker.com/engine/install/) >=19.03.

```shell
# build an image with PyTorch 1.12.1, CUDA 11.3
# If you prefer other versions, just modified the Dockerfile
docker build -t mmpretrain docker/
```

Run it with

```shell
docker run --gpus all --shm-size=8g -it -v {DATA_DIR}:/mmpretrain/data mmpretrain
```

## Trouble shooting

If you have some issues during the installation, please first view the [FAQ](./notes/faq.md) page.
You may [open an issue](https://github.com/open-mmlab/mmpretrain/issues/new/choose)
on GitHub if no solution is found.
