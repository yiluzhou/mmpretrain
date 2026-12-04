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

There are three ways to set it up; pick one:

- [Conda](#conda): an environment managed by Conda, which can also provide
  the CUDA toolkit.
- [uv](#uv): a virtual environment in the MMPretrain folder, managed by
  [uv](https://docs.astral.sh/uv/); needs a CUDA toolkit on the system.
- [Docker](#docker): an image with everything built in; only Docker and the
  NVIDIA driver are needed on the host.

### Before you start

- **Operating system:** Linux, or Windows through WSL2. The steps were tested
  on Ubuntu under WSL2.
- **GPU and driver:** an NVIDIA GPU of compute capability 7.5 or newer
  (Turing, RTX 20 series, and later; CUDA 13 no longer supports older GPUs)
  and an NVIDIA driver for CUDA 13 (release 580 or newer). Check with
  `nvidia-smi --query-gpu=name,compute_cap --format=csv`. Under WSL2, install
  the driver on Windows only.
- **Tools (Conda and uv):** `git` and a C++ compiler (`sudo apt install build-essential` on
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

### Docker

Only Docker and the NVIDIA driver are needed on the host; MMEngine, MMCV and
MMPretrain are built inside the image.

**1. Docker with GPU access.** Install Docker Engine
([guide](https://docs.docker.com/engine/install/)) and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
On Ubuntu, including Docker Engine inside WSL2:

```shell
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Docker Desktop for Windows supports GPUs through WSL2 without the toolkit.
Check that containers see the GPU:

```shell
docker run --rm --gpus all ubuntu nvidia-smi -L
```

**2. Build the image.** The [Dockerfile](https://github.com/yiluzhou/mmpretrain/blob/optimize-2026/docker/Dockerfile)
starts from the official PyTorch image (PyTorch 2.15.0, CUDA 13.4, cuDNN 9,
Python 3.12) and builds the branches from GitHub inside it:

```shell
git clone -b optimize-2026 https://github.com/yiluzhou/mmpretrain.git
cd mmpretrain
docker build -t mmpretrain --build-arg TORCH_CUDA_ARCH_LIST=8.6 docker/
```

| Build argument         | Default                             | Meaning                                                                                            |
| ---------------------- | ----------------------------------- | -------------------------------------------------------------------------------------------------- |
| `TORCH_CUDA_ARCH_LIST` | `7.5 8.0 8.6 8.9 9.0 10.0 12.0+PTX` | GPUs to compile MMCV for. One value builds much faster; the default runs on every CUDA 13 GPU.     |
| `PYTORCH`, `CUDA`      | `2.15.0`, `13.4`                    | Base image `pytorch/pytorch:${PYTORCH}-cuda${CUDA}-cudnn9-devel`, for example `2.10.0` and `13.0`. |
| `FORK`                 | `https://github.com/yiluzhou`       | Where the repositories are cloned from.                                                            |
| `MMPRETRAIN_BRANCH`    | `optimize-2026`                     | Branch of MMPretrain.                                                                              |
| `BRANCH`               | `optimize-2026`                     | Branch of MMEngine and MMCV.                                                                       |

The image is built from the branches on GitHub, not from your local files;
rebuild with `--no-cache` to pick up new commits.

**3. Run a container** with the GPU, your data and a folder for results:

```shell
docker run --gpus all --shm-size=8g -it \
    -v /path/to/datasets:/mmpretrain/data \
    -v $PWD/work_dirs:/mmpretrain/work_dirs \
    -v $HOME/.cache/torch:/root/.cache/torch \
    mmpretrain
```

- Your datasets appear under `data/` in the MMPretrain folder, where the
  configs look for them (for example `data/imagenet`), or point a config's
  `data_root` at `data/<your folder>`.
- `work_dirs` receives checkpoints and logs. Files written from the
  container belong to `root`; `sudo chown -R $USER work_dirs` takes them over.
- `--shm-size=8g` gives the data loader workers enough shared memory;
  without it, training with several workers can fail with a bus error.
- The `.cache/torch` mount keeps downloaded checkpoints between containers.

The container opens a shell in `/mmpretrain`, where you run the
[check below](#check-the-installation) and the training tools, for example
`python tools/train.py configs/resnet/resnet50_8xb32_in1k.py --amp --channels-last`
(see [Training speed and memory](./user_guides/train.md#training-speed-and-memory)
for the options). The image
includes albumentations; add other extras with `pip install` inside the
container.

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
[Train and test](./user_guides/train.md), and deploy it with ONNX Runtime
or TensorRT as described in [Deploy](./user_guides/deploy.md).

### Edit MMPretrain and train from your own folder

The Conda and uv steps install MMPretrain in editable mode (`-e`): Python
loads MMPretrain from the cloned folder, so changes to its code (a new data
augmentation, a model, a loss) take effect the next time you start
training, without reinstalling. Only MMPretrain needs to be installed this
way; MMEngine and MMCV stay as installed above. A typical layout keeps the
clone in your project folder:

```text
my_project/
├── mmpretrain/        # your clone of MMPretrain, edited as you like
├── my_config.py       # your configs
└── data/              # your datasets (or a link to them)
```

**1. Install the clone in editable mode.** For a clone in another place
than the steps above, activate the environment and install it from there:

```shell
cd my_project
git clone -b optimize-2026 https://github.com/yiluzhou/mmpretrain.git
pip install --no-build-isolation -e mmpretrain
# in a uv environment:
# uv pip install --no-build-isolation -e mmpretrain
```

This replaces any MMPretrain installed in the environment before, editable
or not (also one installed as a dependency of MMPose). An environment holds
one MMPretrain: to work on two clones at the same time, use one environment
for each. Check which copy Python loads:

```shell
cd ~   # any folder except my_project, see below
python -c "import mmpretrain; print(mmpretrain.__file__)"
# /home/me/my_project/mmpretrain/mmpretrain/__init__.py
```

Import MMPretrain in Python started outside `my_project`, the folder that
directly contains the clone. Started in `my_project` (`python -c ...`, the
interactive prompt, or a script saved in `my_project`), Python takes the
clone's top-level `mmpretrain` folder for the package: `mmpretrain.__file__`
prints `None` and MMPretrain does not work. The tools are not affected:
`python mmpretrain/tools/train.py` works from `my_project`, because Python looks
for packages in the script's folder, not in the current one. To also run
your own scripts in `my_project`, install the clone with
`pip install --no-build-isolation -e mmpretrain --config-settings editable_mode=compat`
instead, which puts the clone's folder on Python's path.

**2. Change the code.** Edits to existing files take effect directly. A new
module has to be imported somewhere so that its classes are registered,
usually in the `__init__.py` of its folder. For example, a new transform in
`mmpretrain/mmpretrain/datasets/transforms/my_transforms.py`:

```python
from mmcv.transforms import BaseTransform

from mmpretrain.registry import TRANSFORMS


@TRANSFORMS.register_module()
class MyTransform(BaseTransform):

    def transform(self, results):
        ...
        return results
```

and in `mmpretrain/mmpretrain/datasets/transforms/__init__.py`, add
`from .my_transforms import MyTransform` and `'MyTransform'` to `__all__`.
Configs can then use `dict(type='MyTransform')`. Without the import,
training fails with a `KeyError` saying that `MyTransform` is not in the
transform registry.

**3. Train.** Run the clone's tools from your folder:

```shell
cd my_project
python mmpretrain/tools/train.py my_config.py
# or with the full path, from any folder:
python /home/me/my_project/mmpretrain/tools/train.py my_config.py
```

- `_base_` paths in a config are relative to the config file, so
  `my_project/my_config.py` can start from a config of the clone:
  `_base_ = ['mmpretrain/configs/resnet/resnet50_8xb32_in1k.py']`.
- Relative dataset paths such as `data_root='data/imagenet'`, and the
  default output folder `work_dirs/<config name>`, are relative to the
  folder you run the command in (`my_project` above), not to the clone.
- Running `python /path/to/mmpretrain/tools/train.py` does not by itself
  make Python use that clone: Python loads the MMPretrain that is installed
  in the environment. If MMPretrain was installed without `-e` (for example
  from a `git+https://` URL, as the MMPose instructions do), your changes
  are ignored until you install the clone as in step 1.

Reinstall (step 1 again) only after moving or renaming the clone's folder
or changing `setup.py` or the `requirements/` files; `git pull` and
switching branches need no reinstall.

**Docker.** The image installs MMPretrain in editable mode from
`/mmpretrain`. Mount your clone over it, and the container uses your code:

```shell
docker run --gpus all --shm-size=8g -it \
    -v /path/to/my_project/mmpretrain:/mmpretrain \
    -v /path/to/datasets:/mmpretrain/data \
    -v /path/to/my_project:/project \
    mmpretrain
# inside the container
python tools/train.py /project/my_config.py --work-dir /project/work_dirs/my_config
```

Training works with that alone. Model names (such as `resnet18_8xb32_in1k`
in `get_model` or `demo/image_demo.py`) also need the links that the
install creates in the clone; run
`pip install --no-deps --no-build-isolation -e .` once in the container to
make them. The links then belong to `root` on the host.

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
