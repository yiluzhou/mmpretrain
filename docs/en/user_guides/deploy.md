# Deploy models with MMDeploy (optimize-2026 branch)

This page shows how to convert MMPretrain classifiers to ONNX Runtime and
TensorRT with [MMDeploy](https://github.com/yiluzhou/mmdeploy/tree/optimize-2026),
run them, and compare their speed and predictions with the PyTorch model.
On this branch use the `optimize-2026` branch of MMDeploy, which runs on
the same stack (Python 3.13+, PyTorch 2.10+, CUDA 13) with ONNX Runtime 1.32
(on the CPU and with the CUDA execution provider) and TensorRT 11.5, in FP32,
FP16 and INT8. The released MMDeploy 1.3.1 does not run on this stack. Its `optimize-2026` branch adds opt-in CUDA graphs, which make
TensorRT and ONNX Runtime on the GPU faster at batch 1 (see
[Faster inference](https://github.com/yiluzhou/mmdeploy/blob/optimize-2026/docs/en/02-how-to-run/faster_inference.md)).

MMPretrain has two scripts for it in `tools/deployment/`:

- `convert.py` converts a classifier: it picks MMDeploy's deploy config for
  the backend and precision you choose, and runs MMDeploy's converter.
- `benchmark.py` compares the converted models with the PyTorch model: the
  speed of each, and whether they predict the same classes.

MMDeploy supports the image classifiers of MMPretrain (`ImageClassifier`
with the usual backbones, necks and heads; MMDeploy's
[list](https://github.com/yiluzhou/mmdeploy/blob/optimize-2026/docs/en/04-supported-codebases/mmpretrain.md)),
not the self-supervised and multimodal models.

## Install MMDeploy

Install MMDeploy into the environment where MMPretrain is installed (see
[Get Started](../get_started.md)), so that it uses your MMPretrain, also an
editable clone. Building MMDeploy's custom operators needs a C++ compiler,
CMake, Ninja, `wget`, `unzip` and `zstd`, and its SDK also the OpenCV C++
library. On Ubuntu:

```shell
sudo apt install build-essential cmake ninja-build wget unzip zstd libopencv-dev
```

Without root rights, `pip install cmake ninja` and
`conda install -c conda-forge --override-channels zstd` give the tools.
Conda's OpenCV (`libopencv`) may not install into an environment created as
in the installation guide; then build without the SDK (the Python API and
the scripts below work without it), or set up MMDeploy in its own
environment as described below. With the environment active:

```shell
# ONNX Runtime and TensorRT for Python, and the FP16/INT8 converters
pip install onnx==1.23.2 onnxruntime-gpu==1.32.0 onnxconverter-common==1.16.0 \
    tensorrt-cu13==11.5.0.63 h5py
# CPU only, instead: pip install onnx==1.23.2 onnxruntime==1.32.0 onnxconverter-common==1.16.0 h5py

git clone -b optimize-2026 --recursive https://github.com/yiluzhou/mmdeploy.git
cd mmdeploy
```

Then build MMDeploy's custom operators, and the SDK if you want it, and
install the Python package, as described in MMDeploy's
[Build the custom operators and the SDK](https://github.com/yiluzhou/mmdeploy/blob/optimize-2026/docs/en/get_started.md#build-the-custom-operators-and-the-sdk)
(on a CPU-only machine:
[CPU only](https://github.com/yiluzhou/mmdeploy/blob/optimize-2026/docs/en/get_started.md#cpu-only),
from `get_backend_sdks.sh` on). In short, on a GPU machine:

```shell
PPLCV_CUDA_ARCHS="86" bash tools/scripts/get_backend_sdks.sh ort-gpu trt cudnn pplcv
# set the variables it prints (ONNXRUNTIME_DIR, TENSORRT_DIR, CUDNN_DIR, PPLCV_DIR
# and LD_LIBRARY_PATH), then build the operators and the SDK
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 \
    -DMMDEPLOY_TARGET_DEVICES="cpu;cuda" -DMMDEPLOY_TARGET_BACKENDS="ort;trt" \
    -DONNXRUNTIME_DIR=$ONNXRUNTIME_DIR -DTENSORRT_DIR=$TENSORRT_DIR \
    -DCUDNN_DIR=$CUDNN_DIR -Dpplcv_DIR=$PPLCV_DIR/lib/cmake/ppl \
    -DMMDEPLOY_BUILD_SDK=ON -DMMDEPLOY_BUILD_SDK_PYTHON_API=ON \
    -DMMDEPLOY_BUILD_EXAMPLES=ON -DMMDEPLOY_CODEBASES="mmcls" \
    -DPython_EXECUTABLE=$(which python)
cmake --build build -j 8 && cmake --install build
pip install --no-build-isolation -e .
export PYTHONPATH=$PWD/build/lib:$PYTHONPATH          # the SDK's Python API
export LD_LIBRARY_PATH=$PWD/build/lib:$LD_LIBRARY_PATH
export MMDEPLOY_DIR=$PWD                              # for MMPretrain's scripts
```

`86` is the compute capability of an RTX 30 series GPU; use your GPU's
(`nvidia-smi --query-gpu=compute_cap --format=csv`). MMDeploy's own
installation (Conda, uv or Docker) also works: it installs MMPretrain from
the `modernize-2026` branch; to use your MMPretrain clone in it, run
`pip install --no-build-isolation -e /path/to/mmpretrain` afterwards.

Check it from the MMPretrain folder:

```shell
python -c "import mmdeploy, mmpretrain; print(mmdeploy.__file__, mmpretrain.__file__)"
python -c "import mmdeploy_runtime"   # only with the SDK
```

## Convert a model

```shell
python tools/deployment/convert.py configs/resnet/resnet50_8xb32_in1k.py \
    https://download.openmmlab.com/mmclassification/v0/resnet/resnet50_8xb32_in1k_20210831-ea4938fc.pth \
    --targets ort-fp32 trt-fp16 --work-dir work_dirs/deploy/resnet50
```

| Target        | Backend model                                                           | Runs on  |
| ------------- | ----------------------------------------------------------------------- | -------- |
| `ort-fp32`    | ONNX Runtime, FP32: the same results as PyTorch                         | CPU, GPU |
| `ort-fp16`    | ONNX Runtime, FP16 weights and compute: half the file size              | CPU, GPU |
| `ort-int8`    | ONNX Runtime, static INT8, calibrated on 256 validation images          | CPU      |
| `ort-int8dyn` | ONNX Runtime, dynamic INT8 (weights of MatMul and Gemm), no calibration | CPU      |
| `trt-fp32`    | TensorRT engine, FP32                                                   | GPU      |
| `trt-fp16`    | TensorRT engine, FP16                                                   | GPU      |
| `trt-int8`    | TensorRT engine, INT8, calibrated as `ort-int8`                         | GPU      |

Each target gets a folder in `--work-dir` with the backend model
(`end2end.onnx` or `end2end.engine`), the deploy config the script used
(`deploy_cfg.py`), the files of the SDK (`deploy.json`, `pipeline.json`,
`detail.json`), the conversion log, and `output_pytorch.jpg` and
`output_<backend>.jpg`, which show the prediction of both on the test image.

- `--mmdeploy` (or the variable `MMDEPLOY_DIR`) is the MMDeploy folder;
  without it the script uses the folder of the installed `mmdeploy`.

- The checkpoint can be a file or a URL. The input size comes from the
  config's test pipeline (for example 224 or 384); the TensorRT engines
  take batches of 1 to 8 images.

- TensorRT engines run only on the GPU model and the TensorRT version that
  built them: convert them on the machine that runs them.

- `ort-int8` and `trt-int8` calibrate on the model config's validation
  dataset, which must be there. To calibrate on other images, for example
  your own image folder, pass a config that changes the dataset with
  `--calib-dataset-cfg calib.py`:

  ```python
  _base_ = ['configs/resnet/resnet50_8xb32_in1k.py']
  val_dataloader = dict(
      batch_size=1,
      dataset=dict(
          _delete_=True,
          type='CustomDataset',
          data_root='data/my_images',   # a folder of images, no labels needed
          with_label=False,
          pipeline={{_base_.test_pipeline}}))
  ```

  A few hundred images that look like the ones the model will see are
  enough (ResNet-50 calibrated on 300 Imagenette training images: 85.6 %
  top-1 on Imagenette val, FP32 86.1 %).

- `--deploy-cfg` uses one of your own deploy configs instead (with one
  target); see MMDeploy's [configs/mmpretrain](https://github.com/yiluzhou/mmdeploy/tree/optimize-2026/configs/mmpretrain).

The script runs MMDeploy's `tools/deploy.py`; the command it ran is at the
top of the conversion log.

## Run a converted model

With MMDeploy's Python API, which uses MMPretrain's pre- and
post-processing:

```python
from mmdeploy.apis import inference_model

result = inference_model(
    model_cfg='configs/resnet/resnet50_8xb32_in1k.py',
    deploy_cfg='work_dirs/deploy/resnet50/trt-fp16/deploy_cfg.py',
    backend_files=['work_dirs/deploy/resnet50/trt-fp16/end2end.engine'],
    img='demo/demo.JPEG',
    device='cuda')
print(result[0].pred_label, result[0].pred_score.max())   # a DataSample
```

To run with CUDA graphs, add `backend_config = dict(cuda_graph=True)`
to the deploy config (in `deploy_cfg.py`, or a config that has it as
`_base_`); they apply to the Python API (`inference_model`, `tools/test.py`),
not to the SDK.

With the SDK, without PyTorch at run time (C, C++, C# and Java have the
same API):

```python
import cv2
from mmdeploy_runtime import Classifier

classifier = Classifier('work_dirs/deploy/resnet50/trt-fp16', 'cuda', 0)
for label, score in classifier(cv2.imread('demo/demo.JPEG')):
    print(label, score)   # the top classes, best first
```

MMDeploy's demos do the same from the command line:
`python $MMDEPLOY_DIR/demo/python/image_classification.py cuda work_dirs/deploy/resnet50/trt-fp16 demo/demo.JPEG`,
and `$MMDEPLOY_DIR/build/bin/classifier`.

Evaluate a converted model on a dataset with MMDeploy's `tools/test.py`:

```shell
python $MMDEPLOY_DIR/tools/test.py work_dirs/deploy/resnet50/trt-fp16/deploy_cfg.py \
    configs/resnet/resnet50_8xb32_in1k.py \
    --model work_dirs/deploy/resnet50/trt-fp16/end2end.engine --device cuda
```

and the same model through the SDK, with MMDeploy's SDK deploy config and
the folder of the converted model:

```shell
python $MMDEPLOY_DIR/tools/test.py $MMDEPLOY_DIR/configs/mmpretrain/classification_sdk_dynamic.py \
    configs/resnet/resnet50_8xb32_in1k.py \
    --model work_dirs/deploy/resnet50/trt-fp16 --device cuda
```

MMDeploy measured the accuracy of each backend and precision for several
classifiers in its
[accuracy tables](https://github.com/yiluzhou/mmdeploy/blob/optimize-2026/docs/en/get_started.md#which-precision-to-use):
FP32 and FP16 give the accuracy of PyTorch within 0.1 points.

## Compare speed and predictions with PyTorch

```shell
python tools/deployment/benchmark.py configs/resnet/resnet50_8xb32_in1k.py \
    resnet50_8xb32_in1k_20210831-ea4938fc.pth \
    --work-dir work_dirs/deploy/resnet50 --device cuda --sdk \
    --images data/imagenet/val --num-images 50
```

runs PyTorch FP32, PyTorch with automatic mixed precision (FP16), and every
model converted into `--work-dir` (ONNX Runtime with the CUDA execution
provider on the GPU) on the same images, and prints a table such as:

| Model                 | Network ms (batch 1) | End-to-end ms/img | Same top-1 as PyTorch FP32 / max score difference | SDK ms/img | SDK vs PyTorch FP32 |
| --------------------- | -------------------- | ----------------- | ------------------------------------------------- | ---------- | ------------------- |
| PyTorch FP32          | 7.38                 | 8.99              | 100.0 % / 0.0e+00                                 | -          | -                   |
| PyTorch AMP (FP16)    | 9.88                 | 11.38             | 100.0 % / 2.1e-03                                 | -          | -                   |
| ort-fp32              | 2.61                 | 4.04              | 100.0 % / 2.6e-03                                 | 2.77       | 100.0 % / 1.4e-01   |
| ort-fp32 + CUDA graph | 1.41                 | 2.65              | 100.0 % / 2.6e-03                                 | -          | -                   |
| ort-fp16              | 2.72                 | 4.09              | 100.0 % / 2.1e-03                                 | 2.93       | 100.0 % / 1.4e-01   |
| ort-fp16 + CUDA graph | 1.09                 | 2.35              | 100.0 % / 2.1e-03                                 | -          | -                   |
| trt-fp32              | 1.72                 | 3.09              | 100.0 % / 2.9e-03                                 | 1.83       | 100.0 % / 1.4e-01   |
| trt-fp32 + CUDA graph | 1.52                 | 2.73              | 100.0 % / 2.9e-03                                 | -          | -                   |
| trt-fp16              | 0.85                 | 2.10              | 100.0 % / 1.7e-02                                 | 0.99       | 100.0 % / 1.5e-01   |
| trt-fp16 + CUDA graph | 0.62                 | 1.84              | 100.0 % / 1.7e-02                                 | -          | -                   |
| trt-int8              | 0.96                 | 2.88              | 94.0 % / 3.7e-01                                  | 1.07       | 94.0 % / 3.0e-01    |
| trt-int8 + CUDA graph | 0.51                 | 1.73              | 94.0 % / 3.7e-01                                  | -          | -                   |

- **Network**: the network alone, from the preprocessed input on the device
  to the class scores (batch `--batch-size`, default 1). This is what the
  backends speed up.
- **End-to-end**: from a decoded image to the prediction through the Python
  API (test pipeline, normalization, network, post-processing), per image.
- **SDK** (`--sdk`): the same with the SDK, whose pre- and post-processing
  run in C++.
- **Same top-1 / score difference**: on how many of the `--num-images`
  images the model predicts the same class as PyTorch FP32, and the largest
  difference of a class score.

With `--device cpu`, it compares PyTorch on the CPU with the ONNX Runtime
models on the CPU. `--out results.json` saves the numbers.
`--cuda-graph` also times the GPU backends with CUDA graphs
(`backend_config.cuda_graph=True`).

Measured with this script on an RTX 3090 and an i9-10850K (10 cores, AVX2),
batch 1, 50 Imagenette validation images; times in ms:

<!-- benchmark tables start -->

Network on the GPU, ms per image (ORT CUDA: ONNX Runtime with the CUDA execution provider):

| Model           | PyTorch FP32 | PyTorch AMP | ORT CUDA FP32 | TensorRT FP32 | TensorRT FP16 | TensorRT INT8 |
| --------------- | ------------ | ----------- | ------------- | ------------- | ------------- | ------------- |
| ResNet-50       | 7.38         | 9.88        | 2.61          | 1.72          | 0.85          | 0.96          |
| MobileNetV3-L   | 8.35         | 11.87       | 2.88          | 1.21          | 1.16          |               |
| EfficientNet-B0 | 11.40        | 14.96       | 3.65          | 1.88          | 1.46          |               |
| ConvNeXt-T      | 6.36         | 10.47       | 3.90          | 1.79          | 1.69          |               |
| Swin-T          | 16.55        | 21.14       | 11.02         | 2.08          | 1.50          |               |
| DeiT-S          | 7.04         | 9.83        | 5.02          | 1.88          | 1.19          |               |

Network on the CPU, ms per image:

| Model           | PyTorch FP32 | ORT FP32 | ORT FP16 | ORT INT8 static | ORT INT8 dynamic |
| --------------- | ------------ | -------- | -------- | --------------- | ---------------- |
| ResNet-50       | 35.23        | 17.52    | 17.84    | 10.28           | 17.32            |
| MobileNetV3-L   | 11.73        | 2.58     | 3.13     |                 | 2.39             |
| EfficientNet-B0 | 18.76        | 8.45     | 8.72     |                 | 8.59             |
| ConvNeXt-T      | 37.12        | 25.08    | 30.54    |                 | 20.14            |
| Swin-T          | 45.23        | 34.94    | 36.88    |                 | 27.84            |
| DeiT-S          | 30.48        | 22.18    | 26.46    |                 | 17.79            |

End to end, ms per image (an empty cell: the SDK cannot run the model):

| Model           | PyTorch FP32 (GPU) | TensorRT FP16, Python API | TensorRT FP16, SDK | PyTorch FP32 (CPU) | ORT FP32 (CPU), Python API | ORT FP32 (CPU), SDK |
| --------------- | ------------------ | ------------------------- | ------------------ | ------------------ | -------------------------- | ------------------- |
| ResNet-50       | 8.99               | 2.10                      | 0.99               | 33.30              | 19.94                      | 18.36               |
| MobileNetV3-L   | 10.81              | 3.65                      | 1.36               | 13.72              | 6.35                       | 3.28                |
| EfficientNet-B0 | 12.94              | 3.04                      | 2.13               | 20.16              | 10.78                      | 9.25                |
| ConvNeXt-T      | 9.24               | 4.50                      | 1.84               | 38.21              | 29.13                      | 27.90               |
| Swin-T          | 19.70              | 4.65                      | 1.74               | 45.97              | 36.58                      | 34.66               |
| DeiT-S          | 10.12              | 4.07                      | 1.28               | 29.56              | 26.11                      | 24.49               |

Network on the GPU with CUDA graphs (`--cuda-graph`), ms per image:

| Model           | TensorRT FP16 | + CUDA graph | ORT CUDA FP32 | + CUDA graph |
| --------------- | ------------- | ------------ | ------------- | ------------ |
| ResNet-50       | 0.85          | 0.62         | 2.61          | 1.41         |
| MobileNetV3-L   | 1.16          | 0.43         | 2.88          | 0.72         |
| EfficientNet-B0 | 1.46          | 0.59         | 3.65          | 0.98         |
| ConvNeXt-T      | 1.69          | 0.83         | 3.90          | 1.76         |
| Swin-T          | 1.50          | 0.86         | 11.02         | 2.25         |
| DeiT-S          | 1.19          | 0.89         | 5.02          | 4.49         |

<!-- benchmark tables end -->

What the numbers show:

- **On the GPU, TensorRT FP16 runs the networks 4 to 11 times faster than
  PyTorch FP32** (ResNet-50 0.9 instead of 7.4 ms). At batch 1, PyTorch
  spends most of its time launching GPU kernels from Python, not computing;
  this is also why automatic mixed precision (AMP) is slower than FP32 here.
  ONNX Runtime with the CUDA execution provider is 1.4 to 3 times faster
  than PyTorch. TensorRT INT8 is no faster than FP16 for ResNet-50 on this
  GPU and changes 6 % of its predictions.
- **CUDA graphs make TensorRT FP16 1.3 to 2.7 times faster** at batch 1
  (MobileNetV3-L 0.43 instead of 1.16 ms, ResNet-50 0.62 instead of
  0.85 ms) and ONNX Runtime with CUDA up to 4 times, with the same
  outputs. They do not help ONNX Runtime with DeiT-S, which runs some
  nodes on the CPU.
- **End to end, the SDK is faster than the Python API**, whose image
  pre-processing in Python takes 1.2 to 3.2 ms per image: with TensorRT FP16,
  ResNet-50 takes 1.0 ms per image with the SDK, 2.1 ms with the Python API
  and 9.0 ms with PyTorch.
- **On the CPU, ONNX Runtime FP32 is 1.3 to 4.5 times faster than PyTorch**
  (MobileNetV3-L 2.6 instead of 11.7 ms, ResNet-50 17.5 instead of 35.2 ms,
  Swin-T 34.9 instead of 45.2 ms). FP16 is not faster on the CPU (most x86
  CPUs have no FP16 arithmetic); it only halves the model file.
- **INT8 on the CPU:** static INT8 makes ResNet-50 1.7 times faster than FP32
  (top-1 86.0 instead of 86.1 % on Imagenette, from MMDeploy's tables);
  dynamic INT8 makes the transformers and ConvNeXt 1.25 times faster
  at a loss of at most 0.3 points. Static INT8 does not suit EfficientNet
  and MobileNet (MMDeploy's tables).
- **FP32 backends predict the same classes as PyTorch**, with scores within
  0.005; FP16 within 0.02.
- **The SDK is as accurate as the Python API, except where the config
  resizes with Pillow**: the SDK's C++ pre-processing resizes with OpenCV
  and has no Pillow resize. Top-1 on Imagenette (TensorRT FP16, MMDeploy's
  `tools/test.py`), SDK and Python API: ResNet-50 86.06 and 86.04 %,
  EfficientNet-B0 85.76 and 85.76 %, and with Pillow resize in the config,
  MobileNetV3-L 89.53 and 88.23 %, DeiT-S 87.11 and 87.54 %. Its class
  scores are not those of PyTorch (0.06 to 0.14 apart on the images above,
  up to 0.3 with Pillow resize), because its pre-processing does not give
  exactly the same pixels. For models that resize with Pillow, check the
  SDK's accuracy on your data.

## Which backend to use

| Your situation                              | Use                                                                       |
| ------------------------------------------- | ------------------------------------------------------------------------- |
| NVIDIA GPU, lowest latency                  | TensorRT FP16 (`trt-fp16`) with the SDK (C++ or Python)                   |
| NVIDIA GPU, Python API, batch 1             | `trt-fp16` with `backend_config = dict(cuda_graph=True)`                  |
| Predictions must match PyTorch              | `ort-fp32` or `trt-fp32` with the Python API                              |
| CPU, CNNs such as ResNet                    | `ort-int8` (static) after checking accuracy on your data, else `ort-fp32` |
| CPU, transformers and ConvNeXt (Swin, DeiT) | `ort-int8dyn`                                                             |
| CPU, MobileNet and EfficientNet             | `ort-fp32`                                                                |
| Smaller model files                         | `ort-fp16` (half the size, the accuracy of FP32)                          |

Convert TensorRT engines on the machine that runs them, and check the
accuracy of the converted model on your validation data with MMDeploy's
`tools/test.py` before you deploy it.
