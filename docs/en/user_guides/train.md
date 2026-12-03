# Train

In this tutorial, we will introduce how to use the scripts provided in MMPretrain to start a training task. If
you need, we also have some practice examples about [how to pretrain with custom dataset](../notes/pretrain_custom_dataset.md)
and [how to finetune with custom dataset](../notes/finetune_custom_dataset.md).

## Train with your PC

You can use `tools/train.py` to train a model on a single machine with a CPU and optionally a GPU.

Here is the full usage of the script:

```shell
python tools/train.py ${CONFIG_FILE} [ARGS]
```

````{note}
By default, MMPretrain prefers GPU to CPU. If you want to train a model on CPU, please empty `CUDA_VISIBLE_DEVICES` or set it to -1 to make GPU invisible to the program.

```bash
CUDA_VISIBLE_DEVICES=-1 python tools/train.py ${CONFIG_FILE} [ARGS]
```
````

| ARGS                                  | Description                                                                                                                                                         |
| ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `CONFIG_FILE`                         | The path to the config file.                                                                                                                                        |
| `--work-dir WORK_DIR`                 | The target folder to save logs and checkpoints. Defaults to a folder with the same name of the config file under `./work_dirs`.                                     |
| `--resume [RESUME]`                   | Resume training. If specify a path, resume from it, while if not specify, try to auto resume from the latest checkpoint. See [Resume training](#resume-training).   |
| `--amp`                               | Enable automatic-mixed-precision training (float16 with dynamic loss scaling).                                                                                      |
| `--amp-dtype {float16,bfloat16}`      | Data type of `--amp`. bfloat16 needs an Ampere (RTX 30 series, A100) or newer GPU. See [Training speed and memory](#training-speed-and-memory).                     |
| `--channels-last`                     | Feed the model channels-last (NHWC) images, which makes convolutions faster on tensor cores, especially with `--amp`.                                               |
| `--no-validate`                       | **Not suggested**. Disable checkpoint evaluation during training.                                                                                                   |
| `--auto-scale-lr`                     | Auto scale the learning rate according to the actual batch size and the original batch size.                                                                        |
| `--no-pin-memory`                     | Whether to disable the `pin_memory` option in dataloaders.                                                                                                          |
| `--no-persistent-workers`             | Whether to disable the `persistent_workers` option in dataloaders.                                                                                                  |
| `--cfg-options CFG_OPTIONS`           | Override some settings in the used config, the key-value pair in xxx=yyy format will be merged into the config file. If the value to be overwritten is a list, it should be of the form of either `key="[a,b]"` or `key=a,b`. The argument also allows nested list/tuple values, e.g. `key="[(a,b),(c,d)]"`. Note that the quotation marks are necessary and that no white space is allowed. |
| `--launcher {none,pytorch,slurm,mpi}` | Options for job launcher.                                                                                                                                           |

## Training speed and memory

The `optimize-2026` branch changes how MMPretrain, MMEngine and MMCV move
data and update weights during training, not what is trained: models,
configs and the computed losses stay the same. These changes are on by
default:

| Change                                                                                                                                             | Where                             |
| -------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- |
| Data loader workers send each batch as one shared-memory buffer per data type, not one per tensor (`default_collate`, `pseudo_collate`)            | MMEngine                          |
| Batches are copied to the GPU in a few large transfers                                                                                             | MMEngine                          |
| Parameter groups with equal settings are stepped together (SGD, Adam, AdamW), which matters for configs with `paramwise_cfg`, such as Swin and ViT | MMEngine `OptimWrapper`           |
| EMA weights (`EMAHook`) are updated with a few multi-tensor operations                                                                             | MMEngine                          |
| Images of one size are normalized as one batch; one-hot targets for Mixup and CutMix are built without a loop over the samples                     | `ClsDataPreprocessor`             |
| `Swish` (EfficientNet) uses PyTorch's fused SiLU kernel                                                                                            | MMCV                              |
| The CUDA memory allocator uses expandable segments, so reserved memory stays close to what is used                                                 | `tools/train.py`, `tools/test.py` |

All of these except the `Swish` kernel give bit-identical training: with
deterministic cuDNN and deterministic algorithms, ResNet-50, Swin-T,
ConvNeXt-T (with EMA), EfficientNet-B0, MobileNetV3-L, DeiT-S and the
CIFAR ResNet-18 give the same loss at every iteration and the same final
weights as the `modernize-2026` code. The fused `Swish` computes the same
function, `x * sigmoid(x)`, and agrees with the previous two-step
computation to floating point rounding; it keeps one tensor less for the
backward pass.

Seconds per iteration on one RTX 3090 (WSL2), with the configs' batch sizes,
`tools/train.py`'s data loader settings, 8 workers and float32 (mean of 3
runs):

| Model (batch size)       | `modernize-2026` | `optimize-2026` | Speed-up       | Peak memory   | Reserved memory |
| ------------------------ | ---------------- | --------------- | -------------- | ------------- | --------------- |
| ResNet-50 (32)           | 0.073 s          | 0.073 s         | 1.00x          | 2.8 GB, same  | 3.2 -> 2.9 GB   |
| Swin-T (64)              | 0.290 s          | 0.237 s         | 1.22x          | 6.8 -> 6.7 GB | 7.3 -> 6.8 GB   |
| ConvNeXt-T, EMA (128)    | 0.492 s          | 0.446 s         | 1.10x          | 13.6 GB, same | 14.6 -> 13.6 GB |
| EfficientNet-B0 (32)     | 0.074 s          | 0.058 s         | 1.29x          | 3.6 -> 2.8 GB | 4.0 -> 2.9 GB   |
| MobileNetV3-L (128)      | 0.145 s          | 0.146 s         | 1.00x          | 5.4 GB, same  | 6.6 -> 5.4 GB   |
| ViT-B/16 (64)            | 0.519 s          | 0.468 s         | 1.11x          | 9.0 -> 8.9 GB | 9.2 -> 9.0 GB   |
| DeiT-S (256)             | 0.751 s          | 0.703 s         | 1.07x          | 14.7 GB, same | 15.0 -> 14.9 GB |
| ResNet-18, CIFAR-10 (16) | 0.021 s          | 0.019 s         | about the same | 0.2 GB, same  | 0.2 GB, same    |

Models whose GPU work dominates (ResNet-50, MobileNetV3) were already fast
with `tools/train.py`'s defaults and gain little; the gains come from many
parameter groups (Swin, ViT), EMA (ConvNeXt) and the fused `Swish`
(EfficientNet).

To use your own allocator settings, set `PYTORCH_CUDA_ALLOC_CONF` before
starting `tools/train.py`; the tools then leave it as it is. On WSL2, with
expandable segments a job that needs more memory than the GPU has stops with
an out-of-memory error instead of spilling slowly into system memory; set
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False` to get the spilling back.

### Faster options

These options change the arithmetic or trade speed for memory, so they are
off by default. Speed-up and peak memory relative to the default float32
training of this branch, same setup:

| Model           | `--amp`    | `--amp --channels-last` | bfloat16, channels-last | `with_cp`  | `cudnn_benchmark` |
| --------------- | ---------- | ----------------------- | ----------------------- | ---------- | ----------------- |
| ResNet-50       | 1.41x, 57% | 1.52x, 57%              | 1.35x, 57%              | 0.78x, 47% | 1.01x             |
| Swin-T          | 1.79x, 68% | 1.80x, 68%              | 1.67x, 68%              | 0.76x, 35% | 1.00x             |
| ConvNeXt-T      | 1.47x, 58% | 1.48x, 58%              | 1.49x, 58%              | 0.78x, 27% | 0.96x             |
| EfficientNet-B0 | 0.85x, 51% | 0.84x, 51%              | 0.68x, 51%              | 0.70x, 34% | 0.83x             |
| MobileNetV3-L   | 0.93x, 52% | 0.89x, 52%              | 0.72x, 53%              | 0.84x, 40% | 0.72x             |
| ViT-B/16        | 2.57x, 67% | 2.56x, 67%              | 2.57x, 67%              | -          | 1.00x             |
| DeiT-S          | 2.08x, 59% | 2.05x, 59%              | 2.07x, 59%              | -          | 0.99x             |

- `--amp`: mixed precision with float16 and dynamic loss scaling.
- `--amp --channels-last`: also channels-last (NHWC) inputs.
- bfloat16: `--amp --amp-dtype bfloat16 --channels-last`; needs an Ampere
  or newer GPU.
- `with_cp`: `--cfg-options model.backbone.with_cp=True`, activation
  checkpointing in backbones that support it (ResNet, Swin, ConvNeXt,
  EfficientNet, MobileNet; not ViT and DeiT).
- `cudnn_benchmark`: `--cfg-options env_cfg.cudnn_benchmark=True`.

Mixed precision does not help the small depthwise-convolution networks
(EfficientNet, MobileNet): their many small kernels keep the CPU busy, and
casting adds more, so they get slower while still using half the memory.

Accuracy of the options, from the jobs used to test this branch (final
top-1 accuracy in %, mean and standard deviation over the seeds; Imagenette
is 10 ImageNet classes, trained as an image folder). The last column gives
the training minutes with `modernize-2026` and with `--amp --channels-last`:

| Job (seeds)                                          | `modernize-2026`, float32 | `--amp --channels-last` | bfloat16, channels-last (1 seed) | Minutes     |
| ---------------------------------------------------- | ------------------------- | ----------------------- | -------------------------------- | ----------- |
| ResNet-18 on CIFAR-10, from scratch, 60 epochs (2)   | 93.26 ± 0.28              | 93.34 ± 0.20            | 93.32                            | 11.4 -> 8.4 |
| ResNet-50 on Imagenette, from scratch, 30 epochs (2) | 85.87 ± 0.23              | 86.20 ± 0.41            | 85.81                            | 10.3 -> 5.2 |
| Swin-T fine-tune, Mixup/CutMix, 10 epochs (2)        | 99.58 ± 0.09              | 99.59 ± 0.14            | 99.62                            | 7.2 -> 3.6  |
| ConvNeXt-T fine-tune, EMA, 10 epochs (2)             | 99.68 ± 0.05              | 99.71 ± 0.09            | 99.75                            | 6.5 -> 3.8  |
| EfficientNet-B0 fine-tune, 10 epochs (2)             | 99.68 ± 0.05              | 99.71 ± 0.02            | 99.67                            | 2.9 -> 1.7  |

All results lie within the spread of the float32 runs. With the default
settings the same jobs train as with `modernize-2026` (bit-identical with
deterministic settings, see above).

### Which options to use

| Your situation                                                  | Use                                                                   |
| --------------------------------------------------------------- | --------------------------------------------------------------------- |
| You need results that match earlier float32 runs exactly        | No extra option. The defaults are already faster.                     |
| Fastest training of a ResNet, Swin, ConvNeXt, ViT or DeiT model | `--amp --channels-last`                                               |
| Float16 training gives `nan` losses                             | `--amp --amp-dtype bfloat16 --channels-last` (RTX 30 series or newer) |
| EfficientNet or MobileNet                                       | float32 (no extra option); `--amp` only to save memory                |
| The batch does not fit in GPU memory                            | `--amp --channels-last` first; then add `model.backbone.with_cp=True` |

```shell
# fastest; accuracy within the run-to-run spread of float32 training
python tools/train.py ${CONFIG_FILE} --amp --channels-last

# least memory, for backbones that support activation checkpointing
python tools/train.py ${CONFIG_FILE} --amp --channels-last \
    --cfg-options model.backbone.with_cp=True
```

If `data_time` is a large part of `time` in the training log, the data
loader is the bottleneck: raise `train_dataloader.num_workers` (many
configs use 5 or fewer).

## Train with multiple GPUs

We provide a shell script to start a multi-GPUs task with `torch.distributed.launch`.

```shell
bash ./tools/dist_train.sh ${CONFIG_FILE} ${GPU_NUM} [PY_ARGS]
```

| ARGS          | Description                                                                        |
| ------------- | ---------------------------------------------------------------------------------- |
| `CONFIG_FILE` | The path to the config file.                                                       |
| `GPU_NUM`     | The number of GPUs to be used.                                                     |
| `[PY_ARGS]`   | The other optional arguments of `tools/train.py`, see [here](#train-with-your-pc). |

You can also specify extra arguments of the launcher by environment variables. For example, change the
communication port of the launcher to 29666 by the below command:

```shell
PORT=29666 bash ./tools/dist_train.sh ${CONFIG_FILE} ${GPU_NUM} [PY_ARGS]
```

If you want to startup multiple training jobs and use different GPUs, you can launch them by specifying
different ports and visible devices.

```shell
CUDA_VISIBLE_DEVICES=0,1,2,3 PORT=29500 bash ./tools/dist_train.sh ${CONFIG_FILE1} 4 [PY_ARGS]
CUDA_VISIBLE_DEVICES=4,5,6,7 PORT=29501 bash ./tools/dist_train.sh ${CONFIG_FILE2} 4 [PY_ARGS]
```

## Train with multiple machines

### Multiple machines in the same network

If you launch a training job with multiple machines connected with ethernet, you can run the following commands:

On the first machine:

```shell
NNODES=2 NODE_RANK=0 PORT=$MASTER_PORT MASTER_ADDR=$MASTER_ADDR bash tools/dist_train.sh $CONFIG $GPUS
```

On the second machine:

```shell
NNODES=2 NODE_RANK=1 PORT=$MASTER_PORT MASTER_ADDR=$MASTER_ADDR bash tools/dist_train.sh $CONFIG $GPUS
```

Comparing with multi-GPUs in a single machine, you need to specify some extra environment variables:

| ENV_VARS      | Description                                                                  |
| ------------- | ---------------------------------------------------------------------------- |
| `NNODES`      | The total number of machines.                                                |
| `NODE_RANK`   | The index of the local machine.                                              |
| `PORT`        | The communication port, it should be the same in all machines.               |
| `MASTER_ADDR` | The IP address of the master machine, it should be the same in all machines. |

Usually it is slow if you do not have high speed networking like InfiniBand.

### Multiple machines managed with slurm

If you run MMPretrain on a cluster managed with [slurm](https://slurm.schedmd.com/), you can use the script `tools/slurm_train.sh`.

```shell
[ENV_VARS] ./tools/slurm_train.sh ${PARTITION} ${JOB_NAME} ${CONFIG_FILE} ${WORK_DIR} [PY_ARGS]
```

Here are the arguments description of the script.

| ARGS          | Description                                                                        |
| ------------- | ---------------------------------------------------------------------------------- |
| `PARTITION`   | The partition to use in your cluster.                                              |
| `JOB_NAME`    | The name of your job, you can name it as you like.                                 |
| `CONFIG_FILE` | The path to the config file.                                                       |
| `WORK_DIR`    | The target folder to save logs and checkpoints.                                    |
| `[PY_ARGS]`   | The other optional arguments of `tools/train.py`, see [here](#train-with-your-pc). |

Here are the environment variables can be used to configure the slurm job.

| ENV_VARS        | Description                                                                                                |
| --------------- | ---------------------------------------------------------------------------------------------------------- |
| `GPUS`          | The number of GPUs to be used. Defaults to 8.                                                              |
| `GPUS_PER_NODE` | The number of GPUs to be allocated per node..                                                              |
| `CPUS_PER_TASK` | The number of CPUs to be allocated per task (Usually one GPU corresponds to one task). Defaults to 5.      |
| `SRUN_ARGS`     | The other arguments of `srun`. Available options can be found [here](https://slurm.schedmd.com/srun.html). |

## Resume training

If training stops before the end (Ctrl+C, a crash, a reboot, a full disk),
resume it from the last checkpoint instead of starting again. Resuming
restores everything the checkpoint holds: the model weights (and the EMA
weights of configs that use EMA), the optimizer state, the learning-rate
schedule, the loss scale of mixed-precision training, the epoch and
iteration, the best validation score so far, and the random seed. Training
continues with the epoch after the checkpoint; the epoch that was
interrupted is trained again from its start.

### Automatically resume training

Run the same command again with `--resume` added:

```shell
python tools/train.py configs/resnet/resnet50_8xb32_in1k.py --resume
```

MMPretrain looks in the work directory for the file `last_checkpoint`, which
names the newest checkpoint, and resumes from it. If there is no checkpoint
yet, training starts from the beginning. The work directory has to be the
same as before: pass the same `--work-dir`, or run the command from the
same folder, because the default `work_dirs/<config name>` is relative to
the current folder.

### Resume from a specific checkpoint

Pass the checkpoint to `--resume`:

```shell
python tools/train.py configs/resnet/resnet50_8xb32_in1k.py \
    --resume work_dirs/resnet50_8xb32_in1k/epoch_100.pth
```

Resume from the `epoch_<N>.pth` checkpoints. A best checkpoint
(`best_accuracy_top1_epoch_<N>.pth`, written when the config sets
`default_hooks.checkpoint.save_best`) holds only the model weights, without
the optimizer state, so training cannot continue properly from it; use it for
testing, or as `load_from` to fine-tune.

### Save checkpoints often enough

The configs save a checkpoint after every epoch (`interval=1` of
`default_hooks.checkpoint`) and keep all of them. With the optimizer state
each one is a few hundred MB (ResNet-50: about 200 MB), so a long training
fills the disk. To keep only the newest three:

```shell
python tools/train.py ${CONFIG_FILE} \
    --cfg-options default_hooks.checkpoint.max_keep_ckpts=3
```

Use the same `--cfg-options` when you resume. Checkpoints are written to a
temporary file first and renamed when complete, so an interruption while
saving does not damage the previous checkpoints.

### What to keep the same

Resume with the same config, the same number of GPUs and batch size, and
the same `--cfg-options` as the interrupted training. Changing the batch
size or the number of GPUs changes the number of iterations in an epoch,
which the learning-rate schedule counts. Mixed precision (`--amp`) can be
switched on or off when resuming; training then simply continues in the new
precision.

A checkpoint written by MMPretrain 1.2 on the older stack (Python 3.9,
PyTorch 2.0) can be resumed on this branch.

### Is the result the same as without the interruption?

Statistically yes, bit for bit usually not. At the start of every run the
data loader workers are seeded from the random seed, so after resuming the
random data augmentations (flips, crops, ...) of the following epochs
differ from those an uninterrupted run would have drawn; random numbers
drawn in the main process (dropout, drop path, Mixup and CutMix) restart
from the seed too. Accuracy is the same within the usual run-to-run variation. If you need
identical results, set a fixed seed, deterministic algorithms and
non-persistent data loader workers:

```shell
python tools/train.py ${CONFIG_FILE} --cfg-options randomness.seed=0 \
    randomness.deterministic=True train_dataloader.persistent_workers=False
```

With these settings a resumed run ends with exactly the same weights as an
uninterrupted one, for models without dropout, drop path, Mixup or CutMix
(tested with ResNet-50, with and without `--amp`, and with
`--amp --channels-last` and `--amp --amp-dtype bfloat16`).

### Resume with a config file

Instead of `--resume`, set `resume = True` in the config; with
`load_from = 'work_dirs/.../epoch_100.pth'` it resumes from that checkpoint,
without `load_from` from the newest one in the work directory:

```python
resume = True
load_from = 'work_dirs/resnet50_8xb32_in1k/epoch_100.pth'
```

`load_from` without `resume = True` only loads the model weights and starts
a new training from epoch 1 (fine-tuning).
