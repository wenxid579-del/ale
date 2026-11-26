# IMT-Net

IMT-Net is an underwater crack segmentation model using a CNN/ViT-Mamba encoder, multi-scale skip connections, and deep supervision. This repository provides training and inference scripts for the two model sizes reported in the paper.

## Model variants

| Variant | `stage2_depth` | `stage3_depth` |
| --- | ---: | ---: |
| IMT-S | 8 | 4 |
| IMT-M | 12 | 8 |

Select the same variant when training and loading its checkpoint for inference. The model uses 2 output classes by default: background and crack.

## Environment

The paper reports Ubuntu 18.04,Python 3.10 , PyTorch 2.6.0, CUDA 11.8, cuDNN 9.0.1, and an NVIDIA RTX 2080 Ti. The input resolution used in the experiments is 512 × 512. 
The repository includes the Mamba 2.2.4 source under `mamba-2.2.4/`. Its CUDA extension is built locally, so install on Linux with an NVIDIA GPU, CUDA 11.8 toolkit (`nvcc`), and a compatible C++17 compiler (for example GCC 9–11). A CUDA-enabled PyTorch wheel does not install the `nvcc` compiler. Run the commands from the repository root.

## Clone the project

Replace the placeholders with the GitHub account and repository name after publishing:

```bash
git clone https://github.com/USERNAME/REPOSITORY.git
cd REPOSITORY
```

## Install dependencies

```bash
conda create -n imt-net python=3.10 -y
conda activate imt-net
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation --no-deps ./mamba-2.2.4
```

The pinned dependencies are a proposed installation baseline, not a `pip freeze` from the original training machine. Install them before the local Mamba package; `--no-deps` keeps its installation from changing these versions. The PyTorch wheel supplies its own cuDNN runtime, which may differ from the version listed in the paper. No separate `causal-conv1d` installation is needed for the selective-scan path used by this model.

Check the installed runtime and local Mamba package:

```bash
python -c "import torch, mamba_ssm; print('torch:', torch.__version__, 'CUDA:', torch.version.cuda, 'Mamba:', mamba_ssm.__version__)"
python -c "import torch; print('CUDA available:', torch.cuda.is_available(), 'cuDNN:', torch.backends.cudnn.version())"
nvcc --version
```

## Dataset layout

`train1.py` expects the dataset root to contain the following directories. Image files are `.jpg`; their paired masks are `.png` with the same basename.

```text
<data-root>/
├── DUTS-TR/
│   ├── DUTS-TR-Image/
│   └── DUTS-TR-Mask/
└── DUTS-TE/
    ├── DUTS-TE-Image/
    └── DUTS-TE-Mask/
```

Pass `<data-root>` to `--data-path`. The default preprocessing strategy is `fast`, which resizes inputs to 512 × 512. `--num-classes` is the number of foreground classes; the background class is added by the training script.

## Training

Train IMT-M:

```bash
python train1.py \
  --data-path /path/to/data \
  --model-size m \
  --output-dir outputs/imt-m \
  --device cuda:0 \
  --epochs 50 \
  --batch-size 3 \
  --lr 0.0001 \
  --wd 0.0001
```

Train IMT-S:

```bash
python train1.py --data-path /path/to/data --model-size s \
  --output-dir outputs/imt-s --device cuda:0 --epochs 50 \
  --batch-size 3 --lr 0.0001 --wd 0.0001
```

The best checkpoint is saved as `imt_m_best.pth` or `imt_s_best.pth` inside the selected output directory. Training logs are written there as well. To resume IMT-M training from a checkpoint, use the same model size:

```bash
python train1.py --data-path /path/to/data --model-size m \
  --output-dir outputs/imt-m --device cuda:0 --resume outputs/imt-m/imt_m_best.pth
```

Use `--no-amp` to disable automatic mixed precision, or `--no-save-best` to save a checkpoint for every epoch instead of only the best one.

## Inference

Run inference on one image:

```bash
python predict.py \
  --weights outputs/imt-m/imt_m_best.pth \
  --model-size m \
  --input /path/to/image.jpg \
  --output outputs/prediction.png \
  --device cuda:0
```

Run inference on every `.jpg`, `.jpeg`, or `.png` image in a directory:

```bash
python predict.py \
  --weights outputs/imt-m/imt_m_best.pth \
  --model-size m \
  --input /path/to/images \
  --output outputs/predictions \
  --device cuda:0
```

For IMT-S, pass `--model-size s` and the corresponding IMT-S checkpoint. Output masks are resized to each input image's original dimensions and saved as color PNG images. The documented setup targets CUDA inference; the bundled Mamba CUDA extension requires a Linux NVIDIA/CUDA build environment.

If training used a non-default number of foreground classes, pass the matching total number of output classes to inference with `--num-classes` (foreground classes plus background).

## Notes

- `requirements.txt` pins the Python dependencies and the PyTorch/CUDA wheel pair. The Mamba package is installed from the bundled `mamba-2.2.4/` source rather than from PyPI.
- A checkpoint's architecture must match `--model-size`; IMT-S and IMT-M checkpoints are not interchangeable.
- Dataset images and masks must have matching filenames, for example `image_001.jpg` and `image_001.png`.
- Only load checkpoints you trust. The scripts load full training checkpoints, including optimizer state and saved arguments.
- The model includes auxiliary segmentation heads, but the current `train_utils/train_and_eval.py` criterion computes loss from `out` only. These commands run the current code; they do not establish exact reproduction of the paper's deep-supervision loss or reported metrics.
