# Heterogeneous Dual-Expert ABUS Classification

PyTorch implementation of a binary lesion classification architecture for automated breast ultrasound (ABUS). A single-channel R3D-18 volume expert and a shared ConvNeXt-Tiny tri-planar expert each return two logits. In the heterogeneous ensemble, average the experts' logits with equal weights before applying softmax.

## Reproduce the forward pass

Create a Python 3.11 environment and install the CPU example's pinned PyTorch and torchvision versions.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python smoke_test.py
```

The example runs both full-size backbones on CPU using a fixed-seed synthetic 3D volume. It prints the two experts' logits and fused probabilities. It runs with random initialization and requires no model-weight downloads or dataset. For the architecture tests, run `python -m pip install pytest` followed by `python -m pytest -q`.

## Model inputs and configurations

Use `from models import build_r2_model` and call `build_r2_model(configuration, seed, pretrained=False)`. Both experts take a preprocessed float tensor shaped `[B, 1, X, Y, Z]` and return `[B, 2]` logits in benign, malignant order. Use inputs scaled to `[0, 1]`. The study used spatial sizes `128 × 128 × 64`; the synthetic example uses `32 × 32 × 32`.

The tri-planar expert samples 24 centers along each of the Z, Y, and X axes. Each 2.5D instance stacks the center slice and its two neighbors, with border indices clamped. ImageNet channel normalization is applied inside this expert.

| Configuration | Architecture |
| --- | --- |
| `R` | R3D-18 volume expert |
| `T11` | Tri-planar ConvNeXt-Tiny with a Transformer and learned position and plane embeddings |
| `T00` | Tri-planar Transformer without position or plane embeddings |
| `M` | Mean pooling of tri-planar instance features |
| `C` | Per-token residual MLP followed by mean pooling |

The study runtime used Python 3.10, PyTorch 1.13.0, and torchvision 0.14.0 with CUDA 11.7.

Pass `pretrained=True` to initialize the backbones from torchvision's Kinetics-400 and ImageNet-1K checkpoints. The release covers architecture and forward-pass reproduction. Reproducing the study's reported estimates requires independent access to its data and evaluation protocol.

Distributed under the MIT license. See [LICENSE](LICENSE).
