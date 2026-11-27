# Boost5070

Lightweight GPU inference accelerator with a desktop app, tuned for the **NVIDIA RTX 5070** (Blackwell) and any recent CUDA GPU.

Pick a model, press **Run benchmark**, and watch each optimization stack up: FP32 eager → TF32 & cuDNN autotune → FP16/BF16 + channels-last → CUDA graphs (→ `torch.compile` if Triton is installed). Every stage reports latency, throughput, peak VRAM and output drift against the FP32 baseline, so you see what you gain and what it costs in accuracy.

## Measured on an RTX 5070 (12 GB), PyTorch 2.14 + CUDA 13, FP16, batch 32 at 224 px

| Model | FP32 eager | Boosted | Speedup |
|---|---|---|---|
| ResNet-50 | 29.7 ms | 11.6 ms | 2.6× |
| ConvNeXt-Tiny | 31.4 ms | 11.0 ms | 2.9× |
| MobileNetV3-Large | 7.9 ms | 2.4 ms | 3.3× |
| ViT-B/16 | 85.2 ms | 24.4 ms | 3.5× |
| BERT-base (batch 16, 128 tokens) | 26.4 ms | 6.9 ms | 3.8× |

Output drift stays below 1% relative L2 error. Your numbers will vary by model, batch size and driver; run the app to measure your own.

## Install and run (Windows)

```
install.bat
run.bat
```

Needs Python 3.10+. `install.bat` creates a `.venv` with the CUDA 13 build of PyTorch (Blackwell requires CUDA 12.8+).

## Use as a library

```python
from boost5070 import boost

fast = boost(model, precision="fp16")  # or "bf16"
y = fast(x)  # x: tensor, tuple of tensors, or dict of tensors (Hugging Face inputs)
```

CUDA graphs are captured once per input shape. Returned tensors are copies, safe to keep.

## What it does not do

- No FP8/FP4 quantization or TensorRT; the gains come from tensor-core precision, TF32, layout and launch-overhead removal.
- Needs an NVIDIA GPU. `torch.compile` stage needs Triton and a C++ toolchain (off by default).
- Hugging Face models: text models loaded through `AutoModel` only.

## Test

```
.venv\Scripts\python -m unittest discover -s tests
```

## License

[Unlicense](UNLICENSE): public domain.
