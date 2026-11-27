# Boost5070

A local AI chat desktop app for NVIDIA GPUs (built on an RTX 5070): load any **GGUF** model and chat offline, with streaming, markdown and code blocks, saved chats, reasoning ("thinking") display and live tokens/sec.

Inference runs on the official [llama.cpp](https://github.com/ggml-org/llama.cpp) CUDA build, which the app downloads for you (SHA-256 checked against GitHub's published digest). The repo also ships a PyTorch speed-up library and benchmark tool.

## Install and run (Windows)

```
install.bat
run.bat
```

Needs Python 3.10+. In the app: **Get started** → install the engine → paste a Hugging Face link to a `.gguf` file (or **Browse** to one you have) → **Load**.

Everything stays on your machine. The local backend binds to 127.0.0.1 and requires a per-launch token; llama-server is locked with its own random API key.

## PyTorch speed-up library and benchmark

`install-bench.bat`, then `.venv\Scripts\python -m boost5070.app` opens the benchmark window.

Measured on an RTX 5070 (12 GB), PyTorch 2.14 + CUDA 13, FP16, batch 32 at 224 px:

| Model | FP32 eager | Boosted | Speedup |
|---|---|---|---|
| ResNet-50 | 29.7 ms | 11.6 ms | 2.6× |
| ConvNeXt-Tiny | 31.4 ms | 11.0 ms | 2.9× |
| MobileNetV3-Large | 7.9 ms | 2.4 ms | 3.3× |
| ViT-B/16 | 85.2 ms | 24.4 ms | 3.5× |
| BERT-base (batch 16, 128 tokens) | 26.4 ms | 6.9 ms | 3.8× |

```python
from boost5070 import boost

fast = boost(model, precision="fp16")  # or "bf16"
y = fast(x)  # tensor, tuple of tensors, or dict of tensors
```

Limits: no FP8/FP4 or TensorRT; CUDA graphs need static control flow (use `graphs=False` otherwise); `torch.compile` stage needs Triton.

Tests: `.venv\Scripts\python -m unittest discover -s tests`

## License

[Unlicense](UNLICENSE): public domain.
