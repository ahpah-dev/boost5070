"""Model loading for the app. torchvision models use pretrained weights (random if offline) so output drift is meaningful."""
import torch
import torchvision

VISION = set(torchvision.models.list_models(module=torchvision.models))


def load(name: str, batch: int, size: int):
    """Return (model, example_input). `size` = image side for vision models, tokens for text models."""
    torch.manual_seed(0)
    if name in VISION:
        fn = getattr(torchvision.models, name)
        try:
            model = fn(weights="DEFAULT")
        except Exception:  # offline: random weights give the same speed, only drift is less meaningful
            model = fn(weights=None)
        return model, torch.randn(batch, 3, size, size)
    from transformers import AutoModel  # any Hugging Face text encoder/decoder id

    model = AutoModel.from_pretrained(name)  # trust_remote_code stays off
    model.config.use_cache = False
    vocab = getattr(model.config, "vocab_size", None)
    if not vocab:
        raise ValueError(f"'{name}' is neither a torchvision model nor a Hugging Face text model")
    ids = torch.randint(0, vocab, (batch, size))
    return model, {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
