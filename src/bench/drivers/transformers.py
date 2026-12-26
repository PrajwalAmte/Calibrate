import os

import torch
import transformers

device = torch_device()


def load():
    path = os.path.dirname(MODEL) or "." if os.path.isfile(MODEL) else MODEL
    dtype = {"cuda": torch.bfloat16, "mps": torch.float16, "cpu": torch.float32}[device]
    major, minor = (int(part) for part in transformers.__version__.split(".")[:2])
    # `dtype` replaced `torch_dtype` in transformers 4.56.
    options = {"dtype" if (major, minor) >= (4, 56) else "torch_dtype": dtype}
    if device == "mps":
        # PyTorch's MPS SDPA kernel aborts the process on grouped-query attention
        # in some releases; the eager path is slower but correct.
        options["attn_implementation"] = "eager"
    model = transformers.AutoModel.from_pretrained(path, local_files_only=True, **options)
    model.to(device).eval()
    torch_wait(device)
    return model, transformers.AutoConfig.from_pretrained(path, local_files_only=True)


def prepare(loaded):
    model, config = loaded
    vocab = getattr(config, "vocab_size", None) or getattr(
        getattr(config, "text_config", None), "vocab_size", 32000
    )
    longest = getattr(config, "max_position_embeddings", None) or SEQ_LEN
    shape = (BATCH_SIZE, max(1, min(SEQ_LEN, longest)))
    generator = torch.Generator().manual_seed(SEED)
    ids = torch.randint(0, vocab, shape, generator=generator).to(device)
    mask = torch.ones_like(ids)

    def run():
        with torch.inference_mode():
            model(input_ids=ids, attention_mask=mask)
        torch_wait(device)

    return run


bench(load, prepare)
