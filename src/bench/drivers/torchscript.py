import numpy as np
import torch


def load():
    model = torch.jit.load(MODEL, map_location="cpu").eval()
    device = torch_device()
    try:
        return model.to(device), device
    except Exception:
        # Some models use types the GPU lacks, such as float64 on MPS.
        return model.to("cpu"), "cpu"


def traced_shape(model):
    """The input dimensions that `torch.jit.trace` stored in the graph."""
    try:
        sizes = list(model.graph.inputs())[1].type().sizes()
        return [BATCH_SIZE] + [s if s > 0 else BATCH_SIZE for s in sizes[1:]] if sizes else None
    except Exception:
        return None


def make_input(model):
    rng = np.random.default_rng(SEED)
    shape = [BATCH_SIZE] + INPUT_SHAPE if INPUT_SHAPE else traced_shape(model)
    if shape is None:
        # Go by the first layer that says what it expects.
        for _, layer in model.named_modules():
            kind = getattr(layer, "original_name", "")
            size = getattr(getattr(layer, "weight", None), "shape", None)
            if size is None:
                continue
            if kind == "Embedding":
                ids = rng.integers(0, size[0], size=[BATCH_SIZE, SEQ_LEN])
                return torch.tensor(ids, dtype=torch.long)
            if kind == "Linear":
                shape = [BATCH_SIZE, size[1]]
            elif kind == "Conv2d":
                shape = [BATCH_SIZE, size[1], 224, 224]
            elif kind == "Conv1d":
                shape = [BATCH_SIZE, size[1], SEQ_LEN]
            if shape:
                break
    return torch.tensor(rng.random(shape or [BATCH_SIZE, 512], dtype=np.float32))


def prepare(loaded):
    model, device = loaded
    inputs = make_input(model).to(device)

    def run():
        with torch.no_grad():
            model(inputs)
        torch_wait(device)

    return run


bench(load, prepare)
