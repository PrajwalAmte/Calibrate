import numpy as np
import onnxruntime

DTYPES = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(int64)": np.int64,
    "tensor(int32)": np.int32,
}


def load():
    gpu = "CoreMLExecutionProvider" if sys.platform == "darwin" else "CUDAExecutionProvider"
    options = onnxruntime.SessionOptions()
    options.log_severity_level = 3
    return onnxruntime.InferenceSession(
        MODEL, sess_options=options, providers=[gpu, "CPUExecutionProvider"]
    )


def make_input(spec):
    # Unknown dimensions are the batch size (the first) or --input-shape or
    # --seq-len (the others).
    shape = []
    for i, size in enumerate(spec.shape):
        dynamic = not isinstance(size, int) or size == 0
        if i == 0:
            shape.append(BATCH_SIZE if dynamic else size)
        elif INPUT_SHAPE and i <= len(INPUT_SHAPE):
            shape.append(INPUT_SHAPE[i - 1])
        else:
            shape.append(SEQ_LEN if dynamic else size)
    dtype = DTYPES.get(spec.type, np.float32)
    rng = np.random.default_rng(SEED)
    if np.issubdtype(dtype, np.integer):
        return rng.integers(0, 1000, size=shape).astype(dtype)
    return rng.random(shape).astype(dtype)


def prepare(session):
    inputs = {spec.name: make_input(spec) for spec in session.get_inputs()}
    outputs = [spec.name for spec in session.get_outputs()]
    return lambda: session.run(outputs, inputs)


bench(load, prepare)
