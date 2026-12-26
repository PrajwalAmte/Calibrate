import numpy as np
import pycuda.autoinit  # noqa: F401
import pycuda.driver as cuda
import tensorrt as trt

logger = trt.Logger(trt.Logger.ERROR)


def load():
    """Build the engine from the ONNX file; this counts as load time."""
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    with open(MODEL, "rb") as file:
        if not parser.parse(file.read()):
            errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise RuntimeError("ONNX parse failed: " + "; ".join(errors))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1 GiB
    data = builder.build_serialized_network(network, config)
    if data is None:
        raise RuntimeError("TensorRT engine build failed")
    engine = trt.Runtime(logger).deserialize_cuda_engine(data)
    return engine, engine.create_execution_context()


def prepare(loaded):
    engine, context = loaded
    rng = np.random.default_rng(SEED)
    buffers = []
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        shape = [
            BATCH_SIZE if axis == 0 or size <= 0 else size
            for axis, size in enumerate(engine.get_tensor_shape(name))
        ]
        dtype = trt.nptype(engine.get_tensor_dtype(name))
        buffer = cuda.mem_alloc(int(np.prod(shape)) * np.dtype(dtype).itemsize)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            cuda.memcpy_htod(buffer, np.ascontiguousarray(rng.random(shape).astype(dtype)))
        context.set_tensor_address(name, int(buffer))
        buffers.append(buffer)
    stream = cuda.Stream()

    def run(_buffers=buffers):  # keeps the device memory allocated
        context.execute_async_v3(stream_handle=stream.handle)
        stream.synchronize()

    return run


bench(load, prepare)
