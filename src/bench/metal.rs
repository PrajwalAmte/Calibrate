//! `metal-gemv`: multiplies the first weight matrix of a SafeTensors file by a
//! vector on the Apple GPU. It shows Metal's dispatch cost and memory bandwidth
//! for that matrix size; it does *not* run the model.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use metal::{CompileOptions, ComputePipelineState, Device, MTLResourceOptions, MTLSize};

use super::runtime::{Measurement, Settings};

/// Each thread computes one output element. `dims` is {rows, columns}.
const KERNEL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void gemv(
    device const float* weights [[buffer(0)]],
    device const float* input   [[buffer(1)]],
    device float*       output  [[buffer(2)]],
    constant uint2&     dims    [[buffer(3)]],
    uint row [[thread_position_in_grid]])
{
    float sum = 0.0f;
    for (uint column = 0; column < dims.y; ++column)
        sum += weights[row * dims.y + column] * input[column];
    output[row] = sum;
}
"#;

pub fn measure(model: &Path, _batch_size: u32, settings: &Settings) -> Result<Measurement> {
    let start = Instant::now();
    let deadline = start + settings.timeout;
    let (weights, dims) = first_matrix(&weights_file(model)?)?;
    let [rows, columns] = dims.map(u64::from);

    let device = Device::system_default().context("no Metal device")?;
    let pipeline = pipeline(&device)?;
    let queue = device.new_command_queue();
    let shared = MTLResourceOptions::StorageModeShared;
    let weights =
        device.new_buffer_with_data(weights.as_ptr().cast(), weights.len() as u64, shared);
    let input = vec![0.5f32; columns as usize];
    let input = device.new_buffer_with_data(input.as_ptr().cast(), columns * 4, shared);
    let output = device.new_buffer(rows * 4, shared);
    let load_ms = start.elapsed().as_millis() as u64;

    let run = || -> Result<Duration> {
        let start = Instant::now();
        if start >= deadline {
            bail!("timed out after {:.0}s", settings.timeout.as_secs_f64());
        }
        let commands = queue.new_command_buffer();
        let encoder = commands.new_compute_command_encoder();
        encoder.set_compute_pipeline_state(&pipeline);
        for (index, buffer) in [&weights, &input, &output].into_iter().enumerate() {
            encoder.set_buffer(index as u64, Some(buffer), 0);
        }
        encoder.set_bytes(3, size_of_val(&dims) as u64, dims.as_ptr().cast());
        let group = pipeline.max_total_threads_per_threadgroup().min(256);
        encoder.dispatch_threads(
            MTLSize::new(rows, 1, 1),
            MTLSize::new(group.min(rows), 1, 1),
        );
        encoder.end_encoding();
        commands.commit();
        commands.wait_until_completed();
        Ok(start.elapsed())
    };

    for _ in 0..settings.warmup {
        run()?;
    }
    let latencies_us = (0..settings.iterations)
        .map(|_| Ok(run()?.as_micros() as u64))
        .collect::<Result<_>>()?;
    let (start, mut batches) = (Instant::now(), 0);
    while start.elapsed() < settings.throughput_window {
        run()?;
        batches += 1;
    }
    Ok(Measurement {
        load_ms,
        latencies_us,
        throughput_rps: f64::from(batches) / start.elapsed().as_secs_f64(),
        host_mib: None,
        device_mib: Some(device.current_allocated_size() as f64 / (1024.0 * 1024.0)),
    })
}

fn pipeline(device: &Device) -> Result<ComputePipelineState> {
    device
        .new_library_with_source(KERNEL, &CompileOptions::new())
        .and_then(|library| library.get_function("gemv", None))
        .and_then(|function| device.new_compute_pipeline_state_with_function(&function))
        .map_err(|e| anyhow!("cannot compile the Metal kernel: {e}"))
}

/// The model file itself, or the first `.safetensors` file of a directory.
fn weights_file(model: &Path) -> Result<PathBuf> {
    if !model.is_dir() {
        return Ok(model.into());
    }
    std::fs::read_dir(model)?
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|e| e == "safetensors"))
        .min()
        .with_context(|| format!("no .safetensors file in {}", model.display()))
}

/// The bytes and `[rows, columns]` of the first tensor with two dimensions or
/// more. The bytes are used as `f32` whatever the tensor's type: only their
/// number matters here.
fn first_matrix(path: &Path) -> Result<(Vec<u8>, [u32; 2])> {
    let mut file = File::open(path)?;
    let mut length = [0; 8];
    file.read_exact(&mut length)?;
    let length = u64::from_le_bytes(length);
    let mut header = Vec::new();
    file.by_ref().take(length).read_to_end(&mut header)?;
    let header: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&header).context("not a SafeTensors file")?;

    let dims = header
        .values()
        .filter_map(|tensor| tensor["shape"].as_array())
        .filter(|shape| shape.len() >= 2)
        .find_map(|shape| {
            let size = |n: Option<&serde_json::Value>| u32::try_from(n?.as_u64()?).ok();
            Some([size(shape.first())?, size(shape.last())?])
        })
        .filter(|dims| !dims.contains(&0))
        .context("no weight matrix in the file")?;

    let bytes = dims.iter().map(|&n| n as usize).product::<usize>() * 4;
    let mut weights = Vec::new();
    file.seek(SeekFrom::Start(8 + length))?;
    file.take(bytes as u64).read_to_end(&mut weights)?;
    weights.resize(bytes, 0);
    Ok((weights, dims))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_matrix_is_read_and_padded() {
        let header = r#"{"__metadata__":{"format":"pt"},"bias":{"dtype":"F32","shape":[2]},
                         "weight":{"dtype":"F16","shape":[2,3]}}"#;
        let mut file = tempfile::NamedTempFile::new().unwrap();
        std::io::Write::write_all(
            &mut file,
            &[
                &(header.len() as u64).to_le_bytes(),
                header.as_bytes(),
                &[7; 10],
            ]
            .concat(),
        )
        .unwrap();
        let (weights, dims) = first_matrix(file.path()).unwrap();
        assert_eq!(dims, [2, 3]);
        assert_eq!(weights.len(), 24);
        assert_eq!(weights[9..11], [7, 0]);
    }

    #[test]
    fn other_files_are_rejected() {
        let file = tempfile::NamedTempFile::new().unwrap();
        assert!(first_matrix(file.path()).is_err());
        std::fs::write(file.path(), b"\x02\0\0\0\0\0\0\0{}").unwrap();
        let error = first_matrix(file.path()).unwrap_err().to_string();
        assert!(error.contains("no weight matrix"), "{error}");
    }
}
