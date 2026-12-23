//! The choices a plan is made of, shared by the command line and the web page.

use serde::{Deserialize, Serialize};

/// Fine-tuning method, which determines which model parameters require
/// gradients and optimizer states.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "clap", derive(clap::ValueEnum))]
#[serde(rename_all = "lowercase")]
pub enum FinetuneMethod {
    /// Update all model parameters — highest VRAM, best accuracy ceiling.
    Full,
    /// Low-Rank Adaptation — only small adapter matrices are trained.
    Lora,
    /// Quantized LoRA — base model in 4-bit, adapters in full precision.
    Qlora,
}

/// Memory-efficiency library applied on top of the base framework.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "clap", derive(clap::ValueEnum))]
#[serde(rename_all = "lowercase")]
pub enum OptimizerLib {
    /// No additional memory optimizations beyond the base framework.
    None,
    /// Unsloth — fused kernels, activation offloading and chunked cross-entropy.
    Unsloth,
    /// DeepSpeed ZeRO-3 — shards weights, gradients and optimizer states across
    /// the GPUs of an instance (optimizer offload to CPU on single-GPU instances).
    DeepSpeed,
}

/// Weight quantization level applied to the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "clap", derive(clap::ValueEnum))]
pub enum QuantLevel {
    /// Full precision (bfloat16 / float16).
    None,
    /// 8-bit quantization via bitsandbytes.
    #[cfg_attr(feature = "clap", value(name = "8bit"))]
    #[serde(rename = "8bit")]
    EightBit,
    /// 4-bit NormalFloat quantization via bitsandbytes.
    #[cfg_attr(feature = "clap", value(name = "4bit"))]
    #[serde(rename = "4bit")]
    FourBit,
}

/// GPU availability requirement for the plan query.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "clap", derive(clap::ValueEnum))]
#[serde(rename_all = "lowercase")]
pub enum Availability {
    /// Only show GPU instances that are available to launch immediately.
    Now,
    /// Show all options, including those with a queue or currently unavailable.
    Flexible,
}
