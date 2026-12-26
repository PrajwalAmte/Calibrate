//! The choices a plan is made of, shared by the command line and the web page.

use serde::{Deserialize, Serialize};

/// Fine-tuning method, which determines which model parameters require
/// gradients and optimizer states.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "clap", derive(clap::ValueEnum))]
#[serde(rename_all = "lowercase")]
pub enum FinetuneMethod {
    /// Train every parameter. Needs the most memory.
    Full,
    /// Train small adapters only.
    Lora,
    /// LoRA on a 4-bit base model. Needs the least memory.
    Qlora,
}

/// Memory-saving library.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "clap", derive(clap::ValueEnum))]
#[serde(rename_all = "lowercase")]
pub enum OptimizerLib {
    /// The framework as it is.
    None,
    /// Unsloth: fused kernels, activation offloading, loss computed in chunks.
    Unsloth,
    /// DeepSpeed ZeRO-3: splits the training state across the instance's GPUs, or
    /// moves the optimizer state to CPU memory when there is only one.
    DeepSpeed,
}

/// Precision of the base weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "clap", derive(clap::ValueEnum))]
pub enum QuantLevel {
    /// 16-bit.
    None,
    /// 8-bit, with bitsandbytes.
    #[cfg_attr(feature = "clap", value(name = "8bit"))]
    #[serde(rename = "8bit")]
    EightBit,
    /// 4-bit, with bitsandbytes.
    #[cfg_attr(feature = "clap", value(name = "4bit"))]
    #[serde(rename = "4bit")]
    FourBit,
}

/// Which listings to show.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "clap", derive(clap::ValueEnum))]
#[serde(rename_all = "lowercase")]
pub enum Availability {
    /// Only GPUs that can be rented right now.
    Now,
    /// Also those with a queue or sold out.
    Flexible,
}
