//! Reports and comparisons of recordings.

pub mod compare;

use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use anyhow::{Context, Result};

pub use calibrate_core::report::*;

/// Load a file that `--record`, `--record-raw` or `load --save` wrote.
pub fn load(path: &Path, options: TraceOptions) -> Result<Recording> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let loaded = read(BufReader::new(file), options, crate::gpu_specs::load)
        .with_context(|| format!("reading {}", path.display()))?;
    if let Some(note) = loaded.note {
        tracing::warn!("{}: {note}", path.display());
    }
    Ok(loaded.recording)
}
