//! The GPU spec database, with updates from the network.
//!
//! Lookups and the built-in table live in `calibrate-core`.

pub mod client;

pub use calibrate_core::gpu_specs::*;

/// Built-in table overlaid with the remote/cached database when available.
/// Never fails; never blocks longer than the configured HTTP timeout.
pub fn load() -> SpecDb {
    let mut db = SpecDb::builtin();
    if let Some(remote) = client::load_remote_specs() {
        db.merge(remote);
    }
    db
}
