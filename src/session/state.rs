//! The snapshots of a live session, and the channel that carries them.

pub use calibrate_core::session::state::*;

pub type SnapshotSender = tokio::sync::watch::Sender<Option<SessionSnapshot>>;
pub type SnapshotReceiver = tokio::sync::watch::Receiver<Option<SessionSnapshot>>;

/// Broadcast channel for snapshots; starts as `None` until the first tick.
pub fn new_snapshot_channel() -> (SnapshotSender, SnapshotReceiver) {
    tokio::sync::watch::channel(None)
}
