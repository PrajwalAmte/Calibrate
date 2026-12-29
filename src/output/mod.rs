pub mod bench;
pub mod json;
pub mod load;
pub mod plan;
pub mod summary;
pub mod terminal;

use crate::session::state::SessionSnapshot;

/// Shows a live session to the user.
pub trait OutputRenderer: Send {
    /// A new snapshot.
    fn render(&mut self, snapshot: &SessionSnapshot);

    /// Nothing new for a moment: draw the last snapshot again if the display
    /// can change in between, e.g. when its window is resized.
    fn refresh(&mut self, _snapshot: &SessionSnapshot) {}

    /// Called once when the session ends; print a final summary.
    fn finish(&mut self, snapshot: Option<&SessionSnapshot>);

    /// Whether the user asked to quit through this renderer (TUI keys).
    fn quit_requested(&mut self) -> bool {
        false
    }
}

/// Renderer that prints nothing (headless / exporter-only runs).
pub struct NullRenderer;

impl OutputRenderer for NullRenderer {
    fn render(&mut self, _snapshot: &SessionSnapshot) {}
    fn finish(&mut self, _snapshot: Option<&SessionSnapshot>) {}
}
