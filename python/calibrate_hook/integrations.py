"""Framework callbacks. Import only the one you use; each imports its
framework lazily so this module has no hard dependencies."""

from __future__ import annotations

from typing import Any, Callable, Optional

from . import start


def hf_callback(model: Any = None, mode: str = "full", seq_len: int = 0, sync: str = "step"):
    """A ``transformers.TrainerCallback`` that reports every optimizer step.

    Tokens per step come from ``state.num_input_tokens_seen`` (enable
    ``TrainingArguments(include_num_input_tokens_seen=True)``) so FLOPs and
    MFU can be computed. With gradient accumulation a "step" is an optimizer
    step, so data wait between micro-batches is counted as compute.
    Evaluation and checkpointing between steps are not counted as data wait.
    """
    from transformers import TrainerCallback  # noqa: PLC0415

    class CalibrateCallback(TrainerCallback):
        def __init__(self) -> None:
            self._hook = None
            self._tokens_seen = 0

        def on_train_begin(self, args, state, control, model=None, **kw):
            self._hook = start(model=model, mode=mode, seq_len=seq_len, sync=sync,
                               framework="transformers")
            # Not zero when resuming from a checkpoint.
            self._tokens_seen = self._total_tokens(state)

        @staticmethod
        def _total_tokens(state) -> int:
            return int(getattr(state, "num_input_tokens_seen", 0) or 0)

        def on_step_begin(self, args, state, control, **kw):
            if self._hook:
                self._hook.step_begin()

        def on_step_end(self, args, state, control, **kw):
            if not self._hook:
                return
            seen = self._total_tokens(state)
            # The Trainer sums over all processes, and each reports its share.
            processes = max(1, getattr(args, "world_size", 1) or 1)
            tokens = round((seen - self._tokens_seen) / processes)
            self._tokens_seen = seen
            self._hook.step_end(tokens=tokens if tokens > 0 else None)

        def on_evaluate(self, args, state, control, **kw):
            if self._hook:
                self._hook.reset_gap()

        def on_save(self, args, state, control, **kw):
            if self._hook:
                self._hook.reset_gap()

    return CalibrateCallback()


def lightning_callback(
    tokens_fn: Optional[Callable[[Any], int]] = None,
    mode: str = "full",
    seq_len: int = 0,
    sync: str = "step",
):
    """A Lightning ``Callback``. ``tokens_fn(batch) -> int`` supplies tokens per step."""
    try:
        from lightning.pytorch import Callback  # noqa: PLC0415
    except ImportError:  # pragma: no cover - older package name
        from pytorch_lightning import Callback  # noqa: PLC0415

    class CalibrateLightningCallback(Callback):
        def __init__(self) -> None:
            self._hook = None

        def on_train_start(self, trainer, pl_module):
            self._hook = start(model=pl_module, mode=mode, seq_len=seq_len, sync=sync,
                               framework="lightning")

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            if self._hook:
                self._hook.step_begin()

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            if self._hook:
                tokens = None
                if tokens_fn is not None:
                    try:
                        tokens = int(tokens_fn(batch))
                    except Exception:
                        tokens = None
                self._hook.step_end(tokens=tokens)

        # Neither of these is waiting for data.
        def on_validation_end(self, trainer, pl_module):
            if self._hook:
                self._hook.reset_gap()

        def on_save_checkpoint(self, trainer, pl_module, checkpoint):
            if self._hook:
                self._hook.reset_gap()

    return CalibrateLightningCallback()
