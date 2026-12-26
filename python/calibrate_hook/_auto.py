"""Automatic instrumentation for ``calibrate run`` — no training-code changes.

How a step is found:

* **end** — after ``torch.optim.Optimizer.step`` (PyTorch's global hooks, so
  Hugging Face Trainer, Lightning, accelerate and DeepSpeed are covered).
* **begin** — the first gradient-enabled forward of the model since the last
  step. The gap before it is data wait, except for time spent in ``torch.save``
  or safetensors' ``save_file``, which is reported as checkpointing.
* **model** — the outermost module that owns most of the optimizer's
  parameters.

Rules this module follows:

* It never raises into training.
* It never attaches hooks or attributes to the user's model, so checkpoints
  saved with ``torch.save(model)`` do not depend on calibrate.
* It declares FLOPs only for models it recognises as dense transformers fed
  with token ids. Otherwise step timings are still reported and calibrate
  takes MFU from GPU counters.
* A hook created by the user's own code always wins.
"""

from __future__ import annotations

import functools
import importlib
import importlib.abc
import importlib.util
import inspect
import os
import sys
import threading
import time
import weakref
from typing import Any, Dict, List, Optional

import calibrate_hook

_SAFETENSORS = "safetensors.torch"
# Optimizer steps after which we stop looking for the model.
_DISCOVERY_STEPS = 3
# The model must own at least this share of the optimized parameters.
_MIN_COVERAGE = 0.5
# MFU compares against a GPU's peak, so FLOPs are only declared on one.
_GPU_DEVICES = ("cuda", "mps")

_installed: Optional["Instrument"] = None


def _say(msg: str) -> None:
    """One-off notices for the person who ran ``calibrate run``."""
    if os.environ.get("RANK", "0") != "0":
        return
    try:
        sys.stderr.write(f"[calibrate] {msg}\n")
        sys.stderr.flush()
    except Exception:
        pass


class _Batch:
    """What one step's forward passes consumed."""

    def __init__(self) -> None:
        self.tokens = 0
        self.token_tensors: List[Any] = []  # device scalars, read at step end
        self.samples = 0
        self.seq_len = 0
        self.masked = False

    def total_tokens(self) -> Optional[int]:
        total = self.tokens + sum(int(t.item()) for t in self.token_tensors)
        return total or None


def _is_ids(torch: Any, x: Any) -> bool:
    return isinstance(x, torch.Tensor) and x.ndim == 2 and x.dtype in (torch.int64, torch.int32)


def forward_names(model: Any) -> tuple:
    """Names of the positional parameters of the model's ``forward``."""
    try:
        params = inspect.signature(_unwrap(model).forward).parameters.values()
        positional = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        return tuple(p.name for p in params if p.kind in positional)
    except Exception:
        return ()


def read_batch(
    torch: Any, args: tuple, kwargs: Dict[str, Any], into: _Batch, names: tuple = ()
) -> None:
    """Add the tokens and samples of one forward call to ``into``."""
    inputs = dict(kwargs)
    positional = list(args)
    if positional and isinstance(positional[0], dict):  # model(batch)
        inputs = {**positional[0], **inputs}
        positional = positional[1:]
    else:  # so that model(ids, mask) finds the mask too
        for name, value in zip(names, positional):
            inputs.setdefault(name, value)

    ids = inputs.get("input_ids")
    if ids is None:
        ids = next((a for a in positional if _is_ids(torch, a)), None)
    shape = None
    if _is_ids(torch, ids):
        shape = ids.shape
    else:
        embeds = inputs.get("inputs_embeds")
        if isinstance(embeds, torch.Tensor) and embeds.ndim == 3:
            shape = embeds.shape[:2]

    if shape is None:
        # Not a token model: count samples only.
        for x in positional + list(inputs.values()):
            if isinstance(x, torch.Tensor) and x.ndim >= 1:
                into.samples += int(x.shape[0])
                return
        return

    batch, seq = int(shape[0]), int(shape[1])
    into.samples += batch
    into.seq_len = max(into.seq_len, seq)
    mask = inputs.get("attention_mask")
    if isinstance(mask, torch.Tensor) and tuple(mask.shape) == (batch, seq):
        # Summed on the device and read after the end-of-step synchronise, so
        # no extra synchronisation happens in the middle of the step.
        into.token_tensors.append((mask.detach() != 0).sum())
        into.masked = True
    else:
        into.tokens += batch * seq


def _unwrap(model: Any) -> Any:
    """Look through DDP and torch.compile wrappers."""
    for _ in range(4):
        modules = getattr(model, "_modules", None) or {}
        # `is None`, not truthiness: modules may define __len__.
        inner = modules.get("module")
        if inner is None:
            inner = modules.get("_orig_mod")
        if inner is None:
            break
        model = inner
    return model


def _first_int(obj: Any, *names: str) -> int:
    for name in names:
        value = getattr(obj, name, None)
        if isinstance(value, int) and value > 0:
            return value
    return 0


class ModelInfo:
    """Facts about the discovered model, used to declare FLOPs."""

    def __init__(self, torch: Any, model: Any) -> None:
        base = _unwrap(model)
        self.name = type(base).__name__
        self.params, trainable = calibrate_hook._param_counts(base)
        self.multiplied = calibrate_hook._multiplied_params(base)
        self.mode = "lora" if trainable < 0.5 * self.params else "full"
        first = next(iter(base.parameters()), None)
        self.device = str(first.device) if first is not None else "cpu"

        cfg = getattr(base, "config", None)
        cfg = getattr(cfg, "text_config", None) or cfg
        self.layers = _first_int(cfg, "num_hidden_layers", "n_layer", "num_layers")
        self.hidden = _first_int(cfg, "hidden_size", "n_embd", "d_model")
        moe = calibrate_hook.is_mixture_of_experts(base)
        transformer = bool(self.layers and self.hidden) or any(
            "Attention" in type(m).__name__ for m in base.modules()
        )
        self.no_flops_reason: Optional[str] = None
        if self.device.split(":")[0] not in _GPU_DEVICES:
            self.no_flops_reason = f"the model is on {self.device}, not a GPU"
        elif moe:
            self.no_flops_reason = "mixture-of-experts: only active experts do work"
        elif not transformer:
            self.no_flops_reason = "not recognised as a transformer"

    def flops(self, tokens: Optional[int], seq_len: int) -> Optional[float]:
        if self.no_flops_reason or not tokens or not self.multiplied:
            return None
        per_token = calibrate_hook.transformer_flops_per_token(
            self.multiplied, self.layers, self.hidden, seq_len, mode=self.mode
        )
        return per_token * tokens


class Instrument:
    def __init__(self, torch: Any, sync: str = "step", clock=time.perf_counter) -> None:
        self.torch = torch
        self.sync = sync
        self.clock = clock
        self.hook: Optional[calibrate_hook.Hook] = None
        self.model_ref: Any = None
        self.info: Optional[ModelInfo] = None
        self._candidates: Dict[int, tuple] = {}  # id -> (module, _Batch, names)
        self._names: tuple = ()
        self._discovering = True
        self._optimizer_steps = 0
        self._local = threading.local()
        self._batch = _Batch()
        self._seen_forward = False
        self._handles: List[Any] = []
        self._original_call: Any = None
        self._noticed_tokens = False
        self._checkpoint_s = 0.0
        self._step_thread: Optional[int] = None
        self._patched: List[tuple] = []  # (module, name, original)
        self._reset_step()

    def _reset_step(self) -> None:
        self._batch = _Batch()
        self._begin: Optional[float] = None
        self._opt_begin: Optional[float] = None
        self._compute_s: Optional[float] = None
        self._interrupted = False

    # Wiring -----------------------------------------------------------------

    def install(self) -> bool:
        # torch.optim deletes its submodule attributes, so import by name.
        optim = importlib.import_module("torch.optim.optimizer")
        pre = getattr(optim, "register_optimizer_step_pre_hook", None)
        post = getattr(optim, "register_optimizer_step_post_hook", None)
        if pre is None or post is None:
            _say("this PyTorch is too old for automatic instrumentation (2.2+ needed)")
            return False
        self._handles = [pre(self._on_optimizer_pre), post(self._on_optimizer_post)]

        module_cls = self.torch.nn.Module
        original = module_cls._call_impl
        instrument = self

        compiling = getattr(getattr(self.torch, "compiler", None), "is_compiling", lambda: False)

        def _call_impl(module, *args, **kwargs):
            # Stay out of graphs that torch.compile is tracing: instrumentation
            # there would run again inside the model's own forward.
            if compiling():
                return original(module, *args, **kwargs)
            if instrument._discovering:
                return instrument._discover_call(original, module, args, kwargs)
            ref = instrument.model_ref
            if ref is not None and ref() is module:
                instrument._on_forward(args, kwargs, instrument._batch, instrument._names)
            return original(module, *args, **kwargs)

        self._original_call = original
        module_cls._call_impl = _call_impl
        self.time_saves(self.torch, "save")
        if _SAFETENSORS in sys.modules:
            self.time_saves(sys.modules[_SAFETENSORS], "save_file")
        return True

    def time_saves(self, module: Any, name: str) -> None:
        """Wrap a function that writes checkpoints so its time is known."""
        original = getattr(module, name, None)
        if original is None:
            return

        @functools.wraps(original)
        def save(*args, **kwargs):
            # Only between steps, and only where the training loop waits for it.
            if self._begin is not None or threading.get_ident() != self._step_thread:
                return original(*args, **kwargs)
            start = self.clock()
            try:
                return original(*args, **kwargs)
            finally:
                self._checkpoint_s += self.clock() - start

        setattr(module, name, save)
        self._patched.append((module, name, original))

    def uninstall(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []
        if self._original_call is not None:
            self.torch.nn.Module._call_impl = self._original_call
            self._original_call = None
        for module, name, function in self._patched:
            setattr(module, name, function)
        self._patched = []

    # Forward ----------------------------------------------------------------

    def _discover_call(self, original, module, args, kwargs):
        depth = getattr(self._local, "depth", 0)
        if depth == 0:
            try:
                if self.torch.is_grad_enabled():
                    entry = self._candidates.get(id(module))
                    if entry is None:
                        entry = (module, _Batch(), forward_names(module))
                        self._candidates[id(module)] = entry
                    self._on_forward(args, kwargs, entry[1], entry[2])
                else:
                    self._interrupted = True
            except Exception:
                pass
        self._local.depth = depth + 1
        try:
            return original(module, *args, **kwargs)
        finally:
            self._local.depth = depth

    def _on_forward(self, args, kwargs, batch: _Batch, names: tuple) -> None:
        try:
            if not self.torch.is_grad_enabled():
                # Evaluation or generation between steps: that gap is not data wait.
                self._interrupted = True
                return
            if self._begin is None:
                # Lightning runs the forward inside optimizer.step(closure).
                self._begin = self._opt_begin if self._opt_begin is not None else self.clock()
            self._seen_forward = True
            read_batch(self.torch, args, kwargs, batch, names)
        except Exception:
            pass

    # Optimizer --------------------------------------------------------------

    def _on_optimizer_pre(self, optimizer, args, kwargs) -> None:
        try:
            if calibrate_hook._MANUAL or self._opt_begin is not None:
                return
            if self.sync == "phases" and self._begin is not None:
                calibrate_hook._synchronize()
            self._opt_begin = self.clock()
            if self._begin is not None:
                self._compute_s = self._opt_begin - self._begin
        except Exception:
            pass

    def _on_optimizer_post(self, optimizer, args, kwargs) -> None:
        try:
            self._finish_step(optimizer)
        except Exception:
            pass

    def _finish_step(self, optimizer) -> None:
        if calibrate_hook._MANUAL:
            # The training code has its own hook; stand down for good.
            self._discovering = False
            self.model_ref = None
            self._candidates = {}
            return
        if self._begin is None and self._seen_forward:
            # A second optimizer for the same batch (GANs, split param groups).
            self._opt_begin = None
            return

        self._optimizer_steps += 1
        self._step_thread = threading.get_ident()
        checkpoint_s, self._checkpoint_s = self._checkpoint_s, 0.0
        batch = self._batch
        if self._discovering:
            batch = self._choose_model(optimizer) or _Batch()

        if self.sync != "none":
            calibrate_hook._synchronize()
        end = self.clock()
        tokens = batch.total_tokens()

        if self.hook is None:
            self.hook = calibrate_hook.Hook(
                sync=self.sync,
                framework=_framework_name(),
                device=self.info.device if self.info else None,
                auto=True,
                clock=self.clock,
            )
        if self._interrupted:
            self.hook.reset_gap()
        self.hook.add_checkpoint(checkpoint_s)
        self.hook.step_begin(at=self._begin if self._begin is not None else end)
        if self._compute_s is not None and self._opt_begin is not None:
            self.hook.add_phase("compute", self._compute_s)
            self.hook.add_phase("optimizer", end - self._opt_begin)
        flops = self.info.flops(tokens, batch.seq_len) if self.info else None
        self.hook.step_end(tokens=tokens, samples=batch.samples or None, flops=flops)

        if tokens and not self._noticed_tokens:
            self._noticed_tokens = True
            if batch.masked:
                _say("counting non-padding tokens from attention_mask")
            else:
                _say("no attention_mask seen: counting every input position, padding included")
        self._reset_step()

    def _choose_model(self, optimizer) -> Optional[_Batch]:
        optimized = {
            id(p): p.numel() for group in optimizer.param_groups for p in group["params"]
        }
        total = sum(optimized.values())
        best, best_covered = None, 0
        for entry in self._candidates.values():
            covered = sum(optimized.get(id(p), 0) for p in entry[0].parameters())
            if covered > best_covered:
                best, best_covered = entry, covered

        if best is not None and total and best_covered >= _MIN_COVERAGE * total:
            module, batch, self._names = best
            self.model_ref = weakref.ref(module)
            self.info = ModelInfo(self.torch, module)
            self._discovering = False
            self._candidates = {}
            what = f"{self.info.name}, {self.info.params / 1e6:.1f}M parameters"
            if self.info.no_flops_reason:
                _say(f"measuring step times for {what}. MFU comes from GPU counters "
                     f"({self.info.no_flops_reason})")
            else:
                _say(f"measuring {what} ({self.info.mode} training) on {self.info.device}")
                lookup = self.info.params - self.info.multiplied
                if lookup:
                    _say(f"{lookup / 1e6:.1f}M of them are embedding tables that are only "
                         "looked up: not counted as FLOPs")
            return batch

        if self._optimizer_steps >= _DISCOVERY_STEPS:
            self._discovering = False
            self._candidates = {}
            _say("could not identify the model: measuring step times only")
        else:
            self._candidates = {
                key: (module, _Batch(), names)
                for key, (module, _, names) in self._candidates.items()
            }
        return None


def _framework_name() -> str:
    for name in ("lightning", "pytorch_lightning"):
        if name in sys.modules:
            return "lightning"
    return "transformers" if "transformers" in sys.modules else "pytorch"


def instrument(torch: Any) -> Optional[Instrument]:
    """Instrument an imported torch (idempotent). Never raises."""
    global _installed
    try:
        if _installed is None:
            sync = os.environ.get("CALIBRATE_RUN_SYNC", "step")
            candidate = Instrument(torch, sync=sync if sync in ("step", "phases") else "step")
            if candidate.install():
                _installed = candidate
    except Exception as e:  # pragma: no cover - defensive
        _say(f"automatic instrumentation is unavailable: {e}")
    return _installed


def _time_safetensors(module: Any) -> None:
    if _installed is not None:
        _installed.time_saves(module, "save_file")


class _AfterImport(importlib.abc.MetaPathFinder):
    """Call ``callback`` with a module right after the script imports it."""

    def __init__(self, name: str, callback: Any) -> None:
        self.name = name
        self.callback = callback

    def find_spec(self, name, path=None, target=None):
        if name != self.name:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        if spec is None or spec.loader is None:
            sys.meta_path.insert(0, self)
            return None
        run = spec.loader.exec_module

        def exec_module(module):
            run(module)
            try:
                self.callback(module)
            except Exception:  # never stop an import from working
                pass

        spec.loader.exec_module = exec_module
        return spec


def install() -> None:
    """Called at interpreter start-up by the ``sitecustomize`` shim."""
    waiting = {f.name for f in sys.meta_path if isinstance(f, _AfterImport)}
    # Before torch: safetensors.torch imports it.
    if _SAFETENSORS not in sys.modules and _SAFETENSORS not in waiting:
        sys.meta_path.insert(0, _AfterImport(_SAFETENSORS, _time_safetensors))
    if "torch" in sys.modules:
        instrument(sys.modules["torch"])
    elif "torch" not in waiting:
        sys.meta_path.insert(0, _AfterImport("torch", instrument))
