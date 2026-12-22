"""Automatic instrumentation (``calibrate run``).

The PyTorch tests run on the CPU and are skipped when torch is not installed.
"""

import io
import os
import pickle
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE = os.path.join(HERE, "..")
SHIM = os.path.join(HERE, "..", "..", "assets", "run")
sys.path.insert(0, PACKAGE)

import calibrate_hook  # noqa: E402
from calibrate_hook import _auto  # noqa: E402

try:
    import torch
    from torch import nn
except ImportError:
    torch = None


@unittest.skipUnless(os.path.isdir(SHIM), "needs the repository checkout")
class ShimTest(unittest.TestCase):
    def run_python(self, code, *extra_paths):
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([SHIM, PACKAGE, *extra_paths]))
        return subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
        )

    def test_a_shadowed_sitecustomize_still_runs(self):
        with tempfile.TemporaryDirectory() as other:
            with open(os.path.join(other, "sitecustomize.py"), "w") as f:
                f.write("import builtins; builtins.OTHER_RAN = True\n")
            out = self.run_python("print(OTHER_RAN)", other)
        self.assertEqual(out.stdout.strip(), "True")

    def test_a_script_without_torch_is_unaffected(self):
        out = self.run_python("import sys, json; print('torch' in sys.modules)")
        self.assertEqual((out.stdout.strip(), out.stderr), ("False", ""))


class Recorder:
    """Stands in for the socket server and keeps what would be sent."""

    messages = []

    def __init__(self, hello, hook_dir=None):
        self.path = None
        Recorder.messages.append(hello)

    def publish(self, msg):
        Recorder.messages.append(msg)

    def close(self):
        pass


class FakeTorch:
    """Just enough of torch to drive the step logic with a simulated clock."""

    Tensor = type("Tensor", (), {})
    int64, int32 = "int64", "int32"

    def __init__(self):
        self.now, self.grad = 0.0, True

    def is_grad_enabled(self):
        return self.grad

    def save(self, seconds):
        self.now += seconds
        return "saved"


class BetweenStepsTest(unittest.TestCase):
    """What the time between two steps is reported as."""

    def setUp(self):
        Recorder.messages = []
        for p in (
            mock.patch.object(calibrate_hook, "HookServer", Recorder),
            mock.patch.object(calibrate_hook, "_MANUAL", False),
            mock.patch.object(calibrate_hook, "_AUTO_HOOK", None),
            mock.patch.object(calibrate_hook, "_synchronize", lambda: None),
        ):
            p.start()
            self.addCleanup(p.stop)
        self.torch = FakeTorch()
        self.instrument = _auto.Instrument(self.torch, clock=lambda: self.torch.now)
        self.instrument._discovering = False
        self.instrument.time_saves(self.torch, "save")
        self.addCleanup(self.instrument.uninstall)

    def step(self):
        i, optimizer = self.instrument, mock.Mock(param_groups=[])
        i._on_forward((), {}, i._batch, ())
        self.torch.now += 0.25
        i._on_optimizer_pre(optimizer, (), {})
        i._on_optimizer_post(optimizer, (), {})
        return Recorder.messages[-1]

    def test_saving_a_checkpoint_is_not_data_wait(self):
        # Regression: a 6 s torch.save was reported as 6 s of waiting for data,
        # and the advice was to add DataLoader workers.
        self.step()
        self.assertEqual(self.torch.save(6.0), "saved")
        self.torch.now += 0.5  # really waiting for data
        s = self.step()
        self.assertEqual((s["checkpoint_s"], s["data_s"], s["step_s"]), (6.0, 0.5, 0.75))
        s = self.step()
        self.assertEqual((s.get("checkpoint_s"), s["data_s"], s["step_s"]), (None, 0.0, 0.25))

    def test_a_checkpoint_beside_an_evaluation_is_still_reported(self):
        self.step()
        self.torch.save(2.0)
        self.torch.grad = False
        self.instrument._on_forward((), {}, self.instrument._batch, ())
        self.torch.now += 5.0
        self.torch.grad = True
        s = self.step()
        self.assertEqual((s["checkpoint_s"], s["step_s"]), (2.0, 0.25))
        self.assertNotIn("data_s", s)

    def test_saving_in_the_background_does_not_count(self):
        self.step()
        t = threading.Thread(target=self.torch.save, args=(6.0,))
        t.start()
        t.join()
        self.assertNotIn("checkpoint_s", self.step())

    def test_uninstall_restores_the_original(self):
        self.instrument.uninstall()
        self.step()
        self.torch.save(6.0)
        self.assertNotIn("checkpoint_s", self.step())


class ImportHookTest(unittest.TestCase):
    def test_a_module_is_patched_as_it_is_imported(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "late_module.py"), "w") as f:
                f.write("value = 1\n")
            seen = []
            finder = _auto._AfterImport("late_module", lambda m: seen.append(m.value))
            with mock.patch.object(sys, "path", [d, *sys.path]), mock.patch.object(
                sys, "meta_path", [finder, *sys.meta_path]
            ):
                import late_module  # noqa: F401,PLC0415
            sys.modules.pop("late_module", None)
        self.assertEqual(seen, [1])


if torch is not None:

    class SelfAttention(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.q = nn.Linear(d, d)

        def forward(self, x):
            q = self.q(x)
            return torch.softmax(q @ q.transpose(1, 2), -1) @ q

    class TinyLM(nn.Module):
        def __init__(self, d=16):
            super().__init__()
            self.embed = nn.Embedding(50, d)
            self.attn = SelfAttention(d)
            self.head = nn.Linear(d, 50)

        def forward(self, input_ids, attention_mask=None):
            return self.head(self.attn(self.embed(input_ids)))


def batch(rows=2, length=8, real=5):
    ids = torch.randint(0, 50, (rows, length))
    mask = torch.zeros(rows, length, dtype=torch.long)
    mask[:, :real] = 1
    return ids, mask


@unittest.skipIf(torch is None, "PyTorch is not installed")
class InstrumentTest(unittest.TestCase):
    def setUp(self):
        Recorder.messages = []
        patches = [
            mock.patch.object(calibrate_hook, "HookServer", Recorder),
            mock.patch.object(calibrate_hook, "_MANUAL", False),
            mock.patch.object(calibrate_hook, "_AUTO_HOOK", None),
            mock.patch.object(calibrate_hook, "_GLOBAL", None),
            mock.patch.object(_auto, "_GPU_DEVICES", ("cuda", "mps", "cpu")),
            mock.patch("sys.stderr", new_callable=io.StringIO),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.instrument = _auto.Instrument(torch)
        self.assertTrue(self.instrument.install(), "PyTorch optimizer hooks")
        self.addCleanup(self.instrument.uninstall)

    def steps(self):
        return [m for m in Recorder.messages if m["type"] == "step"]

    def train(self, model, steps=3, accumulate=1, forward=None):
        opt = torch.optim.SGD(model.parameters(), 0.1)
        for _ in range(steps):
            for _ in range(accumulate):
                # Not `forward or model`: compiled modules define __len__.
                (model if forward is None else forward)(*batch()).sum().backward()
            opt.step()
            opt.zero_grad()

    def test_counts_real_tokens_and_declares_flops(self):
        model = TinyLM()
        self.train(model)
        steps = self.steps()
        self.assertEqual([s["step"] for s in steps], [1, 2, 3])
        # Regression: the embedding table, which is only looked up, was counted.
        n = sum(p.numel() for p in (*model.attn.parameters(), *model.head.parameters()))
        for s in steps:
            self.assertEqual((s["tokens"], s["samples"]), (10, 2))
            self.assertEqual(s["flops"], 6.0 * n * 10)
        self.assertNotIn("data_s", steps[0])
        self.assertIn("data_s", steps[1])

    def test_a_tied_embedding_is_counted_once(self):
        model = TinyLM()
        model.head.weight = model.embed.weight
        self.train(model)
        n = sum(p.numel() for p in model.parameters())
        self.assertEqual(self.steps()[0]["flops"], 6.0 * n * 10)

    def test_gradient_accumulation_is_one_step(self):
        self.train(TinyLM(), steps=2, accumulate=3)
        self.assertEqual([s["tokens"] for s in self.steps()], [30, 30])

    def test_evaluation_is_not_counted_as_data_wait(self):
        model = TinyLM()
        opt = torch.optim.SGD(model.parameters(), 0.1)
        for i in range(3):
            model(*batch()).sum().backward()
            opt.step()
            if i == 1:
                with torch.no_grad():
                    model(*batch())
        steps = self.steps()
        self.assertEqual([s["tokens"] for s in steps], [10, 10, 10])
        self.assertIn("data_s", steps[1])
        self.assertNotIn("data_s", steps[2])

    def test_forward_inside_optimizer_step_like_lightning(self):
        model = TinyLM()
        opt = torch.optim.SGD(model.parameters(), 0.1)

        def closure():
            opt.zero_grad()
            loss = model(*batch()).sum()
            loss.backward()
            return loss

        for _ in range(3):
            opt.step(closure)
        self.assertEqual([s["tokens"] for s in self.steps()], [10, 10, 10])

    def test_a_loss_module_is_not_mistaken_for_the_model(self):
        model, loss_fn = TinyLM(), nn.MSELoss()
        self.train(model, forward=lambda ids, mask: loss_fn(model(ids), torch.zeros(2, 8, 50)))
        self.assertEqual(self.instrument.info.name, "TinyLM")

    def test_non_transformers_get_timings_but_no_flops(self):
        model = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 1))
        opt = torch.optim.SGD(model.parameters(), 0.1)
        for _ in range(2):
            model(torch.randn(6, 4)).sum().backward()
            opt.step()
        steps = self.steps()
        self.assertEqual([s["samples"] for s in steps], [6, 6])
        self.assertTrue(all("flops" not in s and "tokens" not in s for s in steps))

    def test_the_scripts_own_hook_wins(self):
        calibrate_hook.start(flops_per_token=1.0)
        self.train(TinyLM())
        self.assertEqual(self.steps(), [])

    def test_compiled_models_are_counted_once(self):
        model = TinyLM()
        try:
            compiled = torch.compile(model, backend="aot_eager", fullgraph=True)
            with torch.no_grad():  # availability probe, not a training call
                compiled(*batch())
        except Exception as e:  # torch.compile is unavailable on some Pythons
            self.skipTest(f"torch.compile unavailable: {e}")
        self.train(model, forward=compiled)
        self.assertEqual([s["tokens"] for s in self.steps()], [10, 10, 10])

    def test_a_real_checkpoint_is_timed_and_loads_again(self):
        model = TinyLM()
        opt = torch.optim.SGD(model.parameters(), 0.1)
        for i in range(3):
            model(*batch()).sum().backward()
            opt.step()
            if i == 1:
                buffer = io.BytesIO()
                torch.save(model.state_dict(), buffer)
        steps = self.steps()
        self.assertNotIn("checkpoint_s", steps[1])
        self.assertGreater(steps[2]["checkpoint_s"], 0.0)
        buffer.seek(0)
        self.assertEqual(set(torch.load(buffer)), set(model.state_dict()))

    def test_the_model_is_left_untouched(self):
        model = TinyLM()
        self.train(model)
        self.assertNotIn(b"calibrate", pickle.dumps(model.state_dict()))
        self.assertFalse(model._forward_pre_hooks or model._forward_hooks)


if __name__ == "__main__":
    unittest.main()
