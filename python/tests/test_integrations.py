"""The Trainer and Lightning callbacks, driven in the order the frameworks call them.

The frameworks are replaced by stand-ins, so these run without them. The call
order was taken from ``Trainer._maybe_log_save_evaluate`` and Lightning's
``_TrainingEpochLoop``.
"""

import os
import sys
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from calibrate_hook import Hook, integrations  # noqa: E402

DATA, TRAIN = 0.25, 0.75


class Recorder:
    """Stands in for the socket server."""

    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)

    def close(self):
        pass


class CallbackTest(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.started = []
        self.server = Recorder()
        self.hook = Hook(
            flops_per_token=10.0, sync="none", server=self.server, clock=lambda: self.now
        )

        def start(**kwargs):
            self.started.append(kwargs)
            return self.hook

        self.patch(mock.patch.object(integrations, "start", start))

    def patch(self, patcher):
        patcher.start()
        self.addCleanup(patcher.stop)

    def steps(self):
        return self.server.messages

    def assert_not_data_wait(self):
        """The last step leaves out the time spent before it."""
        self.assertNotIn("data_s", self.steps()[-1])
        self.assertEqual(self.steps()[-1]["step_s"], TRAIN)


class TrainerCallbackTest(CallbackTest):
    def setUp(self):
        super().setUp()
        framework = types.ModuleType("transformers")
        framework.TrainerCallback = type("TrainerCallback", (), {})
        self.patch(mock.patch.dict(sys.modules, {"transformers": framework}))
        self.args = types.SimpleNamespace(world_size=1)
        self.state = types.SimpleNamespace(num_input_tokens_seen=0)
        self.model = object()
        self.callback = integrations.hf_callback(seq_len=128)

    def fire(self, event, **kwargs):
        # The Trainer passes everything it has to every event.
        getattr(self.callback, event)(
            self.args, self.state, object(), model=self.model, optimizer=object(), **kwargs
        )

    def step(self, tokens=0, evaluate=0.0, save=0.0):
        """One optimizer step. ``tokens`` is per process; the Trainer sums them."""
        self.now += DATA
        self.fire("on_step_begin")
        self.state.num_input_tokens_seen += tokens * self.args.world_size
        self.now += TRAIN
        self.fire("on_step_end")
        if evaluate:
            self.now += evaluate
            self.fire("on_evaluate", metrics={})
        if save:
            self.now += save
            self.fire("on_save")

    def test_steps_carry_data_wait_and_tokens(self):
        self.fire("on_train_begin")
        for tokens in (1000, 1000, 600):
            self.step(tokens)
        self.assertIs(self.started[0]["model"], self.model)
        self.assertEqual(self.started[0]["seq_len"], 128)
        first, second, third = self.steps()
        self.assertNotIn("data_s", first)
        self.assertEqual((second["data_s"], second["step_s"]), (DATA, DATA + TRAIN))
        self.assertEqual([s["tokens"] for s in self.steps()], [1000, 1000, 600])
        self.assertEqual(third["flops"], 6000.0)

    def test_evaluating_and_saving_are_not_data_wait(self):
        self.fire("on_train_begin")
        for other in ({"evaluate": 30.0}, {"save": 6.0}, {"evaluate": 30.0, "save": 6.0}):
            with self.subTest(other):
                self.step(**other)
                self.step()
                self.assert_not_data_wait()
                self.step()
                self.assertEqual(self.steps()[-1]["data_s"], DATA, "measured again")

    def test_each_process_reports_only_its_own_tokens(self):
        # Regression: the Trainer's count covers all processes and every rank
        # reported it, so four GPUs showed four times the throughput and MFU.
        self.args.world_size = 4
        self.fire("on_train_begin")
        self.step(1000)
        self.step(1000)
        self.assertEqual([s["tokens"] for s in self.steps()], [1000, 1000])

    def test_a_resumed_run_does_not_count_earlier_tokens(self):
        # Regression: the first step claimed all tokens of the run so far.
        self.state.num_input_tokens_seen = 5_000_000
        self.fire("on_train_begin")
        self.step(1000)
        self.assertEqual(self.steps()[0]["tokens"], 1000)

    def test_steps_are_reported_without_token_counting(self):
        self.fire("on_train_begin")
        self.step()
        self.assertEqual(self.steps()[0]["step_s"], TRAIN)
        self.assertNotIn("tokens", self.steps()[0])


class LightningCallbackTest(CallbackTest):
    def setUp(self):
        super().setUp()
        package = types.ModuleType("lightning")
        framework = types.ModuleType("lightning.pytorch")
        framework.Callback = type("Callback", (), {})
        self.patch(
            mock.patch.dict(
                sys.modules, {"lightning": package, "lightning.pytorch": framework}
            )
        )
        self.model = object()
        self.callback = integrations.lightning_callback(tokens_fn=lambda b: b["tokens"])

    def fire(self, event, *args):
        getattr(self.callback, event)(object(), self.model, *args)

    def save(self):
        # Called while the checkpoint is put together, before it is written.
        self.fire("on_save_checkpoint", {})
        self.now += 6.0

    def step(self, batch=None, validate=0.0, save=False):
        batch = {"tokens": 1000} if batch is None else batch
        self.now += DATA
        self.fire("on_train_batch_start", batch, 0)
        self.now += TRAIN
        self.fire("on_train_batch_end", None, batch, 0)
        if validate:
            self.now += validate
            self.fire("on_validation_end")
        if save:  # ModelCheckpoint always runs after the other callbacks
            self.save()

    def test_steps_carry_data_wait_and_tokens(self):
        self.fire("on_train_start")
        self.step()
        self.step()
        self.assertIs(self.started[0]["model"], self.model)
        second = self.steps()[1]
        self.assertEqual((second["data_s"], second["step_s"]), (DATA, DATA + TRAIN))
        self.assertEqual((second["tokens"], second["flops"]), (1000, 10_000.0))

    def test_validating_and_saving_are_not_data_wait(self):
        self.fire("on_train_start")
        for other in ({"validate": 30.0}, {"save": True}, {"validate": 30.0, "save": True}):
            with self.subTest(other):
                self.step(**other)
                self.step()
                self.assert_not_data_wait()
                self.step()
                self.assertEqual(self.steps()[-1]["data_s"], DATA, "measured again")

    def test_the_sanity_check_before_training_is_harmless(self):
        self.fire("on_validation_end")
        self.assertEqual(self.steps(), [])

    def test_a_failing_tokens_fn_does_not_stop_training(self):
        self.fire("on_train_start")
        self.step(batch={})
        self.assertEqual(self.steps()[0]["step_s"], TRAIN)
        self.assertNotIn("tokens", self.steps()[0])


if __name__ == "__main__":
    unittest.main()
