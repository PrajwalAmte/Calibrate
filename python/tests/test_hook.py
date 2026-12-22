import json
import os
import socket
import sys
import tempfile
import time
import types
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import calibrate_hook  # noqa: E402
from calibrate_hook import Hook, transformer_flops_per_token  # noqa: E402
from calibrate_hook._server import HookServer, socket_path  # noqa: E402


class FakeClock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt


def read_lines(sock, n, timeout=5.0):
    sock.settimeout(timeout)
    buf = b""
    deadline = time.time() + timeout
    while buf.count(b"\n") < n and time.time() < deadline:
        chunk = sock.recv(65536)
        if not chunk:
            break
        buf += chunk
    return [json.loads(l) for l in buf.decode().splitlines() if l.strip()]


def connect(path, timeout=5.0):
    deadline = time.time() + timeout
    while True:
        try:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.connect(path)
            return s
        except OSError:
            if time.time() > deadline:
                raise
            time.sleep(0.05)


class BacklogTest(unittest.TestCase):
    def test_a_backlog_larger_than_the_socket_buffer_arrives_whole(self):
        # Attaching mid-run: macOS accepts only 8 KiB before send() would block.
        with tempfile.TemporaryDirectory(dir="/tmp") as d:
            server = HookServer({"v": 1, "type": "hello", "pid": 1}, d)
            for i in range(64):
                server.publish({"v": 1, "type": "step", "step": i, "pad": "x" * 400})
            client = connect(socket_path(hook_dir=d))
            lines = read_lines(client, 65)
            self.assertEqual(len(lines), 65)
            server.publish({"v": 1, "type": "step", "step": 64})
            self.assertEqual(read_lines(client, 1)[0]["step"], 64, "still connected")
            client.close()
            server.close()


class FlopsTest(unittest.TestCase):
    def test_full_and_lora(self):
        self.assertEqual(transformer_flops_per_token(1e9), 6e9)
        self.assertEqual(transformer_flops_per_token(1e9, mode="lora"), 4e9)
        with_attn = transformer_flops_per_token(1e9, n_layers=2, hidden_size=4, seq_len=8)
        self.assertEqual(with_attn, 6e9 + 12 * 2 * 4 * 8)
        with self.assertRaises(ValueError):
            transformer_flops_per_token(1, mode="bogus")


class HookTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="cal-hook-")

    def make(self, **kw):
        clock = FakeClock()
        hook = Hook(flops_per_token=10.0, sync="none", hook_dir=self.dir, clock=clock, **kw)
        self.addCleanup(hook.close)
        return hook, clock

    def test_socket_path_and_permissions(self):
        hook, _ = self.make()
        self.assertEqual(hook.socket_path, socket_path(os.getpid(), self.dir))
        mode = os.stat(hook.socket_path).st_mode & 0o777
        self.assertEqual(mode & 0o077, 0, "socket must not be group/world accessible")

    def test_steps_are_published_with_data_wait_and_flops(self):
        hook, clock = self.make(rank=3, world_size=8)
        s = connect(hook.socket_path)
        self.addCleanup(s.close)
        hello = read_lines(s, 1)[0]
        self.assertEqual(hello["type"], "hello")
        self.assertEqual(hello["pid"], os.getpid())
        self.assertEqual(hello["rank"], 3)
        self.assertEqual(hello["v"], 1)

        for _ in range(3):
            clock.advance(0.2)  # data loading before the step
            with hook.step(tokens=100):
                clock.advance(0.8)
        # Wait until the accept loop has registered us before checking.
        steps = read_lines(s, 3)
        self.assertEqual([m["step"] for m in steps], [1, 2, 3])
        first, second = steps[0], steps[1]
        self.assertNotIn("data_s", first, "first step has no previous end")
        self.assertAlmostEqual(second["data_s"], 0.2)
        self.assertAlmostEqual(second["step_s"], 1.0, msg="step_s includes data wait")
        self.assertEqual(second["flops"], 1000.0)
        self.assertNotIn("compute_s", second, "phases need sync='phases'")

    def test_backlog_is_replayed_to_late_watchers(self):
        hook, clock = self.make()
        for _ in range(5):
            with hook.step(tokens=1):
                clock.advance(0.1)
        s = connect(hook.socket_path)
        self.addCleanup(s.close)
        msgs = read_lines(s, 6)
        self.assertEqual(msgs[0]["type"], "hello")
        self.assertEqual([m["step"] for m in msgs[1:]], [1, 2, 3, 4, 5])

    def test_phases_reported_only_with_phase_sync(self):
        clock = FakeClock()
        hook = Hook(sync="phases", hook_dir=self.dir, clock=clock)
        self.addCleanup(hook.close)
        s = connect(hook.socket_path)
        self.addCleanup(s.close)
        read_lines(s, 1)
        with hook.step():
            with hook.phase("compute"):
                clock.advance(0.6)
            with hook.phase("optimizer"):
                clock.advance(0.1)
        msg = read_lines(s, 1)[0]
        self.assertAlmostEqual(msg["compute_s"], 0.6)
        self.assertAlmostEqual(msg["optimizer_s"], 0.1)

    def test_checkpoint_time_is_reported_apart(self):
        hook, clock = self.make()
        s = connect(hook.socket_path)
        self.addCleanup(s.close)
        for save in (0.0, 6.0, 0.0):
            if save:
                with hook.checkpoint():
                    clock.advance(save)
            clock.advance(0.2)
            with hook.step():
                clock.advance(0.8)
        first, second, third = read_lines(s, 4)[1:]
        self.assertAlmostEqual(second["checkpoint_s"], 6.0)
        self.assertAlmostEqual(second["data_s"], 0.2)
        self.assertAlmostEqual(second["step_s"], 1.0)
        self.assertNotIn("checkpoint_s", first)
        self.assertNotIn("checkpoint_s", third)

    def test_never_raises_into_training(self):
        hook = Hook(hook_dir="/definitely/not/a/dir", sync="none")
        self.assertIsNone(hook.socket_path)
        with hook.step(tokens=1):
            pass
        hook.step_end()  # unmatched end is harmless
        hook.close()
        with self.assertRaises(ValueError):
            Hook(sync="sometimes")

    def test_close_removes_socket(self):
        hook, _ = self.make()
        path = hook.socket_path
        self.assertTrue(os.path.exists(path))
        hook.close()
        self.assertFalse(os.path.exists(path))

    @unittest.skipUnless(hasattr(os, "fork"), "needs fork")
    def test_forked_child_does_not_remove_parent_socket(self):
        hook, _ = self.make()
        pid = os.fork()
        if pid == 0:  # DataLoader-worker-like child
            hook.close()
            hook._server.publish({"type": "step"})
            os._exit(0)
        os.waitpid(pid, 0)
        self.assertTrue(os.path.exists(hook.socket_path))


class Parameter:
    requires_grad = True

    def numel(self):
        return 1000


class FakeModel:
    def __init__(self, layer=object, **config):
        self.config = types.SimpleNamespace(**config)
        self.layer = layer()

    def parameters(self):
        return [Parameter()]

    def modules(self):
        return [self, self.layer]


class MixtureOfExpertsTest(unittest.TestCase):
    def tearDown(self):
        calibrate_hook.stop()

    def test_recognised_by_config_or_layer_names(self):
        sparse_block = type("Ernie4_5_MoeSparseMoeBlock", (), {})
        for moe in (
            FakeModel(num_experts=64),
            FakeModel(num_local_experts=8),
            FakeModel(moe_num_experts=64),
            FakeModel(ffn_config={"moe_num_experts": 16}),
            FakeModel(text_config=types.SimpleNamespace(n_routed_experts=256)),
            FakeModel(layer=sparse_block),
        ):
            self.assertTrue(calibrate_hook.is_mixture_of_experts(moe), vars(moe))
        homo_encoder = type("HomoEncoder", (), {})
        for dense in (FakeModel(), FakeModel(num_experts=1), FakeModel(layer=homo_encoder)):
            self.assertFalse(calibrate_hook.is_mixture_of_experts(dense), vars(dense))

    def test_flops_are_not_derived_from_the_full_size(self):
        # Regression: every expert was counted, 10x the real work for a 35B
        # model with 3B active parameters.
        with self.assertWarnsRegex(UserWarning, "flops_per_token"):
            h = calibrate_hook.start(
                model=FakeModel(num_experts=64), hook_dir=tempfile.mkdtemp(), sync="none"
            )
        self.assertIsNone(h.flops_per_token)

    def test_declared_flops_are_kept(self):
        h = calibrate_hook.start(
            model=FakeModel(num_experts=64),
            flops_per_token=5.0,
            hook_dir=tempfile.mkdtemp(),
            sync="none",
        )
        self.assertEqual(h.flops_per_token, 5.0)

    def test_dense_models_still_work(self):
        h = calibrate_hook.start(model=FakeModel(), hook_dir=tempfile.mkdtemp(), sync="none")
        self.assertEqual(h.flops_per_token, 6000)


class GlobalStartTest(unittest.TestCase):
    def tearDown(self):
        calibrate_hook.stop()

    def test_start_is_idempotent(self):
        d = tempfile.mkdtemp()
        a = calibrate_hook.start(flops_per_token=1.0, hook_dir=d, sync="none")
        b = calibrate_hook.start(flops_per_token=2.0, hook_dir=d, sync="none")
        self.assertIs(a, b)
        self.assertIs(calibrate_hook.get(), a)

    def test_flops_from_torch_model(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        m = torch.nn.Linear(10, 10)  # 110 params
        h = calibrate_hook.start(model=m, hook_dir=tempfile.mkdtemp(), sync="none")
        self.assertEqual(h.flops_per_token, 6 * 110)


class EmbeddingTest(unittest.TestCase):
    """Embedding tables are looked up, not multiplied."""

    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        self.nn = torch.nn
        self.addCleanup(calibrate_hook.stop)

    def flops(self, model):
        calibrate_hook.stop()
        return calibrate_hook.start(
            model=model, hook_dir=tempfile.mkdtemp(), sync="none"
        ).flops_per_token

    def test_lookup_tables_are_left_out(self):
        nn = self.nn
        head = nn.Linear(4, 2)  # 10 params
        scaled = type("ScaledWordEmbedding", (nn.Embedding,), {})
        for table in (nn.Embedding(100, 4), nn.EmbeddingBag(100, 4), scaled(100, 4)):
            self.assertEqual(self.flops(nn.Sequential(table, head)), 6 * 10)

    def test_a_table_shared_by_two_embeddings_is_left_out(self):
        nn = self.nn
        a, b = nn.Embedding(100, 4), nn.Embedding(100, 4)
        b.weight = a.weight
        self.assertEqual(self.flops(nn.ModuleList([a, b, nn.Linear(4, 2)])), 6 * 10)

    def test_a_tied_output_layer_is_counted_once(self):
        nn = self.nn
        table, head = nn.Embedding(100, 4), nn.Linear(4, 100, bias=False)
        head.weight = table.weight
        for order in ([table, head], [head, table]):
            self.assertEqual(self.flops(nn.ModuleList(order)), 6 * 400)

    def test_nothing_is_declared_for_a_model_of_only_tables(self):
        self.assertIsNone(self.flops(self.nn.Embedding(100, 4)))


if __name__ == "__main__":
    unittest.main()
