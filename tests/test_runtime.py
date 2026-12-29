import os, tempfile, unittest
from pathlib import Path
import torch
from nor.common.data import Store, under
from nor.operators.execution_dynamics import Dynamics
from nor.operators import s2
from nor.action_operator import oracle


class Runtime(unittest.TestCase):
    def test_escape(self):
        with self.assertRaises(ValueError):
            under(Path("/a"), "../b")

    def test_corruption(self):
        with tempfile.TemporaryDirectory() as folder:
            s = Store.__new__(Store)
            s.restored = Path(folder)
            (s.restored / "bad").write_bytes(b"bad")
            s.record = lambda _: ("unused", 0, 3, "0" * 64, None)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                s.read("bad", "")
            with self.assertRaises(FileNotFoundError):
                s.read("missing", "")

    def test_causal(self):
        torch.manual_seed(42)
        net = Dynamics("causal", 4, 51, torch.eye(8))
        x = torch.randn(2, 51)
        u = torch.randn(2, 8, 16)
        before = net(x, u)
        u[:, 4:] += 1
        torch.testing.assert_close(before[:, :4], net(x, u)[:, :4])

    def test_oracle(self):
        y = torch.ones(2, 8, 7)
        mask = torch.arange(8) < torch.tensor([3, 8])[:, None]
        y[~mask] = 23
        self.assertLess(oracle(torch.ones(8, 1), y, mask), 1e-12)

    def test_heads(self):
        x = torch.zeros(1, 8, 7, 4096)
        for name in s2.names:
            with self.subTest(name=name):
                self.assertEqual(s2.Head(name)(x).shape, (1, 8, 7))

    @unittest.skipUnless(
        os.getenv("NOR_INTEGRATION") == "1", "needs verified Stage 7-B data"
    )
    def test_reference(self):
        from nor.cli import main

        main(["parity", "--device", "cpu"])
        for task in ("action-train", "forward-train"):
            main([task, "--device", "cpu", "--steps", "2"])
