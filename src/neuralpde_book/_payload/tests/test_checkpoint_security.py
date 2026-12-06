"""Restricted deserialization, actual checkpoint round-trip and source policy."""

import ast
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import zipfile


ROOT = Path(__file__).resolve().parents[1]


def _qualified_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return _qualified_name(node.value) + "." + node.attr
    return ""


def _unrestricted_calls(source):
    tree = ast.parse(source)
    aliases = {"torch": "torch", "pickle": "pickle"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for entry in node.names:
                aliases[entry.asname or entry.name.split(".")[0]] = (
                    entry.name if entry.asname else entry.name.split(".")[0]
                )
        elif isinstance(node, ast.ImportFrom) and node.module:
            for entry in node.names:
                aliases[entry.asname or entry.name] = node.module + "." + entry.name
    unsafe = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _qualified_name(node.func)
        head, _, rest = name.partition(".")
        name = aliases.get(head, head) + ("." + rest if rest else "")
        if name in {"torch.load", "torch.serialization.load"}:
            flag = next((kw.value for kw in node.keywords if kw.arg == "weights_only"), None)
            if not isinstance(flag, ast.Constant) or flag.value is not True:
                unsafe.append((node.lineno, name))
            if any(kw.arg == "pickle_module" for kw in node.keywords):
                unsafe.append((node.lineno, name + " custom pickle module"))
        elif name in {"pickle.load", "pickle.loads", "dill.load", "dill.loads",
                      "cloudpickle.load", "cloudpickle.loads"}:
            unsafe.append((node.lineno, name))
        elif name == "torch.serialization.add_safe_globals":
            unsafe.append((node.lineno, name))
    return unsafe


class CheckpointSourcePolicyTests(unittest.TestCase):
    def test_every_production_torch_load_is_explicitly_restricted(self):
        unsafe = []
        for path in sorted(ROOT.rglob("*.py")):
            relative = path.relative_to(ROOT)
            if path.name.startswith("test_") or "tests" in relative.parts:
                continue
            unsafe.extend((relative.as_posix(), line, name) for line, name in
                          _unrestricted_calls(path.read_text(encoding="utf-8-sig")))
        self.assertEqual(unsafe, [], repr(unsafe))

    def test_policy_catches_aliases_omitted_flags_and_global_allowlists(self):
        source = """
import torch as t
from torch import load as read
from torch.serialization import load as deserialize
import pickle as p
t.load(path, weights_only=False)
read(path)
deserialize(path, **options)
t.load(path, weights_only=True)
p.loads(data)
t.serialization.add_safe_globals([unknown])
"""
        self.assertEqual(len(_unrestricted_calls(source)), 5)


class _MaliciousPickle:
    def __init__(self, marker):
        self.marker = str(marker)

    def __reduce__(self):
        expression = "__import__('pathlib').Path(" + repr(self.marker) + ").write_text('executed')"
        return eval, (expression,)


class CheckpointSecurityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        import torch
        import book_checkpoint_io
        cls.np, cls.torch, cls.io = np, torch, book_checkpoint_io
        cls.io._require_patched_torch()

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)

    def test_malicious_pickle_cannot_execute_through_public_loaders(self):
        from chapters.ch04_depth.common import load_checkpoint
        marker = self.directory / "executed.txt"
        path = self.directory / "malicious.pt"
        self.torch.save({"payload": _MaliciousPickle(marker)}, path)
        self.assertFalse(marker.exists())
        before = set(self.torch.serialization.get_safe_globals())
        for loader in (self.io.load_checkpoint, load_checkpoint):
            with self.subTest(loader=loader.__module__):
                with self.assertRaises(ValueError):
                    loader(path)
                self.assertFalse(marker.exists())
                self.assertEqual(set(self.torch.serialization.get_safe_globals()), before)

    def test_ambient_application_allowlist_cannot_enable_a_pickle_payload(self):
        marker = self.directory / "executed.txt"
        path = self.directory / "ambient.pt"
        self.torch.save(_MaliciousPickle(marker), path)
        before = set(self.torch.serialization.get_safe_globals())
        with self.torch.serialization.safe_globals([eval]):
            with self.assertRaisesRegex(RuntimeError, "unreviewed ambient safe globals"):
                self.io.load_checkpoint(path, allow_numpy=True)
        self.assertFalse(marker.exists())
        self.assertEqual(set(self.torch.serialization.get_safe_globals()), before)

    def test_stock_torch_allowlist_after_real_adam_is_accepted_unchanged(self):
        torch = self.torch
        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        model(torch.ones(1, 1)).square().sum().backward()
        optimizer.step()
        before = set(torch.serialization.get_safe_globals())
        self.assertTrue(before)
        self.assertLessEqual(before, self.io._stock_torch_globals())
        path = self.directory / "stock.pt"
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, path)
        actual = self.io.load_checkpoint(path)
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, actual["model"][key]))
        self.assertEqual(set(torch.serialization.get_safe_globals()), before)

    def test_spoofed_stock_name_does_not_authorize_an_application_class(self):
        pretend = type("_MeshLayout", (), {"__module__": "torch.distributed._mesh_layout"})
        before = set(self.torch.serialization.get_safe_globals())
        with self.torch.serialization.safe_globals([pretend]):
            with mock.patch.object(self.torch, "load") as load:
                with self.assertRaisesRegex(RuntimeError, "unreviewed ambient safe globals"):
                    self.io.load_checkpoint(self.directory / "unused.pt")
                load.assert_not_called()
        self.assertEqual(set(self.torch.serialization.get_safe_globals()), before)

    def test_vulnerable_or_prerelease_torch_is_rejected_before_loading(self):
        for version in ("2.5.1", "2.6.0rc1", "2.6.0a0+gitabc", "unknown"):
            with self.subTest(version=version), mock.patch.object(self.torch, "__version__", version):
                with mock.patch.object(self.torch, "load") as load:
                    with self.assertRaisesRegex(RuntimeError, "PyTorch >= 2.6.0 final"):
                        self.io.load_checkpoint(self.directory / "does-not-exist.pt")
                    load.assert_not_called()

    def test_real_depth_checkpoint_optimizer_and_rng_round_trip(self):
        from chapters.ch04_depth.common import CoordinateNet, load_checkpoint, tensor
        from chapters.ch04_depth.training import checkpoint, defaults
        torch, np = self.torch, self.np
        torch.manual_seed(104)
        model = CoordinateNet(width=4, depth=1)
        initial = {k: v.clone() for k, v in model.state_dict().items()}
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        points = tensor([[0.2, 0.3], [0.7, 0.8]])
        model(points).square().sum().backward()
        optimizer.step()
        array = np.arange(9, dtype=np.float64).reshape(3, 3)
        rng = np.random.RandomState(7).get_state()
        record = checkpoint(model, defaults("uzawa"), 0, 0.125, initial,
                            optimizer=optimizer.state_dict(), control=array.copy(),
                            multiplier=-array, next_multiplier=array * 0.5,
                            source_scale=np.float64(0.25), numpy_rng=rng,
                            torch_rng=torch.get_rng_state())
        path = self.directory / "depth.pt"
        torch.save(record, path)
        before = set(torch.serialization.get_safe_globals())
        restored, loaded = load_checkpoint(path)
        self.assertEqual(set(torch.serialization.get_safe_globals()), before)
        self.assertEqual(loaded["source_identity"], record["source_identity"])
        self.assertTrue(torch.equal(model(points), restored(points)))
        for name in ("control", "multiplier", "next_multiplier"):
            np.testing.assert_array_equal(loaded[name], record[name])
            self.assertEqual(loaded[name].dtype, record[name].dtype)
        self.assertEqual(loaded["source_scale"], record["source_scale"])
        self.assertEqual(type(loaded["source_scale"]), np.float64)
        np.testing.assert_array_equal(loaded["numpy_rng"][1], rng[1])
        self.assertEqual(loaded["numpy_rng"][:1] + loaded["numpy_rng"][2:], rng[:1] + rng[2:])
        self.assertTrue(torch.equal(loaded["torch_rng"], record["torch_rng"]))
        restored_optimizer = torch.optim.Adam(restored.parameters(), lr=0.001)
        restored_optimizer.load_state_dict(loaded["optimizer"])
        for net, opt in ((model, optimizer), (restored, restored_optimizer)):
            opt.zero_grad()
            net(points).square().sum().backward()
            opt.step()
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, restored.state_dict()[key]), key)

    def test_numpy_metadata_requires_explicit_opt_in(self):
        path = self.directory / "numpy.pt"
        self.torch.save({"array": self.np.arange(4, dtype=self.np.float64)}, path)
        with self.assertRaises(ValueError):
            self.io.load_checkpoint(path)
        loaded = self.io.load_checkpoint(path, allow_numpy=True)
        self.np.testing.assert_array_equal(loaded["array"], self.np.arange(4))

    def test_numpy_one_and_two_global_spellings_remain_restricted(self):
        path = self.directory / "native.pt"
        self.torch.save({"rng": self.np.random.RandomState(3).get_state()}, path)
        alternate = self.directory / "alternate.pt"
        changed = False
        with zipfile.ZipFile(path) as source, zipfile.ZipFile(alternate, "w") as destination:
            for member in source.infolist():
                data = source.read(member.filename)
                if member.filename.endswith("/data.pkl"):
                    old, new = b"numpy._core.multiarray\n", b"numpy.core.multiarray\n"
                    if old not in data:
                        old, new = new, old
                    self.assertIn(old, data)
                    data = data.replace(old, new)
                    changed = True
                destination.writestr(member, data)
        self.assertTrue(changed)
        actual = self.io.load_checkpoint(alternate, allow_numpy=True)["rng"]
        self.np.testing.assert_array_equal(actual[1], self.np.random.RandomState(3).get_state()[1])

    def test_object_and_string_numpy_metadata_are_rejected_and_scope_restored(self):
        before = set(self.torch.serialization.get_safe_globals())
        for array in (self.np.array(["unsupported"]), self.np.array([object()], dtype=object)):
            with self.subTest(dtype=str(array.dtype)):
                path = self.directory / "unsupported.pt"
                self.torch.save({"array": array}, path)
                with self.assertRaises(ValueError):
                    self.io.load_checkpoint(path, allow_numpy=True)
                self.assertEqual(set(self.torch.serialization.get_safe_globals()), before)


if __name__ == "__main__":
    unittest.main()
