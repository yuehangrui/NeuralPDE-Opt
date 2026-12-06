"""Direct training must reject a problem differing from its labeled dataset."""
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from . import common
from .common import Config
from .data import create_train_val
from .training import train


class DirectTrainingDataContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="ch05-data-contract-")
        cls.root = Path(cls.temporary.name)
        cls.data = cls.root / "data"
        create_train_val(cls.data, counts=(2, 2), n=8)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def config(self, **values):
        return Config(method="mimo", grid=8, modes=2, epochs=1, batch=2,
                      fno_width=4, fno_depth=1, device="cpu", **values)

    def test_direct_training_rejects_each_mismatched_problem_parameter_before_output(self):
        for name, value in (("alpha", .002), ("lower", .2), ("upper", .9), ("state_cap", .25)):
            with self.subTest(name=name):
                output = self.root / ("bad-" + name)
                with self.assertRaisesRegex(ValueError, "(?i)(problem|dataset)"):
                    train(self.config(**{name: value}), output, self.data)
                self.assertFalse(output.exists())

    def test_matching_problem_and_grid_still_train(self):
        output = self.root / "valid"
        train(self.config(), output, self.data)
        self.assertTrue((output / "best.pt").is_file())
        self.assertTrue((output / "config.json").is_file())


class TrainingSourceIdentityContractTests(unittest.TestCase):
    def test_queue_dependency_is_bound_to_training_source_identity(self):
        source_root = Path(common.__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory(prefix="ch05-source-contract-") as directory:
            temporary_root = Path(directory)
            for relative in ("chapters/ch05", "chapters/ch05_delivery"):
                destination = temporary_root / relative
                destination.mkdir(parents=True)
                for source in (source_root / relative).glob("*.py"):
                    shutil.copy2(source, destination / source.name)
            temporary_common = temporary_root / "chapters/ch05_delivery/common.py"
            queue_key = "chapters/ch05_delivery/queue.py"
            temporary_queue = temporary_root / queue_key
            with mock.patch.object(common, "__file__", str(temporary_common)):
                before = common.source_hashes()
                temporary_queue.write_bytes(
                    temporary_queue.read_bytes() + b"\n# temporary source identity change\n"
                )
                after = common.source_hashes()
            self.assertIn(queue_key, before)
            self.assertEqual(set(before), set(after))
            self.assertNotEqual(before[queue_key], after[queue_key])
            self.assertEqual(
                {key for key in before if before[key] != after[key]}, {queue_key}
            )


if __name__ == "__main__":
    unittest.main()
