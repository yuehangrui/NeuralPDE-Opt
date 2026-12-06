"""Independent tiny-grid checks of validation-only diagnostic arithmetic."""
from pathlib import Path
import importlib.util
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments/ch03_physics_v1")]
from physics import P1System

SPEC = importlib.util.spec_from_file_location("ch03_diagnostic_physics_checks", Path(__file__).with_name("physics_checks.py"))
checks = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(checks)


class PhysicsCheckTests(unittest.TestCase):
    def setUp(self):
        self.system = P1System(3, .01)
        self.cache = checks.DiscreteCache(self.system)
        xy = self.system.mesh.nodes
        self.c = (1 + .2 * xy[:, 0] + .1 * xy[:, 1]).reshape(4, 4)
        self.f = (1 + xy[:, 0] - .3 * xy[:, 1]).reshape(4, 4)
        self.entry = self.cache.get(self.c, self.f)

    def independent_energy(self, values):
        """Element quadrature, not the diagnostic's assembled quadratic form."""
        mesh = self.system.mesh
        _, weights, phi = mesh.quadrature(4)
        nodal = np.asarray(values).ravel()[mesh.elements]
        y = nodal @ phi.T
        grad = np.einsum("ea,ead->ed", nodal, mesh.gradients)
        c = self.c.ravel()[mesh.elements] @ phi.T
        f = self.f.ravel()[mesh.elements] @ phi.T
        return float(np.sum(weights * (.5 * self.system.epsilon * np.sum(grad ** 2, axis=1)[:, None]
                                      + .5 * c * y ** 2 - f * y)))

    def test_direct_solution_stationarity_and_independent_energy_identity(self):
        matrix, load = self.system.assemble(self.c, self.f)
        ii = self.system.interior
        dense = np.zeros(self.system.size)
        dense[ii] = np.linalg.solve(matrix[ii][:, ii].toarray(), load[ii])
        np.testing.assert_allclose(self.entry["exact"], dense, rtol=1e-13, atol=1e-14)
        direct = checks.measure_field(self.cache, self.entry, dense.reshape(4, 4))
        self.assertLess(direct["lumped_dual_residual_relative"], 1e-13)
        trial = dense.copy()
        trial[ii] += np.asarray([.1, -.03, .07, -.02])
        result = checks.measure_field(self.cache, self.entry, trial.reshape(4, 4))
        expected_gap = self.independent_energy(trial) - self.independent_energy(dense)
        self.assertAlmostEqual(result["energy_gap_to_same_discrete"], expected_gap, places=14)
        self.assertAlmostEqual(expected_gap, result["half_energy_error_squared"], places=14)
        self.assertLess(abs(result["corrected_energy_identity_defect"]), 1e-14)
        error = trial - dense
        self.assertAlmostEqual(result["state_l2_error_to_same_discrete"],
                               float(np.sqrt(error @ (self.system.mass @ error))), places=14)

    def test_nonzero_boundary_is_preserved_and_requires_cross_term(self):
        trial = self.entry["exact"].copy()
        trial[0] = .2
        before = trial.copy()
        result = checks.measure_field(self.cache, self.entry, trial.reshape(4, 4))
        np.testing.assert_array_equal(trial, before)
        self.assertEqual(result["boundary_max"], .2)
        self.assertGreater(abs(result["uncorrected_energy_identity_defect"]), 1e-5)
        self.assertAlmostEqual(result["uncorrected_energy_identity_defect"],
                               result["boundary_stationarity_cross_term"], places=14)
        self.assertLess(abs(result["corrected_energy_identity_defect"]), 1e-14)

    def data(self):
        second = self.cache.get(self.c, 2 * self.f)["exact"].reshape(4, 4)
        return dict(c=np.stack([self.c, self.c]), f=np.stack([self.f, 2 * self.f]),
                    y=np.stack([self.entry["exact"].reshape(4, 4), second]),
                    sample_id=np.asarray(["tiny:val:0", "tiny:val:1"]))

    def test_cache_reuses_coefficient_and_solves_across_cases(self):
        data = self.data()
        for _ in range(2):
            result = checks.measure_predictions(self.cache, data, data["y"], data["sample_id"], "cf")
            self.assertEqual(len(result), 2)
        self.assertEqual(self.cache.counts(), dict(coefficient_matrices=1, source_loads=2,
                                                  coefficient_source_direct_solves=2))

    def test_shapes_ids_nonfinite_and_missing_sources_are_rejected(self):
        data = self.data()
        for change in ("shape", "ids", "duplicate_ids", "test_ids", "nonfinite", "missing_f"):
            candidate = {key: value.copy() for key, value in data.items()}
            prediction, ids = candidate["y"].copy(), candidate["sample_id"].copy()
            if change == "shape":
                prediction = prediction.reshape(2, 16)
            elif change == "ids":
                ids = ids[::-1]
            elif change == "duplicate_ids":
                candidate["sample_id"][1] = candidate["sample_id"][0]
            elif change == "test_ids":
                candidate["sample_id"] = np.asarray(["tiny:test:0", "tiny:test:1"])
            elif change == "nonfinite":
                prediction[0, 1, 1] = np.nan
            else:
                del candidate["f"]
            with self.subTest(change=change), self.assertRaises(ValueError):
                checks.measure_predictions(self.cache, candidate, prediction, ids, "cf")

    def test_fixed_source_is_one_and_norm_floor_does_not_erase_nonzero_norms(self):
        c = self.c[None]
        exact = self.cache.get(self.c, np.ones_like(self.c))["exact"].reshape(1, 4, 4)
        data = dict(c=c, y=exact, sample_id=np.asarray(["tiny:val:0"]))
        result = checks.measure_predictions(self.cache, data, exact, data["sample_id"], "fixed")
        self.assertEqual(result[0]["state_l2_error_to_same_discrete"], 0.)
        tiny = np.zeros(self.system.size)
        tiny[self.system.interior[0]] = 1e-200
        norm = checks._quadratic_norm(tiny, self.system.mass)
        self.assertGreater(norm, 0.)
        self.assertGreater(norm / max(0., checks.NORM_FLOOR), 0.)
        self.assertAlmostEqual(checks._norm(np.asarray([3e-200, 4e-200])) / 1e-200, 5., places=13)


if __name__ == "__main__":
    unittest.main()
