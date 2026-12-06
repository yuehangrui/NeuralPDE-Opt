"""Zero-reference metrics, finite extreme ratios and nested reference oracles."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from neuralpde_opt.chapter3.operator_training import P1Geometry, evaluate_arrays
from neuralpde_opt.chapter3.reaction import ReactionFEM, ReactionManufactured
from neuralpde_opt.chapter3.reference import (
    RELATIVE_NORM_FLOOR, Solution, analytic_errors, compare_p1, evaluate_p1, save_geometry,
)


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'chapters/ch03'))
SPEC = importlib.util.spec_from_file_location('ch03_repair_checked_evaluation', ROOT/'chapters/ch03/evaluation.py')
evaluation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluation)


class ConstantFields:
    def __init__(self, source=0.):
        self.forcing = source

    def reaction(self, points):
        return np.ones(points.shape[:-1])

    def source(self, points):
        return np.full(points.shape[:-1], self.forcing)


class MetricReferenceRepairTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        path = Path(self.temporary.name)/'geometry.npz'
        save_geometry(path, 4)
        self.geometry = P1Geometry(path)
        self.x = self.geometry.coordinates[..., 0]
        self.y = self.geometry.coordinates[..., 1]
        self.bump = self.x*(1-self.x)*self.y*(1-self.y)

    def test_zero_prediction_and_target_have_exact_zero_absolute_and_relative_errors(self):
        zeros = np.zeros((2,5,5))
        metrics = evaluate_arrays(zeros, zeros, self.geometry, ['a','b'])
        for group in ('mean','max'):
            self.assertTrue(all(value == 0. for value in metrics[group].values()))
        checked = evaluation.checked_metrics(zeros, dict(y=zeros, sample_id=np.array(['a','b'])), self.geometry)
        self.assertEqual(checked, metrics)
        json.dumps(metrics, allow_nan=False)

    def test_nonzero_against_zero_uses_norm_floor_and_keeps_absolute_norms(self):
        values = (self.x+2*self.y)[None]
        metrics = evaluate_arrays(values, np.zeros_like(values), self.geometry)['mean']
        self.assertAlmostEqual(metrics['absolute_l2'], np.sqrt(8/3), places=12)
        self.assertAlmostEqual(metrics['absolute_h1_seminorm'], np.sqrt(5), places=12)
        self.assertAlmostEqual(metrics['relative_l2']/(np.sqrt(8/3)/RELATIVE_NORM_FLOOR), 1., places=14)
        self.assertAlmostEqual(metrics['relative_h1_seminorm']/(np.sqrt(5)/RELATIVE_NORM_FLOOR), 1., places=14)

    def test_tiny_references_and_underflowing_squares_are_measured(self):
        base = (self.x+2*self.y)[None]
        for amplitude in (1e-16,1e-200):
            target = amplitude*base
            metrics = evaluate_arrays(2*target, target, self.geometry)['mean']
            self.assertAlmostEqual(metrics['absolute_l2']/(amplitude*np.sqrt(8/3)), 1., places=13)
            self.assertAlmostEqual(metrics['relative_l2']/(amplitude*np.sqrt(8/3)/RELATIVE_NORM_FLOOR), 1., places=13)
            self.assertAlmostEqual(metrics['absolute_h1_seminorm']/(amplitude*np.sqrt(5)), 1., places=13)

    def test_finite_huge_per_sample_metrics_have_finite_mean_without_sum_overflow(self):
        prediction = np.full((8,5,5), 1e294)
        metrics = evaluate_arrays(prediction, np.zeros_like(prediction), self.geometry)
        ratios = [row['relative_l2'] for row in metrics['per_sample']]
        self.assertTrue(all(np.isfinite(value) for value in ratios))
        self.assertGreater(ratios[0], np.finfo(float).max/len(ratios))
        self.assertTrue(np.isfinite(metrics['mean']['relative_l2']))
        self.assertAlmostEqual(metrics['mean']['relative_l2']/1e308, 1., places=13)
        self.assertEqual(metrics['mean']['absolute_h1_seminorm'], 0.)
        json.dumps(metrics, allow_nan=False)

    def test_independent_element_formula_agrees_for_zero_tiny_and_huge_fields(self):
        # Oracle uses only the small unit-amplitude nodal field, so its squares
        # do not share the overflow/underflow path under test.
        l2_unit = np.sqrt(self.bump.ravel()@(self.geometry.mass@self.bump.ravel()))
        for amplitude,count in ((1.,2),(1e-200,2),(2e294,64)):
            prediction = np.broadcast_to(amplitude*self.bump,(count,5,5)).copy()
            target = np.zeros_like(prediction)
            data = dict(y=target, sample_id=np.array([f'case{i}' for i in range(count)]))
            metrics = evaluation.checked_metrics(prediction, data, self.geometry)
            expected = amplitude*l2_unit/RELATIVE_NORM_FLOOR
            self.assertAlmostEqual(metrics['mean']['relative_l2']/expected, 1., places=12)
            json.dumps(metrics, allow_nan=False)

    def test_unrepresentable_metrics_and_invalid_inputs_fail_clearly(self):
        huge = np.full((1,5,5), np.finfo(float).max)
        with self.assertRaisesRegex(ValueError, 'representable'):
            evaluate_arrays(huge, np.zeros_like(huge), self.geometry)
        with self.assertRaisesRegex(ValueError, 'representable'):
            evaluate_arrays(huge, -huge, self.geometry)
        underflow = np.zeros((1,5,5)); underflow[0,2,2] = np.nextafter(0.,1.)
        with self.assertRaisesRegex(ValueError, 'representable'):
            evaluate_arrays(underflow, np.zeros_like(underflow), self.geometry)
        with self.assertRaises(ValueError):
            evaluate_arrays(np.empty((0,5,5)), np.empty((0,5,5)), self.geometry)
        invalid = np.zeros((1,5,5)); invalid[0,2,2] = np.nan
        with self.assertRaises(ValueError):
            evaluate_arrays(invalid, np.zeros_like(invalid), self.geometry)

    def test_ordinary_metrics_retain_every_previous_numerical_value(self):
        rng = np.random.default_rng(13)
        target = np.stack((self.bump,2*self.bump,3*self.bump))
        prediction = target+rng.normal(scale=.01,size=target.shape)
        error = prediction-target
        l2 = np.sqrt(self.geometry.l2_squared(error))
        h1 = np.sqrt(self.geometry.h1_squared(error))
        old = dict(absolute_l2=l2,relative_l2=l2/np.sqrt(self.geometry.l2_squared(target)),
                   absolute_h1_seminorm=h1,relative_h1_seminorm=h1/np.sqrt(self.geometry.h1_squared(target)),
                   boundary_max=np.max(np.abs(prediction.reshape(3,-1)[:,self.geometry.boundary]),axis=1))
        result = evaluate_arrays(prediction,target,self.geometry)
        for name,values in old.items():
            self.assertEqual(result['mean'][name],float(values.mean()))
            self.assertEqual(result['max'][name],float(values.max()))
            self.assertEqual([row[name] for row in result['per_sample']],list(values))

    def test_zero_source_independent_weak_residual_and_tiny_nonzero_errors(self):
        fem = ReactionFEM(4)
        fields = ConstantFields()
        solution = fem.solve(fields)
        self.assertTrue(np.array_equal(solution.values,np.zeros_like(solution.values)))
        self.assertEqual(fem.independent_weak_residual(fields,solution.values),0.)
        matrix,_,_ = fem.assemble(fields)
        values = self.bump.ravel()
        expected = np.linalg.norm((matrix@values)[fem.mesh.interior])/RELATIVE_NORM_FLOOR
        # Elementwise weak assembly and the assembled-matrix oracle sum terms
        # in different orders. The norm floor amplifies absolute roundoff, so
        # compare at float64 relative precision rather than exact equality.
        np.testing.assert_allclose(fem.independent_weak_residual(fields,values),expected,
                                   rtol=8*np.finfo(float).eps,atol=0.)
        tiny = fem.independent_weak_residual(fields,1e-200*values)
        self.assertGreater(tiny,0.)
        self.assertAlmostEqual(tiny/(1e-200*expected),1.,places=12)

    def test_nested_reference_comparison_matches_original_formula_exactly(self):
        fields = ReactionManufactured()
        coarse = ReactionFEM(4).solve(fields)
        fine = ReactionFEM(8).solve(fields)
        p,w,phi = fine.mesh.quadrature(3)
        values,gradient = evaluate_p1(coarse.values,4,p)
        local = fine.values[fine.mesh.elements]
        target = np.einsum('qa,ea->eq',phi,local)
        target_gradient = np.einsum('ea,ead->ed',local,fine.mesh.gradients)[:,None,:]
        old = dict(relative_l2=float(np.sqrt(np.sum(w*(values-target)**2)/np.sum(w*target**2))),
                   relative_h1_seminorm=float(np.sqrt(np.sum(w[...,None]*(gradient-target_gradient)**2)/np.sum(w[...,None]*target_gradient**2))))
        self.assertEqual(compare_p1(coarse.values,4,fine),old)

    def test_nonnested_invalid_counts_and_bad_values_rejected_before_interpolation(self):
        fine = ReactionFEM(8).solve(ConstantFields(1.))
        for n in (0,-1,True,4.,3,9,16):
            with self.subTest(n=n), patch('neuralpde_opt.chapter3.reference.evaluate_p1',side_effect=AssertionError('interpolation started')):
                with self.assertRaises(ValueError):
                    compare_p1(np.zeros(25),n,fine)
        with self.assertRaises(ValueError):
            compare_p1(np.zeros(24),4,fine)
        invalid = np.zeros(25); invalid[12] = np.inf
        with self.assertRaises(ValueError):
            compare_p1(invalid,4,fine)

    def test_zero_reference_comparison_and_analytic_errors_are_finite(self):
        mesh = ReactionFEM(8).mesh
        zero = Solution(mesh,np.zeros(len(mesh.nodes)),{})
        self.assertEqual(compare_p1(np.zeros(25),4,zero),dict(relative_l2=0.,relative_h1_seminorm=0.))
        nonzero = compare_p1(self.bump.ravel(),4,zero)
        self.assertTrue(all(np.isfinite(value) and value > 0 for value in nonzero.values()))
        checked = analytic_errors(zero,lambda p:np.zeros(p.shape[:-1]),lambda p:np.zeros(p.shape))
        self.assertEqual(checked,dict(relative_l2=0.,relative_h1_seminorm=0.))


if __name__ == '__main__':
    unittest.main()
