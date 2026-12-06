"""HINTS residual decisions must remain meaningful under load rescaling."""
import unittest
import numpy as np
from scipy import sparse
from hybrid import solve,weighted_residual_norm


class HybridScaleRepairTests(unittest.TestCase):
    def test_tiny_rhs_cannot_be_certified_without_a_step_when_atol_is_zero(self):
        for scale in [1e-200,1e-40,1.,1e150,1e200]:
            with self.subTest(scale=scale):
                rhs=np.full(4,scale)
                y,record=solve(sparse.eye(4,format='csr'),rhs,mode='jacobi',atol=0,rtol=1e-10,maxiter=0)
                self.assertFalse(record['converged'])
                self.assertEqual(record['iterations'],0)
                self.assertEqual(record['relative_residual'],1.)
                self.assertGreater(record['rhs_norm'],0)
                self.assertTrue(np.isfinite(record['rhs_norm']))
                np.testing.assert_array_equal(y,np.zeros(4))

    def test_exact_neural_correction_is_unit_scale_invariant(self):
        for scale in [1e-200,1e-40,1.,1e150,1e200]:
            with self.subTest(scale=scale):
                rhs=np.array([1.,-2.,3.,-4.])*scale
                y,record=solve(sparse.eye(4,format='csr'),rhs,corrector=lambda r:r,atol=0,
                               rtol=1e-10,maxiter=3,trace=True)
                self.assertTrue(record['converged'])
                self.assertEqual(record['iterations'],1)
                self.assertEqual(record['relative_residual'],0.)
                np.testing.assert_array_equal(y,rhs)

    def test_normal_scale_uses_original_norm_operations(self):
        rng=np.random.default_rng(431)
        for _ in range(12):
            residual=rng.normal(size=13)
            diagonal=rng.uniform(.3,4.,13)
            original=float(np.sqrt(np.sum(residual*residual/diagonal)))
            self.assertEqual(weighted_residual_norm(residual,diagonal),original)

    def test_subnormal_squares_cannot_authorize_a_bad_neural_step(self):
        # Squaring this rhs rounds to the smallest subnormal; using that
        # rounded norm would make a true 0.9 ratio appear smaller than 0.7.
        rhs=np.array([1.6e-162])
        _,record=solve(sparse.eye(1,format='csr'),rhs,corrector=lambda r:.1*r,
                       eta=.7,omega=1.,atol=0,rtol=0,maxiter=1,trace=True)
        self.assertEqual(record['rhs_norm'],rhs[0])
        self.assertEqual(record['accepted_neural'],0)
        self.assertEqual(record['rejected_neural'],1)
        self.assertAlmostEqual(record['neural_events'][0]['ratio'],.9)
        self.assertTrue(record['converged'])

    def test_true_zero_load_and_absolute_tolerance_keep_distinct_meanings(self):
        _,zero=solve(sparse.eye(3,format='csr'),np.zeros(3),mode='jacobi',atol=0,rtol=0)
        self.assertTrue(zero['converged'])
        self.assertEqual(zero['relative_residual'],0.)
        _,small=solve(sparse.eye(3,format='csr'),np.full(3,1e-40),mode='jacobi',atol=1e-12)
        self.assertTrue(small['converged'])
        self.assertEqual(small['iterations'],0)
        self.assertEqual(small['relative_residual'],1.)

    def test_unrepresentable_neural_proposal_falls_back_to_classical_steps(self):
        matrix=sparse.eye(3,format='csr')*1e150
        rhs=np.ones(3)
        with np.errstate(over='ignore',invalid='ignore'):
            y,record=solve(matrix,rhs,corrector=lambda r:np.full(3,1e200),
                           atol=0,rtol=1e-8,maxiter=100,period=1)
        self.assertTrue(record['converged'])
        self.assertGreater(record['rejected_neural'],0)
        self.assertLess(np.max(np.abs(y*1e150-1)),1e-8)


if __name__=='__main__':
    unittest.main()
