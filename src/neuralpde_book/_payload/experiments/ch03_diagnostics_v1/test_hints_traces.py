import unittest
import numpy as np
from scipy import sparse
from experiments.ch03_diagnostics_v1.hints_traces import mode_propagation


class HintsTraceOracles(unittest.TestCase):
    def test_exact_inverse_corrects_every_error_and_cycle(self):
        a=np.array([[3.,-.4],[-.4,2.]])
        states,ratios=mode_propagation(sparse.csr_matrix(a),sparse.eye(2,format='csr'),np.eye(2),np.linalg.inv(a),np.array([1.,-2.]))
        np.testing.assert_allclose(states['neural_one'],0,atol=5e-16)
        self.assertLess(ratios['neural_then_relax']['l2_ratio'],1e-15)

    def test_noncommuting_cycle_order_matches_independent_dense_product(self):
        a=np.array([[2.,-1.],[-1.,3.]])
        phi=np.array([[1.],[0.]])
        k=np.array([[.4]])
        e=np.array([.2,.7])
        omega=.6
        j=np.eye(2)-omega*np.diag(1/np.diag(a))@a
        n=np.eye(2)-phi@k@phi.T@a
        states,_=mode_propagation(sparse.csr_matrix(a),sparse.eye(2,format='csr'),phi,k,e,omega=omega,period=4)
        np.testing.assert_allclose(states['neural_then_relax'],np.linalg.matrix_power(j,3)@n@e,atol=1e-16)
        np.testing.assert_allclose(states['relax_then_neural'],n@np.linalg.matrix_power(j,3)@e,atol=1e-16)
        self.assertGreater(np.max(abs(states['neural_then_relax']-states['relax_then_neural'])),1e-4)

    def test_zero_mode_and_bad_shapes_fail(self):
        with self.assertRaises(ValueError):
            mode_propagation(sparse.eye(2,format='csr'),sparse.eye(2,format='csr'),np.eye(2),np.eye(2),np.zeros(2))
        with self.assertRaises(ValueError):
            mode_propagation(sparse.eye(2,format='csr'),sparse.eye(2,format='csr'),np.ones((3,2)),np.eye(2),np.ones(2))

    def test_nonzero_tiny_component_is_not_reported_as_exact_elimination(self):
        states,ratios=mode_propagation(sparse.eye(2,format='csr'),sparse.eye(2,format='csr'),
            np.array([[1.],[0.]]),np.ones((1,1)),np.array([1.,1e-200]))
        self.assertEqual(states['neural_one'][1],1e-200)
        self.assertEqual(ratios['neural_one']['l2_ratio'],1e-200)
        self.assertEqual(ratios['neural_one']['energy_ratio'],1e-200)
