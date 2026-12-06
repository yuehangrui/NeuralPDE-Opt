"""Non-tautological checks of evidence aggregation and parameter accounting."""
import unittest
import numpy as np
import torch
from .evidence import hints_groups, model_parameters, pod_decomposition, _splits


class EvidenceTests(unittest.TestCase):
    def test_pythagoras_averages_squared_sample_errors_not_squared_means(self):
        result = pod_decomposition([9,16], [9,0], [0,16], [1,1], ['a','b'])
        self.assertEqual(result['total_mean_relative_l2'],3.5)
        self.assertEqual(result['total_mean_relative_squared_l2'],12.5)
        self.assertEqual(result['projection_mean_relative_squared_l2'],4.5)
        self.assertEqual(result['coefficient_mean_relative_squared_l2'],8.)
        self.assertEqual(result['mean_relative_squared_identity_defect'],0.)
        self.assertNotEqual(result['total_mean_relative_l2']**2,
                            result['projection_mean_relative_l2']**2+result['coefficient_mean_relative_l2']**2)

    def test_pod_rejects_corrupt_decomposition_and_sample_inventory(self):
        for args in [([1],[0],[0],[1],['a']), ([1],[1],[0],[0],['a']),
                     ([np.nan],[0],[0],[1],['a']), ([1,1],[1,1],[0,0],[1,1],['a','a'])]:
            with self.subTest(args=args), self.assertRaises(ValueError):pod_decomposition(*args)

    def test_parameters_exclude_large_buffers_and_do_not_call_forward(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__();self.weight=torch.nn.Parameter(torch.ones(2,3))
                self.frozen=torch.nn.Parameter(torch.ones(2),requires_grad=False)
                self.register_buffer('basis',torch.ones(100,100))
            def forward(self,*args):raise AssertionError('Accounting called model forward')
        self.assertEqual(model_parameters(Model()),dict(total=8,trainable=6))

    def test_hints_acceptance_uses_total_event_denominator(self):
        def record(mode,calls,accepted,index):
            return dict(mode=mode,neural_calls=calls,accepted_neural=accepted,rejected_neural=calls-accepted,
                sample_id=str(index),seed=None if mode=='jacobi' else 0,converged=True,classical_steps=5,
                matrix_vector_products=6,relative_residual=1e-8,max_accepted_neural_ratio=.8,
                iterations=7,total_seconds=.2,online_seconds=.1,assembly_seconds=.1)
        rows=[record('jacobi',0,0,0),record('fixed',1,1,0),record('fixed',9,0,1),record('safeguarded',2,1,0)]
        result=hints_groups(rows)
        self.assertIsNone(result[0]['acceptance_rate'])
        self.assertEqual(result[1]['accepted_neural'],1)
        self.assertEqual(result[1]['neural_calls'],10)
        self.assertEqual(result[1]['acceptance_rate'],.1)
        self.assertEqual(result[1]['fallback_rate'],.9)
        self.assertEqual(result[2]['acceptance_rate'],.5)
        rows[-1]['rejected_neural']=0
        with self.assertRaises(ValueError):hints_groups(rows)

    def test_metric_reader_requires_train_val_without_new_test_metrics(self):
        expected=dict(train={},val={})
        self.assertEqual(_splits(dict(best=expected)),expected)
        self.assertEqual(_splits(dict(metrics=expected)),expected)
        with self.assertRaises(ValueError):_splits(dict(metrics=dict(train={},val={},test={})))


if __name__=='__main__':unittest.main()
