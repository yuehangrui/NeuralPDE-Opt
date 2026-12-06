"""Contracts for common data/metrics, derivative interfaces and selection gates."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from chapters.ch04_adaptation.operator_data import generate,kkt,EIGENVALUES,ALPHA
from chapters.ch04_completion.common import SpectralProblem
from chapters.ch04_operator_adaptation.training import build,Config
from .metrics import control_metrics,state_metrics
from .operators import ModalMIMO
from .assessment import CoefficientField,coefficient_predict,online,assess_fixed
from .protocol import freeze,generate_holdout,verify_freeze,sha
from .hybrids import identity,bilevel_run,uzawa_run


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_01_true_kkt_metrics(self):
        d=generate('validation',5,0)
        m=control_metrics(d['f'],d['yd'],d['u'],d['y'],d['p'])
        for key in ('control_relative_l2','true_gradient_relative','state_residual_relative','adjoint_residual_relative','optimality_residual_l2'):
            self.assertLess(float(max(abs(m[key]))),1e-12)
        self.assertLess(float(max(abs(m['objective_gap']))),1e-14)

    def test_02_objective_gradient_consistency(self):
        d=generate('validation',1,4);u=np.random.default_rng(3).normal(size=(1,17));v=np.ones_like(u);eps=1e-4
        val=lambda z:control_metrics(d['f'],d['yd'],z)['true_objective'][0]
        fd=(val(u+eps*v)-val(u-eps*v))/(2*eps)
        y=(d['f']+u)/EIGENVALUES;g=.25*(ALPHA*u+(y-d['yd'])/EIGENVALUES)
        self.assertAlmostEqual(fd,float(np.sum(g*v)),delta=1e-10)

    def test_03_modal_mimo_jvp_matches_difference(self):
        torch.manual_seed(9);model=ModalMIMO();x=torch.randn(2,2,17,dtype=torch.float64);d=torch.randn_like(x)
        _,j=torch.autograd.functional.jvp(model,x,d)
        eps=1e-5;fd=(model(x+eps*d)-model(x-eps*d))/(2*eps)
        torch.testing.assert_close(j,fd,rtol=1e-5,atol=1e-8)
        loss=model(x).square().sum();loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().max()>0 for p in model.net.branches.parameters()))

    def test_04_grid_coefficient_interface(self):
        for arch in ('fno','deeponet','fedonet'):
            for role in ('state','kkt'):
                model=build(Config(architecture=arch,role=role,device='cpu',small=True))
                c=torch.randn(2,2,17,dtype=torch.float64)
                x=(c@model.B.T).reshape(2,2,33,33)
                inputs=c.sum(1) if role=='state' else c
                entry=dict(kind='grid_operator',method=arch+'_'+role)
                physical=coefficient_predict(model,entry,inputs)
                field=model.encode_fields(model(x))
                torch.testing.assert_close(physical,field[:,0] if role=='state' else field,rtol=1e-10,atol=1e-11)

    def test_05_online_exact_model(self):
        class Exact(torch.nn.Module):
            def __init__(self):
                super().__init__();self.placeholder=torch.nn.Parameter(torch.zeros(1,dtype=torch.float64),requires_grad=False)
            def forward(self,x):return x/torch.tensor(EIGENVALUES)
        d=generate('validation',4,7)
        u,y,info=online(Exact(),dict(kind='modal_operator',method='rb_dino'),d['f'],d['yd'])
        self.assertLess(float(control_metrics(d['f'],d['yd'],u)['true_gradient_relative'].max()),1e-5)

    def test_06_no_holdout_before_all_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):freeze(tmp)
            with self.assertRaises(FileNotFoundError):generate_holdout(tmp)
            self.assertFalse((Path(tmp)/'heldout').exists())

    def test_07_freeze_mutation_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'source.py';source.write_text('original')
            manifest=dict(source_hashes={str(source):sha(source)},config_hashes={},training_data_hashes={},entries=[])
            (root/'SELECTION_FROZEN.json').write_text(json.dumps(manifest))
            verify_freeze(root);source.write_text('changed')
            with self.assertRaises(ValueError):verify_freeze(root)

    def test_08_portable_hybrid_identity(self):
        self.assertTrue(all(not Path(p).is_absolute() for p in identity()))

    def test_09_actual_initialization_study(self):
        a,b=bilevel_run(0),bilevel_run(1)
        self.assertFalse(np.array_equal(a['initial_state_head'],b['initial_state_head']))
        self.assertLess(a['diagnostics']['true_gradient_relative'],1e-6)
        self.assertLess(b['diagnostics']['true_gradient_relative'],1e-6)

    def test_10_fixed_field_metrics(self):
        from chapters.ch04.fem import Reference
        from chapters.ch04.problem import Problem
        p=SpectralProblem();y,u,adj=kkt(p.f,p.yd)
        with tempfile.TemporaryDirectory() as tmp:
            result=assess_fixed(CoefficientField(y,u,adj),{},[Reference(Problem(),16,4)],Path(tmp))
        self.assertLess(result['control_relative_l2'],1e-12)
        self.assertLess(result['state_residual_relative'],1e-12)

    def test_11_metrics_reject_nonfinite(self):
        z=np.zeros((2,17));z[0,0]=np.nan
        with self.assertRaises(ValueError):control_metrics(z,z,z)

    def test_12_state_metrics_exact_zero_and_strict_json(self):
        for dtype in (np.float16,np.float32,np.float64,np.int64):
            with self.subTest(dtype=dtype):
                z=np.zeros((2,17),dtype=dtype)
                with np.errstate(divide='raise',invalid='raise'):
                    metrics=state_metrics(z,z)
                for value in metrics.values():np.testing.assert_array_equal(value,np.zeros(2))
                json.dumps({key:value.tolist() for key,value in metrics.items()},allow_nan=False)

    def test_13_state_metrics_nonzero_prediction_at_zero_reference(self):
        rhs=np.zeros((1,17));y=np.zeros_like(rhs);y[0,0]=2
        metrics=state_metrics(rhs,y)
        self.assertEqual(metrics['state_relative_l2'][0],2/1e-14)
        self.assertEqual(metrics['state_residual_relative'][0],2*EIGENVALUES[0]/1e-14)
        self.assertEqual(metrics['state_absolute_l2'][0],1.)
        self.assertEqual(metrics['state_residual_l2'][0],EIGENVALUES[0])
        self.assertTrue(all(np.isfinite(v).all() for v in metrics.values()))

    def test_14_state_metrics_match_nonzero_formula_and_detect_mutation(self):
        d=generate('validation',3,8);rhs=d['rhs'];truth=d['state']
        exact=state_metrics(rhs,truth)
        np.testing.assert_array_equal(exact['state_relative_l2'],np.zeros(3))
        y=truth.copy();y[1,4]+=.25
        metrics=state_metrics(rhs,y)
        error=np.linalg.norm(y-truth,axis=1);residual=np.linalg.norm(EIGENVALUES*y-rhs,axis=1)
        np.testing.assert_array_equal(metrics['state_relative_l2'],error/np.linalg.norm(truth,axis=1))
        np.testing.assert_array_equal(metrics['state_residual_relative'],residual/np.linalg.norm(rhs,axis=1))
        np.testing.assert_array_equal(metrics['state_absolute_l2'],.5*error)
        np.testing.assert_array_equal(metrics['state_residual_l2'],.5*residual)
        self.assertGreater(metrics['state_relative_l2'][1],0.)
        for key,value in state_metrics(rhs[0],y[0]).items():
            np.testing.assert_array_equal(value,metrics[key][:1])

    def test_15_state_metrics_reject_shapes_and_nonfinite_fields(self):
        z=np.zeros((2,17))
        bad_values=[np.zeros((1,17)),np.zeros((2,16)),np.zeros((2,17,1)),
                    np.zeros((0,17)),np.zeros(17),np.array(0),
                    np.zeros((2,17),dtype=complex),np.full((2,17),'bad'),
                    np.zeros((2,17),dtype='timedelta64[s]')]
        for bad in (np.nan,np.inf,-np.inf):
            value=z.copy();value[0,0]=bad;bad_values.append(value)
        for value in bad_values:
            for rhs,y in ((value,z),(z,value)):
                with self.subTest(rhs=rhs.shape,y=y.shape):
                    with self.assertRaises(ValueError):state_metrics(rhs,y)
        with self.assertRaises(ValueError):state_metrics(np.zeros((0,17)),np.zeros((0,17)))

    def test_16_state_metrics_denominator_floor_is_per_sample(self):
        rhs=np.zeros((3,17));rhs[1,0]=1e-16;rhs[2,0]=1.
        y=rhs/EIGENVALUES;y[:,0]+=1e-3
        metrics=state_metrics(rhs,y)
        error=np.linalg.norm(y-rhs/EIGENVALUES,axis=1)
        residual=np.linalg.norm(EIGENVALUES*y-rhs,axis=1)
        np.testing.assert_array_equal(metrics['state_relative_l2'],
            error/np.maximum(np.linalg.norm(rhs/EIGENVALUES,axis=1),1e-14))
        np.testing.assert_array_equal(metrics['state_residual_relative'],
            residual/np.maximum(np.linalg.norm(rhs,axis=1),1e-14))

    def test_17_control_metrics_reject_broadcast_and_nonfinite_predictions(self):
        z=np.zeros((2,17))
        invalid=[np.zeros((1,17)),np.zeros((5,17)),np.zeros((2,16)),
                 np.zeros((2,17,1)),np.zeros((0,17)),np.zeros(17),
                 np.zeros((2,17),dtype=complex),np.full((2,17),'bad'),
                 np.full((2,17),np.nan),np.full((2,17),np.inf)]
        for value in invalid:
            with self.subTest(shape=value.shape,dtype=value.dtype):
                with self.assertRaises(ValueError):control_metrics(z,z,z,value)
                with self.assertRaises(ValueError):control_metrics(z,z,z,z,value)
        with self.assertRaises(ValueError):control_metrics(z,z,z,p_prediction=z)
        with self.assertRaises(ValueError):control_metrics(z[:0],z[:0],z[:0])

    def test_18_control_metrics_single_and_batch_cases_agree(self):
        d=generate('validation',3,12);u=d['u']+.03;y=d['y']+.01;p=d['p']-.002
        batch=control_metrics(d['f'],d['yd'],u,y,p)
        for i in range(3):
            single=control_metrics(d['f'][i],d['yd'][i],u[i],y[i],p[i])
            for key,value in batch.items():
                np.testing.assert_array_equal(single[key],value[i:i+1])
        exact=control_metrics(d['f'],d['yd'],d['u'],d['y'],d['p'])
        self.assertLess(float(exact['state_residual_relative'].max()),1e-12)
        self.assertLess(float(exact['adjoint_residual_relative'].max()),1e-12)


if __name__=='__main__':unittest.main()
