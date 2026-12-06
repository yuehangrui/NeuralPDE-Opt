"""User-directed merge contracts: retained L-BFGS and independent verification."""
import ast
import hashlib
from pathlib import Path
import unittest
import book_extensions

ROOT=Path(__file__).resolve().parents[1]

class DecemberMergeContracts(unittest.TestCase):
    def test_state_admm_neural_optimizer_is_the_exact_accepted_lbfgs_source(self):
        source=ROOT/'chapters/ch05_state_admm/models.py'
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),'df3ba3489867717edf65861fe42ec1e041ce49736b1454905d44d98c37c2dd23')
        tree=ast.parse(source.read_text())
        inner=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='NeuralInner')
        calls=[n.func.attr for n in ast.walk(inner) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)]
        self.assertIn('LBFGS',calls)
        self.assertFalse({'jacrev','svd'}.intersection(calls))

    def test_registered_state_profile_keeps_lbfgs_budget_and_six_seeds(self):
        row=next(r for r in book_extensions.inventory() if r['id']=='state-admm')
        self.assertEqual(row['seeds'],list(range(6)))
        expected=dict(inner='neural',optimizer='lbfgs',profile='retained-lbfgs-v1',grid=16,
                      beta=1.0,outer_steps=20,inner_steps=40,width=16)
        self.assertEqual(row['parameters'],expected)
        command=book_extensions._command(row,0,Path('/new-results'),'train')
        self.assertEqual(command[command.index('--beta')+1],'1.0')
        self.assertEqual(command[command.index('--inner-steps')+1],'40')
        self.assertFalse(any('gauss' in part.lower() for part in command))
        self.assertEqual(book_extensions.plan()['new_training_configurations'],69)

    def test_native_vi_and_structured_completion_revalidated_for_cached_status(self):
        source=(ROOT/'book_extensions.py').read_text()
        fn=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='_profile_mismatches')
        body=ast.get_source_segment(source,fn)
        self.assertIn('load_run(output, device="cpu")',body)
        self.assertIn('verify_run(output, device="cpu")',body)
        self.assertNotIn('if load_checkpoint:',body[body.index('if identifier.startswith("vi-"):'):])

    def test_obstacle_norm_gates_reject_negative_boolean_and_nonfinite_evidence(self):
        import copy
        row=next(r for r in book_extensions.inventory() if r['id']=='obstacle')
        report={'stage2':{str(n):dict(lower_reference_l2=0.,vi_residual_scaled_l2=0.,primal_violation=0.) for n in (64,128)},
                'refinement':dict(energy_before=-1.,energy_after=-2.),'stage2_control_unchanged':True}
        self.assertIs(book_extensions._accuracy_from_checks(book_extensions._science(row,report)),True)
        for value in (-1.,False,float('nan'),float('inf'),'0'):
            bad=copy.deepcopy(report);bad['stage2']['64']['vi_residual_scaled_l2']=value
            with self.subTest(norm=value):
                self.assertIs(book_extensions._accuracy_from_checks(book_extensions._science(row,bad)),False)
        for value in (False,float('inf'),None):
            bad=copy.deepcopy(report);bad['refinement']['energy_after']=value
            with self.subTest(energy=value):
                self.assertIs(book_extensions._accuracy_from_checks(book_extensions._science(row,bad)),False)

    def test_cache_identity_binds_all_case_members_and_rejects_unlisted_changes(self):
        import tempfile
        with tempfile.TemporaryDirectory() as temporary:
            case=Path(temporary)
            (case/'metrics.json').write_text('{}')
            (case/'history.json').write_text('[]')
            (case/'fields.npz').write_bytes(b'initial fields')
            before,issues=book_extensions._artifact_identity(case,['metrics.json'])
            self.assertEqual(issues,[])
            self.assertEqual(set(before),{'metrics.json','history.json','fields.npz'})
            for name in ('history.json','fields.npz'):
                original=(case/name).read_bytes();(case/name).write_bytes(b'changed')
                after,issues=book_extensions._artifact_identity(case,['metrics.json'])
                self.assertEqual(issues,[]);self.assertNotEqual(before,after)
                (case/name).write_bytes(original)
            (case/'unexpected.pt').write_bytes(b'extra')
            after,issues=book_extensions._artifact_identity(case,['metrics.json'])
            self.assertEqual(issues,[]);self.assertNotEqual(before,after)
