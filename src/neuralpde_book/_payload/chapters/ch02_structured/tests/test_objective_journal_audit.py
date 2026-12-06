"""Tiny structured fixtures with real final-model objective replay.

Adam rows retain pre-update semantics; the added final row is post-update.
The tests do not relax or establish any scientific-accuracy threshold.
"""
import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import torch
from chapters.ch02_structured import solver


class ObjectiveJournalAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.temporary=tempfile.TemporaryDirectory(prefix='structured-objective-audit-')
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.fixture=Path(cls.temporary.name)/'combined'
        cls.config=solver.Config(mode='xpinn',seed=4,width=6,depth=1,n_train=32,
                                  adam_steps=5,lbfgs_steps=2,n_eval=65)
        cls.original=solver.train(cls.config,cls.fixture)
        cls.adam_only=Path(cls.temporary.name)/'adam-only'
        cls.adam_config=solver.Config(mode='xpinn',seed=4,width=6,depth=1,n_train=32,
                                       adam_steps=2,lbfgs_steps=0,n_eval=65)
        solver.train(cls.adam_config,cls.adam_only)

    def setUp(self):
        temporary=tempfile.TemporaryDirectory(prefix='structured-objective-corrupt-');self.addCleanup(temporary.cleanup)
        self.run=Path(temporary.name)/'run';shutil.copytree(self.fixture,self.run)

    def checkpoint(self):return json.loads((self.run/'checkpoint.pt').read_text(encoding='utf-8'))

    def rewrite_history(self,change):
        checkpoint=self.checkpoint();change(checkpoint)
        solver._write_json(self.run/'history.json',checkpoint['history'])
        checkpoint['history_sha256']=solver._sha(self.run/'history.json')
        solver._write_json(self.run/'checkpoint.pt',checkpoint)

    def test_saved_final_loss_replays_on_original_training_inputs(self):
        model,config=solver.load_run(self.run)
        independent=float(solver.loss_terms(model,config,solver.collocation(config))['total'].detach())
        checkpoint=self.checkpoint();result=solver.evaluate_run(self.run);verified=solver.verify_run(self.run)
        self.assertAlmostEqual(result['final_training_loss'],independent,delta=1e-12)
        self.assertAlmostEqual(independent,checkpoint['history'][-1]['loss'],delta=1e-12)
        self.assertEqual(checkpoint['history'][-1]['stage'],'final')
        self.assertTrue(verified['training_objective_audit']['verified'])
        self.assertEqual(checkpoint['training'],self.checkpoint()['training'])

    def test_adam_only_final_row_is_post_update_without_relabeling_adam_history(self):
        checkpoint=json.loads((self.adam_only/'checkpoint.pt').read_text(encoding='utf-8'))
        history=checkpoint['history'];self.assertEqual([r['stage'] for r in history],['adam','adam','final'])
        # The first old Adam diagnostic is pre-update; reconstruct its seeded
        # initial model instead of comparing it to a final model incorrectly.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.adam_config.seed);initial=solver.build_model(self.adam_config)
        initial_loss=float(solver.loss_terms(initial,self.adam_config,solver.collocation(self.adam_config))['total'].detach())
        self.assertEqual(history[0]['loss'],initial_loss)
        result=solver.evaluate_run(self.adam_only)
        self.assertEqual(history[-1]['loss_evaluation'],'post_update')
        self.assertAlmostEqual(history[-1]['loss'],result['final_training_loss'],delta=1e-12)

    def test_negative_final_loss_rejected_even_if_all_diagnostics_rehashed(self):
        def corrupt(checkpoint):
            checkpoint['history'][-1]['loss']=-1.;checkpoint['final_training_loss']=-1.
        self.rewrite_history(corrupt)
        with self.assertRaisesRegex(ValueError,'history|nonnegative'):solver.load_run(self.run)

    def test_negative_pre_update_adam_row_is_rejected(self):
        self.rewrite_history(lambda checkpoint:checkpoint['history'][0].update(loss=-1e-100))
        with self.assertRaisesRegex(ValueError,'history'):solver.verify_run(self.run)

    def test_coherent_wrong_positive_final_losses_rejected_by_model_replay(self):
        def corrupt(checkpoint):
            checkpoint['final_training_loss']=12345.
            for row in checkpoint['history']:
                if row['stage'] in ('final','lbfgs'):row['loss']=12345.
        self.rewrite_history(corrupt)
        with self.assertRaisesRegex(ValueError,'reloaded model'):solver.evaluate_run(self.run)

    def test_wrong_finite_adam_only_final_loss_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix='structured-adam-final-corrupt-') as temp:
            run=Path(temp)/'run';shutil.copytree(self.adam_only,run)
            checkpoint=json.loads((run/'checkpoint.pt').read_text(encoding='utf-8'))
            checkpoint['final_training_loss']=12345.;checkpoint['history'][-1]['loss']=12345.
            solver._write_json(run/'history.json',checkpoint['history'])
            checkpoint['history_sha256']=solver._sha(run/'history.json')
            solver._write_json(run/'checkpoint.pt',checkpoint)
            with self.assertRaisesRegex(ValueError,'reloaded model'):solver.load_run(run)

    def test_checkpoint_final_loss_is_required_and_bound_to_history(self):
        checkpoint=self.checkpoint();checkpoint.pop('final_training_loss')
        solver._write_json(self.run/'checkpoint.pt',checkpoint)
        with self.assertRaisesRegex(ValueError,'history objective'):solver.load_run(self.run)

    def test_cached_metrics_are_not_reused_and_tolerance_is_explicit(self):
        cached=json.loads((self.run/'metrics.json').read_text(encoding='utf-8'))
        cached['final_training_loss']=12345.;solver._write_json(self.run/'metrics.json',cached)
        result=solver.evaluate_run(self.run)
        self.assertEqual(result['final_training_loss'],self.original['final_training_loss'])
        audit=result['training_objective_audit'];self.assertEqual(audit['relative_tolerance'],1e-8)
        self.assertEqual(audit['absolute_tolerance'],1e-10)


if __name__=='__main__':unittest.main()
