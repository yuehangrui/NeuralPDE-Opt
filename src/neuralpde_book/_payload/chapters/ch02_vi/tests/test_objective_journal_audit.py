"""Two-step VI fixture; independent final-objective and journal negative gates."""
import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import torch
from neuralpde_ch02.mesh import make_mesh
from chapters.ch02_vi import training
from chapters.ch02_vi.core import ProximalObjective, VIProblem


class ObjectiveJournalAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.temporary=tempfile.TemporaryDirectory(prefix='vi-objective-audit-')
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.fixture=Path(cls.temporary.name)/'run'
        cls.config=training.RunConfig(seed=17,width=4,depth=1,adam_steps=2,lbfgs_steps=2,
                                      lbfgs_block=1,log_every=1,train_n=8,quadrature_order=3,
                                      validation_n=20,validation_order=4)
        cls.original=training.run_one(cls.config,cls.fixture)

    def setUp(self):
        temporary=tempfile.TemporaryDirectory(prefix='vi-objective-corrupt-');self.addCleanup(temporary.cleanup)
        self.run=Path(temporary.name)/'run';shutil.copytree(self.fixture,self.run)

    def checkpoint(self):
        return torch.load(self.run/'checkpoint.pt',map_location='cpu',weights_only=True)

    def rewrite_history(self,change):
        checkpoint=self.checkpoint();change(checkpoint['history'])
        training._write_json(self.run/'history.json',checkpoint['history'])
        checkpoint['history_sha256']=training._sha(self.run/'history.json')
        torch.save(checkpoint,self.run/'checkpoint.pt')

    def test_reloaded_objective_uses_original_training_quadrature_and_preserves_counters(self):
        checkpoint=self.checkpoint();before=copy.deepcopy(checkpoint['progress'])
        model,config=training.load_run(self.run)
        points,weights,_=make_mesh(1,config.train_n).quadrature(config.quadrature_order)
        objective=ProximalObjective(VIProblem(config.kind,config.alpha),
                    torch.tensor(points.reshape(-1,1),dtype=torch.float64),
                    torch.tensor(weights.reshape(-1,1),dtype=torch.float64),tau=config.tau)
        independent=float(objective(model).detach())
        result=training.evaluate_run(self.run)
        self.assertAlmostEqual(result['final_training_loss'],independent,delta=1e-12)
        self.assertAlmostEqual(independent,checkpoint['history'][-1]['loss'],delta=1e-12)
        self.assertTrue(result['training_objective_audit']['verified'])
        self.assertEqual(self.checkpoint()['progress'],before)
        self.assertEqual(result['objective_evaluations'],before['objective_evaluations'])

    def test_negative_final_loss_rejected_even_if_rehashed_and_mirrored(self):
        self.rewrite_history(lambda history:history[-1].update(loss=-1.))
        with self.assertRaisesRegex(ValueError,'history'):training.load_run(self.run)

    def test_negative_initial_loss_is_also_rejected(self):
        self.rewrite_history(lambda history:history[0].update(loss=-1e-100))
        with self.assertRaisesRegex(ValueError,'history'):training.evaluate_run(self.run)

    def test_wrong_finite_final_loss_rejected_by_reloaded_model(self):
        self.rewrite_history(lambda history:history[-1].update(loss=12345.))
        with self.assertRaisesRegex(ValueError,'objective'):training.evaluate_run(self.run)

    def test_cached_metrics_are_not_an_objective_source(self):
        cached=json.loads((self.run/'metrics.json').read_text(encoding='utf-8'))
        cached['final_training_loss']=12345.;training._write_json(self.run/'metrics.json',cached)
        result=training.evaluate_run(self.run)
        self.assertEqual(result['final_training_loss'],self.original['final_training_loss'])
        self.assertNotEqual(result['final_training_loss'],12345.)

    def test_reload_tolerance_is_explicit_and_separate_from_accuracy(self):
        audit=training.evaluate_run(self.run)['training_objective_audit']
        self.assertEqual(audit['relative_tolerance'],1e-8)
        self.assertEqual(audit['absolute_tolerance'],1e-10)
        self.assertEqual(audit['evaluation'],'post_update_on_training_quadrature')


if __name__=='__main__':unittest.main()
