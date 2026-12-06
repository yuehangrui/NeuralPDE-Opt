"""Continuation preserves an explicit subset rather than inventing other runs."""
import copy
import hashlib
import importlib.util
import json
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from neuralpde_ch02.obstacle_problems import ObstaclePoisson
from neuralpde_ch02.models import CoordinateMLP
from neuralpde_ch02.obstacle_training import source_identity

ROOT=Path(__file__).resolve().parents[3]
SPEC=importlib.util.spec_from_file_location('continuation_selection_tests',ROOT/'experiments/ch02_obstacle_v1/extend_budget.py')
continuation=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(continuation)


class ContinuationSelectionTests(unittest.TestCase):
    def test_actual_selected_subset_continues_through_cli_and_independent_audit(self):
        from neuralpde_ch02.obstacle_cli import main as train
        config=json.loads((ROOT/'experiments/ch02_obstacle_v1/full_5000.json').read_text())
        config.update(name='subset-continuation-test',seeds=[0],taus=[.01],adam_steps=1,
                      lbfgs_steps=1,lbfgs_block=1,log_every=1)
        config['fem_levels']={'1':[4,8,16],'2':[2,4,8]}
        config['problems']['1'].update(width=8,depth=2,train_n=4,validation_n=9)
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(temp)
            conf=root/'config.json'
            conf.write_text(json.dumps(config))
            parent,output=root/'parent',root/'continued'
            with patch.object(sys,'argv',['obstacle','--config',str(conf),'--output',str(parent),
                    '--device','cpu','--dims','1','--seeds','7','--taus','.02']):
                train()
            before={p.relative_to(parent).as_posix():p.read_bytes() for p in parent.rglob('*') if p.is_file()}
            with patch.object(sys,'argv',['continuation','--parent',str(parent),'--output',str(output),
                    '--lbfgs-steps','3','--device','cpu']):
                continuation.main()
            module_spec=importlib.util.spec_from_file_location('continuation_audit_tests',ROOT/'experiments/ch02_obstacle_v1/audit.py')
            auditor=importlib.util.module_from_spec(module_spec)
            module_spec.loader.exec_module(auditor)
            result=auditor.audit_experiment(output)
            self.assertEqual(result['selection'],dict(dims=[1],seeds=[7],taus=[.02]))
            self.assertEqual(result['expected_runs'],1)
            self.assertTrue(result['runs'][0]['reload_ok'])
            metrics=json.loads((output/'obstacle1d_tau0.02_seed7/metrics.json').read_text())
            self.assertEqual(metrics['adam_steps'],1)
            self.assertEqual(metrics['lbfgs_budget'],3)
            self.assertEqual(before,{p.relative_to(parent).as_posix():p.read_bytes() for p in parent.rglob('*') if p.is_file()})

    def parent(self, root):
        parent=root/'parent'
        parent.mkdir()
        config=json.loads((ROOT/'experiments/ch02_obstacle_v1/smoke.json').read_text())
        selection=dict(dims=[1],seeds=[7],taus=[.02])
        sources=source_identity()
        (parent/'RUN_STATUS.json').write_text(json.dumps(dict(completed=True,**selection)))
        (parent/'EXPERIMENT.json').write_text(json.dumps(dict(config=config,source_sha256=sources,selection=selection)))
        (parent/'fem').mkdir()
        (parent/'fem/reference.txt').write_text('immutable reference sentinel')
        signature=dict(config=config,dim=1,seed=7,tau=.02,source_sha256=sources)
        ident=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
        folder=parent/'obstacle1d_tau0.02_seed7'
        folder.mkdir()
        model=CoordinateMLP(ObstaclePoisson(1),8,2).double()
        state={key:value.detach().clone() for key,value in model.state_dict().items()}
        checkpoint=dict(config_id=ident,model=state,adam={},lbfgs={},torch_rng=torch.get_rng_state(),
            progress=dict(adam_done=config['adam_steps'],lbfgs_budget_done=config['lbfgs_steps'],history=[]))
        torch.save(checkpoint,folder/'checkpoint.pt')
        torch.save(state,folder/'model.pt')
        (folder/'metrics.json').write_text(json.dumps(dict(config_id=ident)))
        (folder/'config.json').write_text(json.dumps(signature))
        return parent,config,selection

    def test_only_requested_subset_is_migrated_and_parent_bytes_are_unchanged(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            parent,config,selection=self.parent(root)
            before={p.relative_to(parent).as_posix():p.read_bytes() for p in parent.rglob('*') if p.is_file()}
            output=root/'continued'
            config_path=continuation.prepare(parent,output,config['lbfgs_steps']+2)
            experiment=json.loads((output/'EXPERIMENT.json').read_text())
            self.assertEqual(experiment['selection'],selection)
            self.assertEqual({p.name for p in output.glob('obstacle*')},{'obstacle1d_tau0.02_seed7'})
            self.assertEqual(json.loads(config_path.read_text())['lbfgs_steps'],config['lbfgs_steps']+2)
            self.assertEqual(before,{p.relative_to(parent).as_posix():p.read_bytes() for p in parent.rglob('*') if p.is_file()})

    def test_inconsistent_parent_selection_rejected_before_output_creation(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            parent,config,_=self.parent(root)
            status=json.loads((parent/'RUN_STATUS.json').read_text())
            status['seeds']=[0]
            (parent/'RUN_STATUS.json').write_text(json.dumps(status))
            with self.assertRaisesRegex(ValueError,'effective selection differ'):
                continuation.prepare(parent,root/'continued',config['lbfgs_steps']+2)
            self.assertFalse((root/'continued').exists())


if __name__=='__main__':
    unittest.main()
