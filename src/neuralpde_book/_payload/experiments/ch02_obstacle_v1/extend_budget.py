"""Explicit, auditable L-BFGS budget continuation of an entire completed suite.

The default trainer still rejects changed configurations. This opt-in migration
permits ONLY an increased L-BFGS budget with identical numerical sources and all
other settings. It copies complete optimizer/RNG state and records parent hashes.
Original outputs remain read-only; the new directory must not exist.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import torch
from book_checkpoint_io import load_checkpoint as load_data_checkpoint
from neuralpde_ch02.obstacle_training import source_identity
from neuralpde_ch02.training import save_json
from neuralpde_ch02.validation import validate_training


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(parent, destination, lbfgs_steps):
    parent, destination = Path(parent).resolve(), Path(destination).resolve()
    if destination.exists(): raise FileExistsError('Continuation needs a NEW output directory')
    status=json.loads((parent/'RUN_STATUS.json').read_text())
    if not status['completed']:
        raise ValueError('Parent suite must be completed')
    if (parent/'.running.lock').exists(): raise ValueError('Parent suite is still locked')
    exp=json.loads((parent/'EXPERIMENT.json').read_text()); old=exp['config']
    if exp['source_sha256']!=source_identity(): raise ValueError('Numerical source changed')
    if isinstance(lbfgs_steps,bool) or not isinstance(lbfgs_steps,int) or lbfgs_steps<=old['lbfgs_steps']:
        raise ValueError('Budget must be an integer and strictly increase')
    selection=exp.get('selection',dict(dims=status.get('dims',[1,2]),seeds=old['seeds'],taus=old['taus']))
    for key in ['dims','seeds','taus']:
        if not selection.get(key) or len(selection[key])!=len(set(selection[key])):
            raise ValueError('Parent selection must be nonempty and distinct: '+key)
        if status.get(key)!=selection[key]:
            raise ValueError('Parent status and effective selection differ: '+key)
    if any(isinstance(dim,bool) or dim not in (1,2) for dim in selection['dims']):
        raise ValueError('Invalid parent dimensions')
    if any(isinstance(seed,bool) or not isinstance(seed,int) for seed in selection['seeds']):
        raise ValueError('Invalid parent seeds')
    if any(isinstance(tau,bool) or not isinstance(tau,(int,float)) or not math.isfinite(tau) or tau<=0 for tau in selection['taus']):
        raise ValueError('Invalid parent taus')
    for dim in selection['dims']:
        validate_training(old,dim)
    inventory=[]
    for dim in selection['dims']:
        for tau in selection['taus']:
            for seed in selection['seeds']:
                name=f'obstacle{dim}d_tau{tau:g}_seed{seed}'; folder=parent/name
                signature=json.loads((folder/'config.json').read_text())
                expected=dict(config=old,dim=dim,seed=seed,tau=tau,source_sha256=source_identity())
                ident=hashlib.sha256(json.dumps(expected,sort_keys=True).encode()).hexdigest()
                cp=load_data_checkpoint(folder/'checkpoint.pt',map_location='cpu')
                metrics=json.loads((folder/'metrics.json').read_text())
                if signature!=expected or cp['config_id']!=ident or metrics['config_id']!=ident:
                    raise ValueError('Parent run identity mismatch')
                progress=cp['progress']
                if progress['adam_done']!=old['adam_steps'] or progress['lbfgs_budget_done']!=old['lbfgs_steps']:
                    raise ValueError('Parent run budget incomplete')
                portable=torch.load(folder/'model.pt',map_location='cpu',weights_only=True)
                if cp['model'].keys()!=portable.keys() or not all(torch.equal(cp['model'][k].cpu(),portable[k]) for k in portable):
                    raise ValueError('Parent checkpoint differs from final model')
                inventory.append((name,expected,dict(checkpoint_sha256=sha(folder/'checkpoint.pt'),
                                  metrics_sha256=sha(folder/'metrics.json'),config_id=ident)))
    config=dict(old,lbfgs_steps=lbfgs_steps,name=old['name']+'-lbfgs-extension')
    config['continuation']=dict(policy='Only L-BFGS budget increased; optimizer, model, counters and RNG retained',
        parent_experiment_sha256=sha(parent/'EXPERIMENT.json'),parent_budget=old['lbfgs_steps'],
        parent_runs={name:evidence for name,_,evidence in inventory})
    destination.mkdir(parents=True)
    shutil.copytree(parent/'fem',destination/'fem')
    save_json(destination/'EXPERIMENT.json',dict(config=config,source_sha256=source_identity(),selection=selection))
    config_path=destination/'continued-config.json';save_json(config_path,config)
    for name,expected,_ in inventory:
        folder=destination/name;folder.mkdir()
        signature=dict(expected,config=config)
        cp=load_data_checkpoint(parent/name/'checkpoint.pt',map_location='cpu')
        cp['config_id']=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
        torch.save(cp,folder/'checkpoint.pt')
        save_json(folder/'config.json',signature)
        save_json(folder/'history.json',cp['progress']['history'])
    save_json(destination/'CONTINUATION.json',dict(parent_directory=str(parent),parent_preserved=True,
              numerical_sources_unchanged=True,config=config,initial_checkpoints='Complete optimizer and RNG state, not weights-only warm start'))
    return config_path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--parent',required=True);p.add_argument('--output',required=True)
    p.add_argument('--lbfgs-steps',type=int,required=True);p.add_argument('--device',default='cuda');args=p.parse_args()
    config=prepare(args.parent,args.output,args.lbfgs_steps)
    from neuralpde_ch02.obstacle_cli import main as train
    import sys
    selection=json.loads((Path(args.output)/'EXPERIMENT.json').read_text())['selection']
    sys.argv=[sys.argv[0],'--config',str(config),'--output',args.output,'--device',args.device,
              '--dims',*map(str,selection['dims']),'--seeds',*map(str,selection['seeds']),
              '--taus',*map(str,selection['taus'])]
    train()


if __name__=='__main__': main()
