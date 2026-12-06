"""Read-only retained inputs and independent diagnostic-output provenance."""
from pathlib import Path
from types import SimpleNamespace
import csv
import hashlib
import json
import os
import platform
import sys

SOURCE=Path(__file__).resolve().parents[2]


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):h.update(block)
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def dump(path,value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name('.'+path.name+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    temporary.replace(path)


def csv_table(path,rows,columns=None):
    columns=columns or list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def arrays(path):
    import numpy as np
    with np.load(path,allow_pickle=False) as saved:return {key:saved[key].copy() for key in saved.files}


def require(condition,message):
    if not condition:raise ValueError(message)


def manifest_file(rt,folder,name,manifest='prepared_manifest.json'):
    """Bind a prepared dependency even when its consumer stage runs alone."""
    paths=[rt.root/folder/manifest,rt.root/folder/name]
    for path in paths:
        require(path.resolve().is_relative_to(rt.root) and path.is_file() and not path.is_symlink(),
                'Missing or unsafe prepared dependency: '+str(path))
        relative=path.relative_to(rt.root).as_posix()
        digest=sha(path)
        require(relative not in rt.inputs or rt.inputs[relative]==digest,'Retained dependency changed')
        rt.inputs[relative]=digest
    expected=read(paths[0])[name]
    if isinstance(expected,dict):expected=expected['sha256']
    require(sha(paths[1])==expected,'Prepared dependency differs from retained manifest: '+name)
    return paths[1]


def validate_metrics_case(row,metrics):
    require(metrics.get('test_evaluations')==0 and metrics.get('seed')==row['seed']
            and metrics.get('epochs')==row['epochs'],'Metrics seed/budget differs from case')
    family=row['family']
    if family in {'baseline','varmion'}:
        require(metrics.get('model')==row['variant'],'Metrics model differs from case')
    elif family=='pod':
        require(metrics.get('rank')==int(row['variant'].removeprefix('rank_')),'Metrics POD rank differs from case')
    elif family=='physics':
        require(isinstance(metrics.get('case'),dict) and metrics['case'].get('name')==row['variant'],
                'Metrics physics case differs')
    elif family=='varmion_v2':
        require(metrics.get('variant')==row['variant'] and metrics.get('kind')==
                ('spd' if row['variant'].startswith('spd') else 'dense'),'Metrics v2 variant differs from case')
    else:
        require(family=='hints','Unknown metrics family')


def source_identity():
    manifest=read(SOURCE/'PAYLOAD_MANIFEST.json')
    for name,digest in manifest['files'].items():
        target=(SOURCE/name).resolve()
        require(target.is_relative_to(SOURCE) and target.is_file() and sha(target)==digest,
                'Diagnostic source manifest differs: '+name)
    return dict(version=manifest['version'],payload_sha256=sha(SOURCE/'PAYLOAD_MANIFEST.json'))


def runtime(workspace):
    """Keep numerical source roots separate from the retained asset root."""
    workspace=Path(workspace).expanduser().resolve()
    require(workspace.is_dir(),'Missing retained workspace')
    diagnostic_directory=Path(__file__).resolve().parent
    sys.path[:]=[p for p in sys.path if Path(p or '.').resolve()!=diagnostic_directory]
    sys.path[:0]=[str(SOURCE/'chapters/ch03'),str(SOURCE/'src'),str(SOURCE)]
    import bootstrap
    # Public predictors resolve assets through bootstrap. Numerical source
    # identity functions still resolve their own unchanged source modules.
    bootstrap.ROOT=workspace
    import numpy as np
    import torch
    import registry
    import predictors
    import hybrid
    from physics import P1System
    from neuralpde_opt.chapter3.operator_training import P1Geometry
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float32)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    rows=registry.runs()
    require(len(rows)==57 and len({r['id'] for r in rows})==57,'Unexpected retained case inventory')
    rt=SimpleNamespace(root=workspace,np=np,torch=torch,registry=registry,predictors=predictors,
        hybrid=hybrid,P1System=P1System,P1Geometry=P1Geometry,rows=rows,
        source=source_identity(),inputs={},states={},case_records={})
    for name in ['reaction_v1','varmion_v1','hints_v1']:
        manifest=workspace/f'data/ch03/{name}/manifest.json'
        require(manifest.is_file(),'Missing development dataset manifest: '+name)
        rt.inputs[str(manifest.relative_to(workspace))]=sha(manifest)
    rt.data={
        'fixed':arrays(workspace/'data/ch03/reaction_v1/val.npz'),
        'cf':arrays(workspace/'data/ch03/varmion_v1/val.npz')}
    for name,kind in [('reaction_v1','fixed'),('varmion_v1','cf')]:
        path=workspace/f'data/ch03/{name}/val.npz'
        require(sha(path)==read(path.parent/'manifest.json')['val.npz'],
                'Validation array differs from its retained manifest')
        ids=rt.data[kind]['sample_id'].tolist()
        require(len(ids)==len(set(ids)) and all(':val:' in str(x) for x in ids),
                'Diagnostics accept explicit development validation IDs only')
        rt.inputs[str(path.relative_to(workspace))]=sha(path)
    return rt


def bind_case(rt,row,need_predictions=True):
    """Validate retained provenance without assigning a new training identity."""
    if row['id'] in rt.case_records:
        record=rt.case_records[row['id']]
        if need_predictions and 'val_predictions_sha256' not in record:
            path=rt.root/row['path']/'val_predictions.npz'
            require(path.is_file(),'Missing saved validation predictions')
            record['val_predictions_sha256']=sha(path)
            rt.inputs[str(path.relative_to(rt.root))]=record['val_predictions_sha256']
        return record
    from integrity import verify
    folder=rt.root/row['path']
    verify(folder,strict=False)
    job=read(folder.parent/'job.json')
    require(job['case']==row and job['epochs']==row['epochs'] and job['smoke_only'] is False,
            'Historical job is not the expected case: '+row['id'])
    for name in ['reaction_v1','varmion_v1','hints_v1']:
        require(job[name]==rt.inputs[f'data/ch03/{name}/manifest.json'],
                'Historical case/data identity differs: '+row['id'])
    saved=rt.torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
    identity=saved['identity']
    seed=saved.get('seed') if row['family']=='baseline' else identity.get('seed')
    require(seed==row['seed'],'Checkpoint seed differs from registry: '+row['id'])
    require(read(folder/'identity.json')==identity,'Serialized checkpoint identity differs')
    if row['family']=='baseline':
        require(identity['dataset_manifest_sha256']==job['reaction_v1'],
                'Baseline checkpoint training-data manifest differs from its job')
        require(saved['spec']['name']==row['variant'] and saved['config']['epochs']==row['epochs'],
                'Baseline variant/budget differs')
        for name,digest in identity['sources'].items():
            require(job['sources'].get(name)==digest,'Historical numerical source/job identity differs')
    else:
        require(all(identity.get(name)==job[name] for name in ['reaction_v1','varmion_v1','hints_v1']),
                'Checkpoint training-data manifests differ from its job')
        require(identity['sources']==job['sources'] and identity['config']['epochs']==row['epochs'],
                'Historical checkpoint source/budget differs from its job')
        if row['family']=='pod':
            require(identity['rank']==int(row['variant'].removeprefix('rank_')),'Wrong POD rank')
        elif row['family']=='physics':
            require(identity['case']['name']==row['variant'],'Wrong physics case')
        else:
            require(identity['case']==row,'Wrong checkpoint case')
            if row['family']=='varmion_v2':require(identity['variant']==row['variant'],'Wrong v2 variant')
    metrics=read(folder/'metrics.json')
    validate_metrics_case(row,metrics)
    record=dict(case=row,best_sha256=sha(folder/'best.pt'),job_sha256=sha(folder.parent/'job.json'),
        metrics_sha256=sha(folder/'metrics.json'),recorded_training_identity=identity)
    if need_predictions:
        prediction=folder/'val_predictions.npz'
        require(prediction.is_file(),'Missing saved validation predictions')
        record['val_predictions_sha256']=sha(prediction)
    rt.case_records[row['id']]=record
    rt.states[row['id']]=saved
    for p in [folder/'best.pt',folder.parent/'job.json',folder/'metrics.json']:
        rt.inputs[str(p.relative_to(rt.root))]=sha(p)
    if need_predictions:rt.inputs[str(prediction.relative_to(rt.root))]=sha(prediction)
    return record


def prediction(rt,row):
    bind_case(rt,row)
    result=arrays(rt.root/row['path']/'val_predictions.npz')
    ids=rt.data[row['dataset']]['sample_id']
    require(rt.np.array_equal(result['sample_id'],ids),'Saved prediction/sample alignment differs')
    require(result['prediction'].shape==rt.data[row['dataset']]['y'].shape
            and rt.np.isfinite(result['prediction']).all(),'Invalid saved prediction')
    return result


def new_output(output,workspace):
    output=Path(output).expanduser().resolve()
    workspace=Path(workspace).expanduser().resolve()
    require(not output.is_relative_to(workspace) and not output.is_relative_to(SOURCE),
            'Choose a separate diagnostic directory outside source/retained assets')
    output.mkdir(parents=True,exist_ok=False)
    return output


def finish(rt,output,status):
    require(source_identity()==rt.source,'Source changed during diagnostic execution')
    changed=[name for name,digest in rt.inputs.items() if sha(rt.root/name)!=digest]
    require(not changed,'Retained input changed during diagnostics')
    dump(output/'INPUTS.json',dict(source=rt.source,retained_root=str(rt.root),
        files=rt.inputs,case_records=list(rt.case_records.values()),old_identities_rewritten=False))
    dump(output/'STATUS.json',dict(passed=True,**status,source=rt.source,
        training_started=False,used_for_selection=False,split='val',historical_tests_used_for_tuning=False,
        input_files_unchanged=True,host=dict(platform=platform.platform(),python=sys.version,
        cpu_count=os.cpu_count(),numerical_threads=2)))
    files={p.relative_to(output).as_posix():sha(p) for p in sorted(output.rglob('*')) if p.is_file()}
    dump(output/'MANIFEST.json',files)


def save_figure(figure,output,name):
    figure.savefig(output/(name+'.png'),dpi=180,bbox_inches='tight')
    figure.savefig(output/(name+'.pdf'),bbox_inches='tight')
    import matplotlib.pyplot as plt
    plt.close(figure)
