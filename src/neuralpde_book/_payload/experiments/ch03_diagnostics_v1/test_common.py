"""Independent-stage preparation and recorded training-data provenance guards."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
import torch
from . import common


class DiagnosticInputTests(unittest.TestCase):
    def test_genuine_other_variant_metrics_cannot_be_attributed_to_this_case(self):
        for family,variant,fields in [('baseline','fno',dict(model='galerkin')),
            ('pod','rank_4',dict(rank=8)),('physics','energy_0',dict(case=dict(name='hybrid_32'))),
            ('varmion','varmion',dict(model='unstructured')),
            ('varmion_v2','spd_data',dict(variant='dense_data',kind='dense'))]:
            with self.subTest(family=family):
                row=dict(family=family,variant=variant,seed=0,epochs=400)
                metrics=dict(test_evaluations=0,seed=0,epochs=400,**fields)
                with self.assertRaisesRegex(ValueError,'Metrics'):
                    common.validate_metrics_case(row,metrics)

    def test_prepared_file_requires_original_manifest_even_in_single_stage(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary).resolve()
            folder=root/'prepared'
            folder.mkdir()
            dependency=folder/'basis.npz'
            dependency.write_bytes(b'original-prepared-basis')
            (folder/'prepared_manifest.json').write_text(json.dumps({'basis.npz':common.sha(dependency)}))
            self.assertEqual(common.manifest_file(SimpleNamespace(root=root,inputs={}),
                'prepared','basis.npz'),dependency)
            dependency.write_bytes(b'changed-before-start')
            with self.assertRaises(ValueError):
                common.manifest_file(SimpleNamespace(root=root,inputs={}),'prepared','basis.npz')

    def test_checkpoint_training_data_must_match_job_for_each_family(self):
        # The fixture is deliberately self-certified, so this tests the
        # semantic provenance guard rather than just an artifact byte hash.
        chapter=common.SOURCE/'chapters/ch03'
        sys.path.insert(0,str(chapter))
        try:
            from integrity import certify
            for family in ['baseline','varmion']:
                with self.subTest(family=family),tempfile.TemporaryDirectory() as temporary:
                    root=Path(temporary).resolve()
                    row=dict(id=family+'__s0',family=family,variant='varmion',seed=0,
                        path='case/run',epochs=1600)
                    run=root/row['path']
                    run.mkdir(parents=True)
                    hashes={name:'expected-'+name for name in ['reaction_v1','varmion_v1','hints_v1']}
                    job=dict(case=row,epochs=1600,smoke_only=False,sources={'a.py':'recorded'},**hashes)
                    identity=dict(case=row,seed=0,config=dict(epochs=1600),sources=job['sources'],**hashes)
                    saved=dict(identity=identity,seed=0,config=dict(epochs=1600),spec=dict(name='varmion'))
                    if family=='baseline':identity['dataset_manifest_sha256']='different-training-manifest'
                    else:identity['varmion_v1']='different-training-manifest'
                    torch.save(saved,run/'best.pt')
                    (run/'identity.json').write_text(json.dumps(identity))
                    (run/'metrics.json').write_text(json.dumps(dict(test_evaluations=0,seed=0)))
                    (run.parent/'job.json').write_text(json.dumps(job))
                    certify(run)
                    rt=SimpleNamespace(root=root,torch=torch,inputs={
                        f'data/ch03/{name}/manifest.json':digest for name,digest in hashes.items()},
                        case_records={},states={})
                    with self.assertRaisesRegex(ValueError,'training-data manifest'):
                        common.bind_case(rt,row,need_predictions=False)
        finally:
            sys.path.remove(str(chapter))
