"""Real epoch-journal interruption tests across the four experiment trainers."""
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from neuralpde_opt.chapter3.checkpoint_artifacts import same_values, validate_run_artifacts
from neuralpde_opt.chapter3.operator_training import P1Geometry
from neuralpde_opt.chapter3.reference import save_geometry

ROOT = Path(__file__).resolve().parents[1]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Interrupted(RuntimeError):
    pass


class CheckpointArtifactRepairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        pod_dir = ROOT / 'experiments/ch03_pod_v1'
        physics_dir = ROOT / 'experiments/ch03_physics_v1'
        v1_dir = ROOT / 'experiments/ch03_varmion_v1'
        v2_dir = ROOT / 'experiments/ch03_varmion_v2'
        cls.pod = load(pod_dir / 'pod.py', 'checkpoint_repair_pod')
        with patch.dict(sys.modules, {'pod': cls.pod}):
            cls.pod_train = load(pod_dir / 'train.py', 'checkpoint_repair_pod_train')
        cls.physics = load(physics_dir / 'physics.py', 'checkpoint_repair_physics')
        with patch.dict(sys.modules, {'physics': cls.physics}):
            cls.physics_train = load(physics_dir / 'run.py', 'checkpoint_repair_physics_train')
        cls.common = load(v1_dir / 'common.py', 'checkpoint_repair_common')
        cls.v1_model = load(v1_dir / 'model.py', 'checkpoint_repair_v1_model')
        with patch.dict(sys.modules, {'common': cls.common}):
            cls.v1_train = load(v1_dir / 'train_coeff.py', 'checkpoint_repair_v1_train')
        cls.v2_model = load(v2_dir / 'model_v2.py', 'checkpoint_repair_v2_model')
        with patch.dict(sys.modules, {'common': cls.common, 'model_v2': cls.v2_model}):
            cls.v2_train = load(v2_dir / 'trainer_v2.py', 'checkpoint_repair_v2_train')
        cls.fixture = tempfile.TemporaryDirectory()
        save_geometry(Path(cls.fixture.name) / 'geometry.npz', 4)
        cls.geometry = P1Geometry(Path(cls.fixture.name) / 'geometry.npz')
        cls.system = cls.physics.P1System(4, .01)
        rng = np.random.default_rng(817)
        cls.data, cls.coefficients, cls.matrix_data = {}, {}, {}
        for split, count in [('train', 6), ('val', 3)]:
            c = 1 + .2 * np.tanh(rng.normal(size=(count, 5, 5)))
            cls.data[split] = dict(c=c, y=np.stack([cls.system.solve(value) for value in c]),
                sample_id=np.asarray([f'reaction-v1:{split}:{i:04d}' for i in range(count)]))
            z = rng.normal(size=(count, 3))
            alpha = .8 * z
            shared = dict(z=z, alpha=alpha, denominator=(alpha * alpha).sum(1) + .01,
                          projection_squared=np.full(count, .01))
            cls.coefficients[split] = dict(shared, c=rng.uniform(.8, 1.2, size=(count, 65, 65)))
            cls.matrix_data[split] = dict(shared, sensors=rng.uniform(.8, 1.2, size=(count, 289)))
        cls.norm = cls.physics_train.normalize_inputs(cls.data, cls.geometry)
        cls.basis = cls.pod.fit_pod(cls.data['train'], cls.geometry, 2)
        cls.arrays = cls.pod.prepare_arrays(cls.data, cls.basis, cls.geometry, cls.norm, 2, 1)
        cls.pool = dict(sensors=rng.uniform(.8, 1.2, size=(4, 289)), B=np.broadcast_to(np.eye(3), (4, 3, 3)).copy())
        cls.pod_config = json.loads((pod_dir / 'config.json').read_text())
        cls.pod_config.update(epochs=1, ranks=[2], seeds=[2], batch_size=3,
            checkpoint_every=1, width=8, depth=1, sensor_stride=1, cpu_threads=1)
        cls.case = dict(name='checkpoint_repair_hybrid', labels=6, physics_weight=1.)
        cls.physics_config = json.loads((physics_dir / 'config.json').read_text())
        cls.physics_config.update(epochs=1, seeds=[2], batch_size=3, eval_batch_size=3,
            checkpoint_every=1, train_eval_every=1, cpu_threads=1, cases=[cls.case],
            model=dict(name='fno', kwargs=dict(modes=2, width=4, layers=1, hard_boundary=True)))
        cls.coefficient_config = dict(epochs=1, batch_size=3, checkpoint_every=1,
            learning_rate=.001, weight_decay=1e-5, min_lr=1e-6, grad_clip=1.,
            operator_weight=1., operator_batch_size=2)
        cls.identity = dict(fixture='checkpoint-repair', sources={'fixture_source': 'fixed'})

    @classmethod
    def tearDownClass(cls):
        cls.fixture.cleanup()

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def module(self, family):
        return {'pod': self.pod_train, 'physics': self.physics_train,
                'v1_hints': self.v1_train, 'v2': self.v2_train}[family]

    def config(self, family, **changes):
        config = copy.deepcopy(self.pod_config if family == 'pod' else
                               self.physics_config if family == 'physics' else self.coefficient_config)
        config.update(changes)
        return config

    def invoke(self, family, path, config, resume=False, stop_after=None, identity=None):
        identity = self.identity if identity is None else identity
        with contextlib.redirect_stdout(io.StringIO()):
            if family == 'pod':
                return self.pod_train.train_one(path, config, self.arrays,
                    np.sqrt(self.basis['eigenvalues'][:2]), 2, 2, identity,
                    resume=resume, stop_after=stop_after)
            if family == 'physics':
                return self.physics_train.train_one(path, config, self.case, 2, self.data,
                    self.geometry, self.system, self.norm, identity, 'cpu', resume=resume, stop_after=stop_after)
            if family == 'v1_hints':
                factory = lambda: self.v1_model.VariationalMap(1., .2, np.eye(3), width=8)
                return self.v1_train.fit(path, config, 2, factory, self.coefficients,
                    identity, 'cpu', resume=resume, stop_after=stop_after)
            factory = lambda: self.v2_model.MatrixMap('spd', 1., .2, np.eye(3), width=8)
            return self.v2_train.fit(path, config, 2, factory, self.matrix_data, self.pool,
                identity, 'cpu', resume=resume, stop_after=stop_after)

    def finish(self, family, path, state, config):
        with contextlib.redirect_stdout(io.StringIO()):
            if family == 'pod':
                return self.pod_train.finish_one(path, state, config, self.arrays,
                    self.basis, 2, self.data, self.geometry)
            if family == 'physics':
                return self.physics_train.finish_one(path, state, config, self.case,
                    self.data, self.geometry, self.system, 'cpu')
            self.common.certify(path, 'COMPLETE')

    @staticmethod
    def files(path):
        return {str(item.relative_to(path)): item.read_bytes() for item in path.rglob('*') if item.is_file()}

    def test_final_commit_gaps_restore_best_and_history_without_updates(self):
        for family in ('pod', 'physics', 'v1_hints', 'v2'):
            for boundary in ('best', 'history'):
                with self.subTest(family=family, boundary=boundary):
                    path, config = self.root / f'{family}-{boundary}', self.config(family)
                    module = self.module(family)
                    original_save, original_dump = module.save, module.dump

                    def save(destination, value):
                        if boundary == 'best' and Path(destination).name == 'best.pt':
                            raise Interrupted('final last committed, before best')
                        return original_save(destination, value)

                    def dump(destination, value):
                        if (boundary == 'history' and Path(destination).name == 'history.json'
                                and isinstance(value, list) and value and value[-1]['epoch'] == 1):
                            raise Interrupted('final last/best committed, before history')
                        return original_dump(destination, value)

                    with patch.object(module, 'save', save), patch.object(module, 'dump', dump), self.assertRaises(Interrupted):
                        self.invoke(family, path, config)
                    committed = torch.load(path / 'last.pt', map_location='cpu', weights_only=True)
                    last_bytes = (path / 'last.pt').read_bytes()
                    best_bytes = (path / 'best.pt').read_bytes() if (path / 'best.pt').exists() else None
                    resumed = self.invoke(family, path, config, resume=True)
                    self.assertTrue(same_values(committed, resumed))
                    self.assertEqual((path / 'last.pt').read_bytes(), last_bytes)
                    if best_bytes is not None:
                        self.assertEqual((path / 'best.pt').read_bytes(), best_bytes)
                    self.assertEqual(json.loads((path / 'history.json').read_text()), committed['history'])
                    selected = torch.load(path / 'best.pt', map_location='cpu', weights_only=True)
                    self.assertTrue(same_values(selected['model'], committed['best_model']))
                    saved_rng = committed['torch_rng'] if family == 'pod' else committed['rng']['torch_cpu']
                    self.assertTrue(torch.equal(torch.get_rng_state(), saved_rng))
                    before = self.files(path)
                    validate_run_artifacts(path, repair=True, save=original_save, dump=original_dump, require_complete=True)
                    self.assertEqual(self.files(path), before)
                    self.finish(family, path, resumed, config)
                    self.assertTrue((path / 'COMPLETE').is_file())

    def test_stale_artifacts_cannot_be_certified_without_recovery(self):
        for family in ('pod', 'physics', 'v1_hints', 'v2'):
            for artifact in ('history', 'best'):
                with self.subTest(family=family, artifact=artifact):
                    path, config = self.root / f'{family}-stale-{artifact}', self.config(family)
                    state = self.invoke(family, path, config)
                    if artifact == 'history':
                        (path / 'history.json').write_text('[]')
                    else:
                        selected = torch.load(path / 'best.pt', map_location='cpu', weights_only=True)
                        key = next(iter(selected['model']))
                        selected['model'][key] = selected['model'][key] + .1
                        torch.save(selected, path / 'best.pt')
                    before = self.files(path)
                    with self.assertRaises(ValueError):
                        self.finish(family, path, state, config)
                    self.assertFalse((path / 'COMPLETE').exists())
                    self.assertEqual(self.files(path), before)

    def test_invalid_journal_is_rejected_before_derived_writes(self):
        for family in ('pod', 'physics', 'v1_hints', 'v2'):
            path, config = self.root / (family + '-bad-journal'), self.config(family)
            original = self.invoke(family, path, config)
            for change in ('identity', 'history', 'best_epoch', 'selected_weights', 'selected_shape', 'steps'):
                with self.subTest(family=family, change=change):
                    state = copy.deepcopy(original)
                    if change == 'identity':
                        state['identity']['sources']['fixture_source'] = 'changed'
                    elif change == 'history':
                        state['history'][0]['val_l2'] += .1
                    elif change == 'best_epoch':
                        state['best_epoch'] = 0
                    elif change == 'selected_weights':
                        key = next(iter(state['best_model']))
                        state['best_model'][key] = state['best_model'][key] + .1
                    elif change == 'selected_shape':
                        key = next(iter(state['best_model']))
                        state['best_model'][key] = torch.zeros(7)
                    else:
                        state['optimizer_steps' if 'optimizer_steps' in state else 'steps'] = 0
                    torch.save(state, path / 'last.pt')
                    (path / 'history.json').write_text('stale')
                    before = self.files(path)
                    with self.assertRaises(ValueError):
                        self.invoke(family, path, config, resume=True)
                    self.assertEqual(self.files(path), before)

    def test_valid_completed_skip_preserves_bytes_and_rng_and_rejects_sealed_damage(self):
        for family in ('pod', 'physics', 'v1_hints', 'v2'):
            with self.subTest(family=family):
                path, config = self.root / (family + '-sealed'), self.config(family)
                state = self.invoke(family, path, config)
                self.finish(family, path, state, config)
                before = self.files(path)
                torch.manual_seed(113)
                rng = torch.get_rng_state().clone()
                resumed = self.invoke(family, path, config, resume=True)
                self.assertTrue(same_values(state, resumed))
                self.assertTrue(torch.equal(torch.get_rng_state(), rng))
                self.assertEqual(self.files(path), before)
                (path / 'history.json').write_text('[]')
                damaged = self.files(path)
                with self.assertRaises(ValueError):
                    self.invoke(family, path, config, resume=True)
                self.assertEqual(self.files(path), damaged)

    def test_normal_epoch_resume_stays_bitwise_equal(self):
        for family in ('pod', 'physics', 'v1_hints', 'v2'):
            with self.subTest(family=family):
                config = self.config(family, epochs=3)
                direct = self.invoke(family, self.root / (family + '-direct'), config)
                path = self.root / (family + '-resume')
                self.invoke(family, path, config, stop_after=1)
                resumed = self.invoke(family, path, config, resume=True)
                self.assertTrue(same_values({key: value for key, value in direct.items() if key != 'elapsed_seconds'},
                                            {key: value for key, value in resumed.items() if key != 'elapsed_seconds'}))

    def test_pod_epoch_zero_survives_first_periodic_checkpoint_gap(self):
        config = self.config('pod', epochs=2, checkpoint_every=2)
        path = self.root / 'pod-first-gap'
        with patch.object(self.pod_train, 'evaluate_coefficients', side_effect=Interrupted('before first periodic checkpoint')):
            with self.assertRaises(Interrupted):
                self.invoke('pod', path, config)
        initial = torch.load(path / 'last.pt', map_location='cpu', weights_only=True)
        self.assertEqual(initial['epoch'], 0)
        self.assertEqual(initial['optimizer_steps'], 0)
        self.assertEqual(initial['history'], [])
        self.assertIsNone(initial['best_model'])
        direct = self.invoke('pod', self.root / 'pod-first-direct', config)
        resumed = self.invoke('pod', path, config, resume=True)
        self.assertTrue(same_values({key: value for key, value in direct.items() if key != 'elapsed_seconds'},
                                    {key: value for key, value in resumed.items() if key != 'elapsed_seconds'}))
        legacy = self.root / 'identified-no-journal'
        legacy.mkdir()
        self.pod_train.dump(legacy / 'identity.json', {**self.identity, 'config': config, 'rank': 2, 'seed': 2})
        before = self.files(legacy)
        with self.assertRaisesRegex(ValueError, 'not exact resume'):
            self.invoke('pod', legacy, config, resume=True)
        self.assertEqual(self.files(legacy), before)

    def test_common_prepared_folders_without_journal_are_unchanged(self):
        path = self.root / 'prepared'
        path.mkdir()
        self.common.dump(path / 'preparation.json', {'prepared': True})
        self.common.certify(path, 'PREPARED')
        self.common.verify(path, 'PREPARED')
        self.assertFalse((path / 'last.pt').exists())
        self.assertFalse((path / 'best.pt').exists())
        self.assertFalse((path / 'history.json').exists())

    def test_finish_and_certify_never_reseal_damaged_complete_records(self):
        for api in ('pod_finish', 'physics_finish', 'physics_certify', 'common_certify_v1', 'common_certify_v2'):
            with self.subTest(api=api):
                family = ('pod' if api == 'pod_finish' else 'physics' if api.startswith('physics')
                          else 'v1_hints' if api.endswith('v1') else 'v2')
                path, config = self.root / api, self.config(family)
                state = self.invoke(family, path, config)
                if api.startswith('common_'):
                    (path / 'certified-extra.bin').write_bytes(b'original certified auxiliary artifact')
                self.finish(family, path, state, config)

                def repeat():
                    if api.endswith('_finish'):
                        return self.finish(family, path, state, config)
                    if api == 'physics_certify':
                        return self.physics_train.certify(path)
                    return self.common.certify(path, 'COMPLETE')

                before = self.files(path)
                rng = torch.get_rng_state().clone()
                result = repeat()
                if api.endswith('_finish'):
                    self.assertEqual(result, json.loads((path / 'metrics.json').read_text()))
                else:
                    self.assertIsNone(result)
                self.assertTrue(torch.equal(torch.get_rng_state(), rng))
                self.assertEqual(self.files(path), before)
                # Damage a certified non-journal artifact. A derived-only check
                # must not allow this file to be silently included in a new seal.
                victim = path / ('train_predictions.npz' if family in ('pod', 'physics') else 'certified-extra.bin')
                victim.write_bytes(b'changed non-journal artifact')
                damaged = self.files(path)
                with self.assertRaises((ValueError, FileNotFoundError)):
                    repeat()
                self.assertEqual(self.files(path), damaged)


if __name__ == '__main__':
    unittest.main()
