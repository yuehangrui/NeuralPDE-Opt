"""Ch3 fusion contracts: old defaults, opt-in terms, and strong-form oracles.

Tiny training tests below are disposable test fixtures, not formal experiments.
No old-result acceptance is inferred from a successful fixture.
"""
import json
import math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from experiments.ch03_physics_v1.physics import P1System, TorchP1, objective
from experiments.ch03_varmion_v1.model import VariationalMap, UnstructuredMap
from experiments.ch03_varmion_v2.model_v2 import MatrixMap
from experiments.ch03_varmion_v1.load_channels import assemble_top_neumann_load
from experiments.ch03_strong_operator import strong_operator
from experiments.ch03_strong_operator import workflow as strong_workflow
from experiments.ch03_strong_operator.model import CoordinateDeepONet
from experiments.ch03_strong_operator.strong_operator import load_config, sample_pde_inputs, strong_residuals

@pytest.mark.parametrize("epsilon", [0.01, 0.37], ids=["physical-epsilon", "rescaled-epsilon"])
def test_strong_continuous_manufactured_bulk_residual_is_second_order(epsilon):
    """Catch a wrong sign/spacing/epsilon without manufacturing f by stencil.

    y=sin(pi*x)sin(pi*y) has continuous -Delta y=2*pi^2*y, so the prescribed
    source is exactly f=(2*epsilon*pi^2+c)*y.  The central-difference residual
    equals -epsilon*pi^4*h^2*y/6+O(h^4).  Because ||y||_L2=1/2, its L2 error
    divided by h^2 tends to epsilon*pi^4/12.  The h^2-weighted interior sum
    integrates this squared sine mode exactly on every grid in the study.
    """
    grids = (8, 16, 32)
    errors = []
    for n in grids:
        axis = torch.linspace(0.0, 1.0, n + 1, dtype=torch.float64)
        xx, yy = torch.meshgrid(axis, axis, indexing="ij")
        exact_solution = torch.sin(math.pi * xx) * torch.sin(math.pi * yy)
        coefficient = 1.25 + 0.2 * torch.cos(math.pi * xx) * torch.cos(2.0 * math.pi * yy)
        continuous_source = (2.0 * epsilon * math.pi**2 + coefficient) * exact_solution
        inputs = {
            "c": coefficient.unsqueeze(0),
            "f": continuous_source.unsqueeze(0),
            "g": torch.zeros_like(exact_solution).unsqueeze(0),
        }
        bulk, boundary = strong_residuals(
            exact_solution.unsqueeze(0), inputs, epsilon=epsilon
        )
        assert bulk.shape == (1, n - 1, n - 1)
        assert bool(torch.isfinite(bulk).all())
        assert float(boundary.abs().max()) < 5.0e-15
        assert float(bulk[0, n // 2 - 1, n // 2 - 1]) < 0.0
        # Physical rectangle weights h^2; avoid a grid-dependent plain RMS.
        error = float(torch.linalg.vector_norm(bulk) / n)
        assert math.isfinite(error) and error > 1.0e-9
        errors.append(error)

    assert errors[0] > errors[1] > errors[2]
    for coarse_error, fine_error in zip(errors, errors[1:]):
        ratio = coarse_error / fine_error
        assert 3.95 <= ratio <= 4.05, (epsilon, grids, errors, ratio)
    leading_constant = epsilon * math.pi**4 / 12.0
    assert math.isclose(
        errors[-1] * grids[-1] ** 2,
        leading_constant,
        rel_tol=0.01,
        abs_tol=0.0,
    ), "the residual must have the independently derived h^2 coefficient"


def test_strong_tiny_training_changes_real_checkpoint_parameters_and_honors_budget(
    tmp_path, monkeypatch
):
    """Catch skipped/no-op optimization or saving the untrained initial model.

    The observer delegates every call to the genuine torch Adam step, records
    its real gradient/update norms, and leaves both optimization and objective
    code intact.  Thus history counts alone cannot satisfy the budget check.
    Independent same-seed model tensors and actual predictions also establish
    that the checkpoint contains a learned change.
    """
    config_path = Path(strong_workflow.__file__).with_name("config_tiny.json")
    config = load_config(config_path)
    seed = int(config["seeds"][0])
    epochs = int(config["epochs"])
    steps_per_epoch = math.ceil(int(config["train_inputs"]) / int(config["batch_size"]))
    expected_steps = epochs * steps_per_epoch
    # Fail before training if the named tiny fixture silently becomes costly.
    assert epochs == 1 and expected_steps == 2
    assert int(config["grid_n"]) <= 8
    assert int(config["train_inputs"]) <= 4
    assert int(config["width"]) <= 8 and int(config["latent_dim"]) <= 8

    run_dir = tmp_path / "tiny-strong-training"
    payload_root = Path(strong_workflow.__file__).resolve().parents[2]
    assert not run_dir.resolve().is_relative_to(payload_root), (
        "training artifacts must remain outside the frozen payload"
    )
    observed_steps = []
    real_adam_step = torch.optim.Adam.step

    def observe_real_adam_step(optimizer, *args, **kwargs):
        parameters = [
            parameter
            for group in optimizer.param_groups
            for parameter in group["params"]
            if parameter.requires_grad
        ]
        before = [parameter.detach().clone() for parameter in parameters]
        gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
        assert gradients and all(bool(torch.isfinite(gradient).all()) for gradient in gradients)
        gradient_squared = sum(float(gradient.detach().double().square().sum()) for gradient in gradients)
        result = real_adam_step(optimizer, *args, **kwargs)
        update_squared = sum(
            float((parameter.detach().double() - old.double()).square().sum())
            for parameter, old in zip(parameters, before)
        )
        observed_steps.append((math.sqrt(gradient_squared), math.sqrt(update_squared)))
        return result

    monkeypatch.setattr(torch.optim.Adam, "step", observe_real_adam_step)
    # Restore the caller's RNG state after constructing/training the real nets.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        initial_model = CoordinateDeepONet(
            width=int(config["width"]), latent_dim=int(config["latent_dim"])
        ).to(device="cpu", dtype=torch.float32)
        initial_model.eval()
        initial_parameters = {
            name: parameter.detach().clone()
            for name, parameter in initial_model.named_parameters()
        }
        manifest = strong_workflow.train_run(config_path, run_dir, seed=seed, device="cpu")
        checkpoint = torch.load(run_dir / "checkpoint.pt", map_location="cpu", weights_only=True)
        learned_model = CoordinateDeepONet(
            width=int(config["width"]), latent_dim=int(config["latent_dim"])
        ).to(device="cpu", dtype=torch.float32)
        learned_model.load_state_dict(checkpoint["state_dict"], strict=True)
        learned_model.eval()

    history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
    saved_manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert saved_manifest == manifest
    assert manifest["optimizer_steps"] == expected_steps
    assert manifest["epochs_completed"] == epochs
    assert len(history) == epochs
    for epoch, row in enumerate(history, start=1):
        assert row["epoch"] == epoch
        assert row["optimizer_steps"] == epoch * steps_per_epoch
        assert math.isfinite(row["train_objective"]) and row["train_objective"] >= 0.0
        assert math.isfinite(row["validation_objective"]) and row["validation_objective"] >= 0.0
    assert len(observed_steps) == expected_steps
    assert all(
        math.isfinite(gradient_norm) and gradient_norm > 0.0
        and math.isfinite(update_norm) and update_norm > 0.0
        for gradient_norm, update_norm in observed_steps
    ), "every reported optimizer step must perform a finite, nonzero tensor update"

    learned_parameters = dict(learned_model.named_parameters())
    assert learned_parameters.keys() == initial_parameters.keys()
    assert all(bool(torch.isfinite(parameter).all()) for parameter in learned_parameters.values())
    changed_names = [
        name for name, parameter in learned_parameters.items()
        if not torch.equal(parameter.detach(), initial_parameters[name])
    ]
    assert changed_names, "checkpoint is identical to the same-seed untrained model"
    delta_squared = sum(
        float((parameter.detach().double() - initial_parameters[name].double()).square().sum())
        for name, parameter in learned_parameters.items()
    )
    initial_squared = sum(float(parameter.double().square().sum()) for parameter in initial_parameters.values())
    assert initial_squared > 0.0
    assert math.sqrt(delta_squared / initial_squared) > 1.0e-6, (
        "checkpoint change must exceed negligible floating-point perturbations",
        changed_names,
    )

    probe = sample_pde_inputs(
        1, int(config["grid_n"]), seed=int(config["heldout_seed"]),
        device="cpu", dtype=torch.float32,
    )
    with torch.no_grad():
        initial_prediction = initial_model(probe)
        learned_prediction = learned_model(probe)
    assert bool(torch.isfinite(learned_prediction).all())
    assert float((learned_prediction - initial_prediction).abs().max()) > 1.0e-7, (
        "the saved parameter update must alter the real operator prediction"
    )


@pytest.mark.parametrize("field", ["width", "latent_dim"])
@pytest.mark.parametrize("invalid_size", [1, 3])
def test_strong_config_rejects_sizes_below_the_model_minimum(field, invalid_size):
    """Reject unusable architectures during configuration validation."""
    config_path = Path(strong_operator.__file__).with_name("config_tiny.json")
    config = strong_operator.load_config(config_path)
    config[field] = invalid_size

    with pytest.raises(ValueError, match=field):
        strong_operator.validate_config(config)


def test_strong_config_accepts_the_model_minimum_sizes():
    """The validated lower boundary must build a usable operator."""
    config_path = Path(strong_operator.__file__).with_name("config_tiny.json")
    config = strong_operator.load_config(config_path)
    config.update(width=4, latent_dim=4)
    config = strong_operator.validate_config(config)

    model = CoordinateDeepONet(width=config["width"], latent_dim=config["latent_dim"])
    prediction = model(strong_operator.sample_pde_inputs(1, 2, seed=0))

    assert prediction.shape == (1, 3, 3)
    assert torch.isfinite(prediction).all()


@pytest.fixture
def isolated_strong_payload(tmp_path, monkeypatch):
    """Exercise the real tree hasher against a temporary source/runtime tree."""
    root = tmp_path / "payload"
    source_files = {
        "experiments/ch03_strong_operator/model.py": "MODEL_VERSION = 1\n",
        "experiments/ch03_strong_operator/config.json": '{"width": 8}\n',
        "src/neuralpde_opt/chapter3/data.py": "DATA_PROTOCOL = 1\n",
    }
    for relative, contents in source_files.items():
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(contents, encoding="utf-8")
    monkeypatch.setattr(strong_workflow, "_payload_root", lambda: root)
    return root


@pytest.mark.parametrize(
    "runtime_directory",
    ["data", "results", "logs", "verification", "development", ".pytest_cache"],
)
def test_strong_source_identity_ignores_created_and_changed_runtime_artifacts(
    isolated_strong_payload, runtime_directory
):
    """Training outputs and logs must not invalidate the training source hash."""
    baseline = strong_workflow.source_identity()
    artifact = isolated_strong_payload / runtime_directory / "nested" / "runtime.json"
    artifact.parent.mkdir(parents=True)
    artifact.write_text('{"step": 1}\n', encoding="utf-8")

    assert strong_workflow.source_identity() == baseline

    artifact.write_text('{"step": 2}\n', encoding="utf-8")
    assert strong_workflow.source_identity() == baseline


@pytest.mark.parametrize(
    "relative_source",
    [
        "experiments/ch03_strong_operator/model.py",
        "experiments/ch03_strong_operator/config.json",
        "src/neuralpde_opt/chapter3/data.py",
    ],
)
def test_strong_source_identity_detects_source_and_protocol_changes(
    isolated_strong_payload, relative_source
):
    """Excluding runtime data must retain real source and configuration binding."""
    baseline = strong_workflow.source_identity()
    source = isolated_strong_payload / relative_source
    original = source.read_text(encoding="utf-8")
    source.write_text(original + "\n", encoding="utf-8")

    assert strong_workflow.source_identity() != baseline


def test_strong_lifecycle_allows_the_payload_results_directory(isolated_strong_payload):
    """The common extension results tree must support train/evaluate/verify."""
    config_path = Path(strong_operator.__file__).with_name("config_tiny.json")
    run = isolated_strong_payload / "results" / "strong-operator-smoke"

    strong_workflow.train_run(config_path, run, seed=0, device="cpu")
    strong_workflow.evaluate_run(run, device="cpu")
    verified = strong_workflow.verify_run(run, device="cpu")

    assert verified["status"] == "identity_verified"



def _legacy_objective(prediction,target,label_mask,local_matrix,kernel,physics_weight,label_count,total_count):
    data=prediction.sum()*0
    if label_count:
        selected=label_mask.bool()
        if selected.any():
            truth=target[selected]
            data=((kernel.norm2(prediction[selected]-truth)/kernel.norm2(truth)).sum()
                  *total_count/(label_count*len(prediction)))
    energy=2*kernel.energy(prediction,local_matrix).mean() if physics_weight else prediction.sum()*0
    return data+physics_weight*energy,data,energy


@pytest.mark.parametrize('physics_weight,label_count',[(0.,2),(1.,0),(1.,2)])
def test_default_weak_objective_retains_old_tuple_values_and_gradients(physics_weight,label_count):
    system=P1System(4,.01);kernel=TorchP1(system,dtype=torch.float64)
    rng=np.random.default_rng(14);c=1.+rng.random((2,5,5))
    local=kernel.local(c);truth=torch.tensor(np.stack([system.solve(v) for v in c]),dtype=torch.float64)
    values=truth*.8;mask=torch.ones(2,dtype=torch.bool) if label_count else torch.zeros(2,dtype=torch.bool)
    old_pred=values.clone().requires_grad_();new_pred=values.clone().requires_grad_()
    old=_legacy_objective(old_pred,truth,mask,local,kernel,physics_weight,label_count,2)
    new=objective(new_pred,truth,mask,local,kernel,physics_weight,label_count,2)
    assert len(old)==len(new)==3
    assert all(torch.equal(a,b) for a,b in zip(old,new))
    old_grad=torch.autograd.grad(old[0],old_pred)[0]
    new_grad=torch.autograd.grad(new[0],new_pred)[0]
    assert torch.equal(old_grad,new_grad)
    diagnostic=objective(new_pred,truth,mask,local,kernel,physics_weight,label_count,2,
                         residual_weight=0.,return_residual=True)
    assert len(diagnostic)==4 and all(torch.equal(a,b) for a,b in zip(new,diagnostic[:3]))
    assert diagnostic[3].item()==0.


def test_weak_residual_loss_matches_independent_lumped_dual_matrix_formula():
    system=P1System(4,.01);kernel=TorchP1(system,dtype=torch.float64)
    rng=np.random.default_rng(88);c=1.+rng.random((2,5,5));values=rng.normal(size=(2,5,5))
    values.reshape(2,-1)[:,system.boundary]=0.
    result=kernel.weak_residual_loss(torch.tensor(values),kernel.local(c)).numpy()
    expected=[]
    for coefficient,value in zip(c,values):
        matrix,load=system.assemble(coefficient)
        residual=(matrix@value.ravel()-load)[system.interior];weights=load[system.interior]
        expected.append(np.sum(residual**2/weights)/np.sum(weights**2/weights))
    np.testing.assert_allclose(result,expected,rtol=1e-13,atol=1e-13)


@pytest.mark.parametrize('kind',['varmion','unstructured','v2-dense','v2-spd'])
def test_optional_boundary_none_retains_historical_forward_and_state_dict(kind):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(21);rank=4;c=torch.rand(2,65,65,dtype=torch.float64)+.5
        z=torch.randn(2,rank,dtype=torch.float64);zero=torch.zeros_like(z)
        if kind=='varmion':
            model=VariationalMap(1.,.2,np.eye(rank),width=8).double();x=c
            expected=lambda:torch.einsum('bij,bj->bi',model.matrix(c),z)
        elif kind=='unstructured':
            model=UnstructuredMap(1.,.2,np.eye(rank),width=8).double();x=c
            def expected():
                sensors=((c[:,::4,::4]-model.mean_c)/model.std_c).flatten(1)
                return z@model.k0.T+.1*model.network(torch.cat([sensors,z],dim=1))
        else:
            model=MatrixMap(kind.removeprefix('v2-'),1.,.2,np.eye(rank),width=8).double();x=c[:,::4,::4].flatten(1)
            expected=lambda:torch.einsum('bij,bj->bi',model.matrix(x),z)
        before={k:v.clone() for k,v in model.state_dict().items()}
        original=expected();assert torch.equal(model(x,z),original)
        assert torch.equal(model(x,z,zero),original)
        assert all(torch.equal(v,before[k]) for k,v in model.state_dict().items())
        for invalid in [z[:,:-1],z.float(),torch.full_like(z,float('nan')),[]]:
            with pytest.raises(ValueError):model(x,z,invalid)


def test_neumann_helper_rejects_empty_resolution_before_edge_division():
    mesh=SimpleNamespace(dim=2,n=0,nodes=np.zeros((1,2)))
    with pytest.raises(ValueError):assemble_top_neumann_load(mesh,np.zeros(1))


@pytest.mark.parametrize('name',['input_parameters','c','f','g'])
def test_strong_model_rejects_complex_inputs_before_real_cast(name):
    inputs=sample_pde_inputs(1,4,seed=0)
    inputs[name]=inputs[name].to(torch.complex64)+1j
    model=CoordinateDeepONet(width=4,latent_dim=4)
    with pytest.raises(ValueError):model(inputs)


def test_strong_discretization_and_model_reject_integer_or_nonmapping_inputs():
    with pytest.raises(ValueError):
        strong_operator.discretize_parameters(torch.zeros((1,4),dtype=torch.int64),4,seed=0)
    model=CoordinateDeepONet(width=4,latent_dim=4)
    with pytest.raises(ValueError):model([])
    with pytest.raises(ValueError):strong_operator.strong_residuals(torch.zeros((1,5,5)),None)


