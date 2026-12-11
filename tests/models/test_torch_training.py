import numpy as np
import pytest
import sys

from dryml import F
from dryml.core.store.dir import DirStore
from dryml.core.tensor_spec import TensorSpec
from dryml.data import ArgMax, ArrayDataset, Batch, Map, Pipe, Project, Select
from dryml.core import Object, Repo
from dryml.managed import ManagedConfig
from dryml.models import AutoEncoder, Experiment


torch = pytest.importorskip("torch")
if not hasattr(torch, "Tensor"):
    sys.modules.pop("torch", None)
    pytest.skip("PyTorch is not installed.", allow_module_level=True)

from dryml.models.torch import Model as TorchModel


class EffectfulModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, value):
        self.calls += 1
        return value


class DynamicSelectionTorchModel(TorchModel):
    """Expose per-value custom selection for the training fallback regression."""

    def _runtime_selection_facts(self, args, kwargs):
        from dryml.core.backend import Backend

        self.selection_shapes.append(tuple(args[0].shape))
        return Backend.torch, None


class DatasetContinuationTorchPairs(Object, torch.utils.data.Dataset):
    """Definition-owned native map-style pairs for positional compatibility proof."""

    def __init__(self, values):
        self.values = values

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        value = torch.as_tensor(self.values[index])
        return value, value


def _tiny_tensorflow_pairs():
    """Yield fixed TensorFlow examples for the real cross-backend trainer path."""
    import tensorflow as tf

    yield tf.constant([0.0], dtype=tf.float32), tf.constant([0.0], dtype=tf.float32)
    yield tf.constant([1.0], dtype=tf.float32), tf.constant([2.0], dtype=tf.float32)


def test_torch_basic_training_updates_experiment_state():
    from dryml.core.repo import get_default_repo
    from dryml.models.torch import Model, Optimizer, Training

    assert get_default_repo() is None
    x = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32)
    y = np.array([[0.0], [2.0], [4.0], [6.0]], dtype=np.float32)
    ds = Batch(ArrayDataset((x, y)), 2)

    model = Model(torch.nn.Linear, 1, 1)
    optimizer = Optimizer(torch.optim.SGD, target=model, lr=0.01)
    train_fn = Training(
        optimizer=optimizer,
        loss_cls=torch.nn.MSELoss,
        epochs=2,
        verbose=0,
    )
    exp = Experiment(model, train_fn, train_data=ds)

    losses = train_fn(exp)

    assert len(losses) == 4
    assert exp.state.epoch == 2
    assert exp.state.step == 4
    assert exp.state.examples_seen == 8
    assert exp.state.phase is None
    assert optimizer.obj is not None
    assert optimizer.obj.param_groups[0]["lr"] == 0.01
    assert get_default_repo() is None


def test_torch_dataset_continuation_zero_epoch_is_source_inert(monkeypatch):
    """Zero epochs never prepare inputs, construct loss, bind optimizer or capture."""
    from tests.models.test_dataset_training_integration import _dataset_continuation_experiment
    exp = _dataset_continuation_experiment("torch", epochs=0)
    monkeypatch.setattr(type(exp.train_data), "prepare", lambda _: pytest.fail("zero work prepared input"))
    monkeypatch.setattr(exp.train_fn, "_make_loss", lambda *a: pytest.fail("zero work built loss"))
    monkeypatch.setattr(exp.train_fn, "_make_optimizer", lambda *a: pytest.fail("zero work bound optimizer"))
    assert exp.train_fn(exp) == []
    assert not exp.state.input_started and exp.state.dataset_state is None


def test_torch_dataset_continuation_compiled_batches_reuse_execution(monkeypatch):
    """A tiny real torch.compile path keeps placement and one compile across sections."""
    from tests.models.test_dataset_training_integration import _dataset_continuation_experiment
    from dryml.data import DatasetTraversal
    from dryml.models.utils import TrainingPreparation
    exp = _dataset_continuation_experiment("torch")
    compiles, captures, plans = [], [], []
    def compile_graph(graph, inputs):
        compiles.append(tuple(str(value.device) for value in inputs))
        return graph.forward
    monkeypatch.setattr(exp.model.obj, "forward", torch.compile(exp.model.obj.forward, backend=compile_graph))
    original_capture = DatasetTraversal.capture_state
    monkeypatch.setattr(DatasetTraversal, "capture_state",
                        lambda owner: captures.append(owner.position.sequence) or original_capture(owner))
    original_plan = TrainingPreparation.from_dataset
    monkeypatch.setattr(TrainingPreparation, "from_dataset", classmethod(
        lambda cls, *a, **k: plans.append(True) or original_plan(*a, **k)))
    original_evidence = Repo._state_graph_evidence
    evidence = []
    monkeypatch.setattr(Repo, "_state_graph_evidence", lambda *a, **k:
                        evidence.append(True) or original_evidence(*a, **k))
    monkeypatch.setattr(exp.model.obj, "state_dict", lambda *a, **k: pytest.fail("per-update model snapshot"))
    monkeypatch.setattr(exp.train_fn.optimizer.obj, "state_dict", lambda *a, **k: pytest.fail("per-update slot snapshot"))
    exp.train_fn(exp, callbacks=(lambda: captures == [] or pytest.fail("logging callback captured input"),))
    assert len(compiles) == len(plans) == len(evidence) == 1
    assert all(device == "cpu" for device in compiles[0])
    assert captures == [4]


def test_torch_invocation_telemetry_receives_host_logs_after_accounting(tmp_path):
    """Plain-loop observers see accepted positions and host scalar logs only."""

    from dryml.models.torch import Model, Optimizer, Training

    repo = Repo(stores=tmp_path)
    data = Batch(ArrayDataset((
        np.array([[0.0], [1.0]], dtype=np.float32),
        np.array([[0.0], [2.0]], dtype=np.float32),
    ), repo=repo), 1, repo=repo)
    model = Model(torch.nn.Linear, 1, 1, repo=repo)
    trainer = Training(
        optimizer=Optimizer(torch.optim.SGD, target=model, lr=0.01, repo=repo),
        loss_cls=torch.nn.MSELoss,
        epochs=1,
        verbose=0,
        repo=repo,
    )
    exp = Experiment(model, trainer, train_data=data, repo=repo)
    logs = []

    final = exp.train(
        callbacks=[lambda values: logs.append(dict(values))],
        managed=ManagedConfig(state_repo=repo),
    ).final_state_ref

    assert [values["event"] for values in logs] == [
        "train_batch_end", "train_batch_end", "epoch_end",
    ]
    assert [values["step"] for values in logs] == [1, 2, 2]
    assert [values["batch"] for values in logs[:2]] == [0, 1]
    assert all(type(values["loss"]) is float for values in logs)
    assert exp.train.status(state_repo=repo).final.graph_equal(final)


def test_torch_model_and_optimizer_state_ref_round_trip(tmp_path):
    from dryml.models.torch import Model, Optimizer, Training

    repo = Repo(stores=tmp_path)
    x = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32)
    y = np.array([[0.0], [2.0], [4.0], [6.0]], dtype=np.float32)
    ds = Batch(ArrayDataset((x, y), repo=repo), 2, repo=repo)
    model = Model(torch.nn.Linear, 1, 1, repo=repo)
    optimizer = Optimizer(
        torch.optim.SGD, target=model, lr=0.01, momentum=0.9, repo=repo
    )
    train_fn = Training(
        optimizer=optimizer,
        loss_cls=torch.nn.MSELoss,
        epochs=2,
        verbose=0,
        repo=repo,
    )
    exp = Experiment(model, train_fn, train_data=ds, repo=repo)
    exp.train(managed=ManagedConfig(state_repo=repo))
    expected_model = {
        key: value.detach().clone() for key, value in model.obj.state_dict().items()
    }
    expected_optimizer = optimizer.obj.state_dict()

    state = repo.save_object(exp, deep_capture=True)
    repo.close(flush=True)
    loaded = Repo(stores=tmp_path).load_state_ref(state, reuse_live="never")

    assert loaded.state.examples_seen == 8
    assert loaded.state.next_batch == 0
    torch.testing.assert_close(loaded.model.obj.state_dict(), expected_model)
    torch.testing.assert_close(
        loaded.train_fn.optimizer.obj.state_dict(), expected_optimizer
    )


def test_torch_sequential_accepts_explicit_factory_specs():
    from dryml.models.torch import Sequential

    x = np.zeros((4, 3), dtype=np.float32)
    ds = ArrayDataset(x)
    model = Sequential(layer_defs=[
        F("Linear", 3, 8),
        F("ReLU"),
        F("Linear", 8, 2),
    ])

    assert Map(ds, model).spec.backend.value == "torch"
    assert Map(ds, model).spec.shape == (2,)


def test_torch_sequential_rejects_shorthand_before_constructing_any_layer(monkeypatch):
    from dryml.models.torch import Sequential

    built = []

    def build(layer_def, **kwargs):
        built.append(layer_def)
        return torch.nn.ReLU()

    monkeypatch.setattr(F, "build", build)
    for layer_defs in (["ReLU"], [("Linear", 3, 2)], [["Linear", 3, 2]], [F("ReLU"), "ReLU"]):
        with pytest.raises(TypeError, match="explicit FactorySpec.*Use F"):
            Sequential(layer_defs=layer_defs)

    assert built == []


def test_torch_sequential_rejects_wrong_backend_layer_type():
    from dryml.models.torch import Sequential

    with pytest.raises(TypeError, match="FactorySpec built object"):
        Sequential(layer_defs=[F(object)])


def test_torch_sequential_factory_state_ref_round_trip(tmp_path):
    from dryml.models.torch import Sequential

    repo = Repo(stores=tmp_path)
    model = Sequential(layer_defs=(F("Linear", 1, 1),), repo=repo)
    value = torch.tensor([[2.0]], dtype=torch.float32)
    expected = model(value).detach().clone()

    state = repo.save_object(model, deep_capture=True)
    repo.close(flush=True)
    loaded = Repo(stores=tmp_path).load_state_ref(state, reuse_live="never")

    torch.testing.assert_close(loaded(value), expected)


def test_torch_inference_never_invokes_an_opaque_model_or_changes_mode():
    from dryml.models.torch import Model

    model = Model(EffectfulModule)
    model.obj.train(True)

    with pytest.raises(NotImplementedError, match="pass output_spec explicitly"):
        model.infer_output_spec(TensorSpec("float32", shape=(3,), backend="numpy"))

    assert model.obj.calls == 0
    assert model.obj.training is True


def test_torch_model_map_unbatched_tensor_uses_backend_batch_axis():
    from dryml.models.torch import Sequential

    x = np.zeros((2, 3, 4), dtype=np.float32)
    ds = ArrayDataset(x)
    model = Sequential(layer_defs=[
        F("Flatten"),
        F("Linear", 12, 2),
    ])
    model.prep_eval()
    mapped = Map(ds, model)

    out = list(mapped)

    assert mapped.spec.backend.value == "torch"
    assert mapped.spec.shape == (2,)
    assert [tuple(item.shape) for item in out] == [(2,), (2,)]


def test_torch_model_project_pipe_maps_unbatched_tensors_and_preserves_labels():
    from dryml.models.torch import Sequential

    x = np.zeros((2, 3, 4), dtype=np.float32)
    y = np.array([1, 0], dtype=np.int64)
    ds = ArrayDataset((x, y))
    model = Sequential(layer_defs=[
        F("Flatten"),
        F("Linear", 12, 2),
    ])
    model.prep_eval()
    mapped = Map(ds, Project(Pipe(Select(0), model), Select(1)))

    out = list(mapped)

    assert mapped.spec[0].backend.value == "torch"
    assert mapped.spec[0].shape == (2,)
    assert [tuple(latent.shape) for latent, _ in out] == [(2,), (2,)]
    assert [int(label) for _, label in out] == [1, 0]


def test_torch_argmax_pipeline_after_model_output():
    from dryml.models.torch import Sequential

    x = np.zeros((2, 3, 4), dtype=np.float32)
    y = np.array([1, 0], dtype=np.int64)
    ds = ArrayDataset((x, y))
    encoder = Sequential(layer_defs=[
        F("Flatten"),
        F("Linear", 12, 2),
    ])
    classifier = Sequential(layer_defs=[
        F("Linear", 2, 3),
    ])
    encoder.prep_eval()
    classifier.prep_eval()
    mapped = Map(ds, Project(Pipe(Select(0), encoder, classifier, ArgMax()), Select(1)))

    out = list(mapped)

    assert mapped.spec[0] == TensorSpec("int64", shape=(), backend="torch")
    assert [tuple(pred.shape) for pred, _ in out] == [(), ()]
    assert [int(label) for _, label in out] == [1, 0]


def test_torch_autoencoder_optimizer_targets_composite_model():
    from dryml.models.torch import Optimizer, Sequential, Training

    x = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    ds = Batch(ArrayDataset((x, x.copy())), 2)
    encoder = Sequential(
        layer_defs=(
            F("Linear", 3, 8),
            F("ReLU"),
            F("Linear", 8, 2),
        )
    )
    decoder = Sequential(
        layer_defs=(
            F("Linear", 2, 8),
            F("ReLU"),
            F("Linear", 8, 3),
        )
    )
    model = AutoEncoder(encoder=encoder, decoder=decoder)
    optimizer = Optimizer(torch.optim.SGD, target=model, lr=0.05)
    train_fn = Training(
        optimizer=optimizer,
        loss_cls=torch.nn.MSELoss,
        epochs=2,
        verbose=0,
    )
    exp = Experiment(model, train_fn, train_data=ds)

    expected_params = sum(1 for _ in encoder.trainable_parameters("torch")) + sum(
        1 for _ in decoder.trainable_parameters("torch")
    )
    actual_params = sum(len(group["params"]) for group in optimizer.obj.param_groups)
    losses = train_fn(exp)

    assert not hasattr(model, "trainable_parameters")
    assert actual_params == expected_params
    assert len(losses) == 4
    assert exp.state.phase is None


def test_torch_optimizer_targets_pipe_graph_without_pipe_trainable_parameters():
    from dryml.models.torch import Optimizer, Sequential

    repo = Repo()
    model = Sequential(layer_defs=(F("Linear", 3, 2),), repo=repo)
    pipe = Pipe(model, repo=repo)
    optimizer = Optimizer(torch.optim.SGD, target=pipe, lr=0.05, repo=repo)

    expected_params = sum(1 for _ in model.trainable_parameters("torch"))
    actual_params = sum(len(group["params"]) for group in optimizer.obj.param_groups)

    assert not hasattr(pipe, "trainable_parameters")
    assert actual_params == expected_params


def test_torch_training_restore_skips_completed_batch_and_keeps_exposure(tmp_path):
    from dryml.models.torch import Model, Optimizer, Training

    repo = Repo(stores=tmp_path)
    x = np.arange(4, dtype=np.float32).reshape(-1, 1)
    y = x * 2.0
    model = Model(torch.nn.Linear, 1, 1, repo=repo)
    exp = Experiment(
        model,
        Training(
            optimizer=Optimizer(torch.optim.SGD, target=model, lr=0.01, repo=repo),
            loss_cls=torch.nn.MSELoss,
            epochs=1,
            verbose=0,
            repo=repo,
        ),
        train_data=Batch(ArrayDataset((x, y), repo=repo), 2, repo=repo),
        repo=repo,
    )

    def pause():
        exp.state._input_provider.capture()
        raise RuntimeError("pause")

    with pytest.raises(RuntimeError, match="pause"):
        exp.train_fn(exp, callbacks=(pause,))
    checkpoint = repo.save_object(exp, deep_capture=True)
    restored = Repo(stores=tmp_path).load_state_ref(checkpoint, reuse_live="never")

    restored.train_fn(restored)

    assert restored.state.step == 2
    assert restored.state.examples_seen == 4
    assert restored.state.epoch == 1
    assert restored.state.next_batch == 0


def _torch_accounting_experiment(*, repo=None, count=64, batch_size=1, lr=0.01):
    from dryml.models.torch import Model, Optimizer, Training

    torch.manual_seed(7104)
    x = np.arange(count, dtype=np.float32).reshape(-1, 1) / 10.0
    y = x * 2.0
    model = Model(torch.nn.Linear, 1, 1, repo=repo)
    return Experiment(
        model,
        Training(
            optimizer=Optimizer(torch.optim.SGD, target=model, lr=lr, repo=repo),
            loss_cls=torch.nn.MSELoss,
            epochs=1,
            verbose=0,
            repo=repo,
        ),
        train_data=Batch(ArrayDataset((x, y), repo=repo), batch_size, repo=repo),
        repo=repo,
    )


def test_torch_training_retains_raw_selection_and_signature_per_invocation(monkeypatch):
    from dryml.core.backend import Backend
    from dryml.models.torch import Model
    from dryml.methods.implementation import SelectedDescriptorAdapter
    from dryml.core import signatures

    exp = _torch_accounting_experiment(count=3, batch_size=1)
    graph = exp.model.method_graph()
    eager = exp.model._select(Backend.torch, None)
    canonical = exp.model.find_implementation(backend="torch")
    assert canonical.name == eager.name == "raw_call"
    assert canonical.target is eager.target
    assert canonical.conversion_edge is eager.conversion_edge is None
    catalogs, compiles, deliveries = [], [], []
    original_catalog = Model.implementations
    original_compile = signatures.compile_signature
    original_prepare = SelectedDescriptorAdapter.prepare
    original_return = SelectedDescriptorAdapter.invoke_prepared

    def catalog(owner):
        catalogs.append(owner)
        return original_catalog(owner)

    def compile(target):
        if getattr(target, "__name__", None) == "raw_call":
            compiles.append(target)
        return original_compile(target)

    def prepare(adapter, args, kwargs):
        if adapter.name == "raw_call":
            deliveries.append("args")
        return original_prepare(adapter, args, kwargs)

    def invoke(adapter, args, kwargs, **controls):
        result = original_return(adapter, args, kwargs, **controls)
        if adapter.name == "raw_call":
            deliveries.append("return")
        return result

    monkeypatch.setattr(Model, "implementations", catalog)
    monkeypatch.setattr(signatures, "compile_signature", compile)
    monkeypatch.setattr(SelectedDescriptorAdapter, "prepare", prepare)
    monkeypatch.setattr(SelectedDescriptorAdapter, "invoke_prepared", invoke)
    observed = []
    for invocation in range(2):
        losses = exp.train_fn(exp, callbacks=(lambda: observed.append(exp.state.step),))
        assert len(losses) == 3
        # Canonical find_implementation reads compatible candidates then selects.
        assert len(catalogs) == 2 * (invocation + 1)
        assert len(compiles) == invocation + 1
        assert exp.model.call_mode == "eager" and exp.model.cached_signature is None
        assert exp.model.method_graph().nodes == graph.nodes
        assert exp.model.method_graph().conversion_edges == ()
    assert deliveries == ["args", "return"] * 6
    assert observed == list(range(1, 7))
    assert exp.state.examples_seen == 6 and not exp.model.obj.training


@pytest.mark.parametrize("change", ["learning", "prepared", "default"])
@pytest.mark.parametrize("when", ["initial", "callback"])
def test_torch_retained_model_call_honors_callback_mode_changes(monkeypatch, change, when):
    from dryml.methods import Method

    exp = _torch_accounting_experiment(count=3, batch_size=1)
    modes = []
    original = Method._alternative_call

    def gateway(receiver, args, kwargs, **controls):
        if receiver is exp.model:
            modes.append((receiver.call_mode, receiver.default_batched))
        return original(receiver, args, kwargs, **controls)

    monkeypatch.setattr(Method, "_alternative_call", staticmethod(gateway))

    def change_mode():
        if change == "learning":
            exp.model.learn()
        elif change == "prepared":
            exp.model.learn(TensorSpec("float32", shape=(1,), batch=1, backend="torch"))
        else:
            exp.model.default_batched = True

    def callback():
        if when == "callback" and exp.state.step == 1:
            change_mode()

    if when == "initial":
        change_mode()
    exp.train_fn(exp, callbacks=(callback,))
    calls = 3 if when == "initial" else 2
    expected = ([("learning", None)] + [("cached", None)] * (calls - 1) if change == "learning" else
                [("cached", None)] * calls if change == "prepared" else [("eager", True)] * calls)
    assert modes == expected
    assert exp.state.step == exp.state.examples_seen == 3


def test_torch_retained_call_reselects_after_return_to_default_eager(monkeypatch):
    from dryml.models.torch import Model

    exp = _torch_accounting_experiment(count=3, batch_size=1)
    selections = []
    original = Model.find_implementation

    def select(owner, *args, **kwargs):
        selections.append((owner.call_mode, owner.default_batched, kwargs))
        return original(owner, *args, **kwargs)

    monkeypatch.setattr(Model, "find_implementation", select)

    def callback():
        exp.model.default_batched = True if exp.state.step == 1 else None

    exp.train_fn(exp, callbacks=(callback,))
    assert selections == [("eager", None, {"backend": "torch"})] * 2
    assert exp.state.step == 3


def test_torch_custom_runtime_selection_stays_dynamic():
    from dryml.models.torch import Optimizer, Training

    model = DynamicSelectionTorchModel(torch.nn.Linear, 1, 1)
    model.selection_shapes = []
    data = Batch(ArrayDataset((np.zeros((3, 1), dtype=np.float32), np.zeros((3, 1), dtype=np.float32))), 2)
    trainer = Training(optimizer=Optimizer(torch.optim.SGD, target=model, lr=0.0),
                       loss_cls=torch.nn.MSELoss, epochs=1, verbose=0)
    exp = Experiment(model, trainer, train_data=data)
    trainer(exp)
    assert model.selection_shapes == [(2, 1), (1, 1)]
    assert exp.state.step == 2 and exp.state.examples_seen == 3


def test_torch_retained_raw_training_matches_native_sgd(monkeypatch):
    from dryml.models.torch import base as torchbase

    monkeypatch.setattr(torchbase, "_resolve_device", lambda torch: torch.device("cpu"))
    exp = _torch_accounting_experiment(count=3, batch_size=1)
    native = torch.nn.Linear(1, 1)
    native.load_state_dict(exp.model.obj.state_dict())
    optimizer = torch.optim.SGD(native.parameters(), lr=0.01)
    expected = []
    for value in torch.arange(3, dtype=torch.float32).reshape(-1, 1, 1) / 10.0:
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(native(value), value * 2.0)
        loss.backward()
        optimizer.step()
        expected.append(loss.item())

    actual = exp.train_fn(exp)
    assert actual == pytest.approx(expected)
    torch.testing.assert_close(exp.model.obj.state_dict(), native.state_dict())
    assert all(parameter.grad is not None for parameter in exp.model.obj.parameters())


def test_torch_retained_call_keeps_native_lease_and_invalidates_forward_failure(monkeypatch):
    from dryml.core.repo import RepoSaveError
    from dryml.models.torch import base as torchbase

    monkeypatch.setattr(torchbase, "_resolve_device", lambda torch: torch.device("cpu"))
    exp = _torch_accounting_experiment(count=3, batch_size=1)
    repo = Repo()
    original = exp.model.obj.forward
    calls = []

    def forward(value):
        assert value.device.type == "cpu" and exp.model.obj.training
        with pytest.raises(RepoSaveError, match="reserved"):
            repo.reserve_state_graph(exp)
        calls.append(exp.state.step)
        if len(calls) == 2:
            raise RuntimeError("native forward failed")
        return original(value)

    monkeypatch.setattr(exp.model.obj, "forward", forward)
    with pytest.raises(RuntimeError, match="native forward failed"):
        exp.train_fn(exp)
    assert calls == [0, 1]
    assert exp.state.step == exp.state.input_sequence == exp.state.examples_seen == 1
    assert exp.model._restore_failed and exp._restore_failed
    assert exp.state._input_provider is None and not exp.model.obj.training


def test_torch_interrupt_at_step_32_resumes_exact_remaining_epoch(tmp_path):
    repo = Repo(stores=tmp_path)
    interrupted = _torch_accounting_experiment(repo=repo)
    seen = []

    def interrupt_at_32():
        seen.append((interrupted.state.step, interrupted.state.epoch, interrupted.state.next_batch))
        if interrupted.state.step == 32:
            interrupted.state._input_provider.capture()
            raise RuntimeError("pause at retained step 32")

    with pytest.raises(RuntimeError, match="step 32"):
        interrupted.train_fn(interrupted, callbacks=(interrupt_at_32,))
    checkpoint = repo.save_object(interrupted, deep_capture=True)
    resumed = Repo(stores=tmp_path).load_state_ref(checkpoint, reuse_live="never")
    remaining_losses = resumed.train_fn(resumed)

    baseline = _torch_accounting_experiment()
    baseline_losses = baseline.train_fn(baseline)

    assert seen == [(step, 0, step) for step in range(1, 33)]
    assert len(remaining_losses) == 32
    assert len(baseline_losses) == 64
    assert resumed.state.step == baseline.state.step == 64
    assert resumed.state.examples_seen == baseline.state.examples_seen == 64
    assert resumed.state.epoch == baseline.state.epoch == 1
    assert resumed.state.next_batch == baseline.state.next_batch == 0
    assert resumed.state.loss_denominator == baseline.state.loss_denominator == 64
    torch.testing.assert_close(resumed.model.obj.state_dict(), baseline.model.obj.state_dict())
    torch.testing.assert_close(
        resumed.train_fn.optimizer.obj.state_dict(), baseline.train_fn.optimizer.obj.state_dict()
    )


def test_torch_accepts_a_legacy_exhausted_saved_epoch_without_empty_data_error():
    exp = _torch_accounting_experiment(count=2, batch_size=1)
    exp.state.next_batch = 2
    exp.state.target_epoch = 1

    losses = exp.train_fn(exp)

    assert losses == []
    assert exp.state.epoch == 1
    assert exp.state.next_batch == 0
    assert exp.state.target_epoch is None


def test_torch_weighted_loss_uses_actual_short_final_batch_and_normalizes_before_callback():
    from dryml.models.torch import Model, Optimizer, Training

    x = np.zeros((81, 1), dtype=np.float32)
    y = np.concatenate((np.ones((64, 1), dtype=np.float32), np.full((17, 1), 3.0, dtype=np.float32)))
    model = Model(torch.nn.Linear, 1, 1)
    with torch.no_grad():
        model.obj.weight.zero_()
        model.obj.bias.zero_()
    exp = Experiment(
        model,
        Training(
            optimizer=Optimizer(torch.optim.SGD, target=model, lr=0.0),
            loss_cls=torch.nn.MSELoss,
            epochs=1,
            verbose=0,
        ),
        train_data=Batch(ArrayDataset((x, y)), 64),
    )
    observed = []

    exp.train_fn(exp, callbacks=(lambda: observed.append((exp.state.epoch, exp.state.next_batch)),))

    assert exp.state.examples_seen == 81
    assert exp.state.loss_denominator == 81
    assert exp.state.loss_numerator / exp.state.loss_denominator == pytest.approx((64 + 17 * 9) / 81)
    assert observed == [(0, 1), (1, 0)]


def test_torch_callback_and_loss_preflight_leave_training_objects_untouched():
    from dryml.models.torch import Model, Optimizer, Training

    model = Model(torch.nn.Linear, 1, 1)
    model.obj.eval()
    optimizer = Optimizer(torch.optim.SGD, target=model, lr=0.01)
    exp = Experiment(
        model,
        Training(optimizer=optimizer, loss_cls=torch.nn.MSELoss, epochs=1, verbose=0),
        train_data=Batch(ArrayDataset((np.zeros((1, 1), dtype=np.float32), np.zeros((1, 1), dtype=np.float32))), 1),
    )

    with pytest.raises(TypeError, match="callbacks"):
        exp.train_fn(exp, callbacks=(lambda: None, object()))
    assert model.obj.training is False
    assert exp.state.step == exp.state.examples_seen == 0
    assert not optimizer.obj.state

    rejecting = Training(
        optimizer=optimizer,
        loss_cls=torch.nn.MSELoss,
        loss_kwargs={"reduction": "sum"},
        epochs=1,
        verbose=0,
    )
    with pytest.raises(ValueError, match="reduction='mean'"):
        rejecting(exp)
    assert model.obj.training is False
    assert exp.state.step == exp.state.examples_seen == 0
    assert not optimizer.obj.state


def test_torch_training_prepares_cross_backend_data_before_model_invocation(monkeypatch):
    from dryml.models.torch import Model, Optimizer, Training
    from dryml.models.utils import TrainingPreparation

    events = []
    from dryml.data import Dataset
    original_dataset_prepare = Dataset.prepare
    original_from_specs = TrainingPreparation.from_specs

    def plan_dataset(self):
        events.append("dataset-plan")
        return original_dataset_prepare(self)

    def plan_handoff(cls, *args, **kwargs):
        assert events[-1] == "dataset-plan"
        events.append("handoff-plan")
        return original_from_specs(*args, **kwargs)

    monkeypatch.setattr(Dataset, "prepare", plan_dataset)
    monkeypatch.setattr(TrainingPreparation, "from_specs", classmethod(plan_handoff))
    original_prepare = TrainingPreparation.prepare

    def prepared(self, *args, **kwargs):
        events.append("prepare")
        return original_prepare(self, *args, **kwargs)

    monkeypatch.setattr(TrainingPreparation, "prepare", prepared)
    model = Model(torch.nn.Linear, 1, 1)
    original_forward = model.obj.forward

    def record_forward(value):
        events.append("model")
        return original_forward(value)

    monkeypatch.setattr(model.obj, "forward", record_forward)
    exp = Experiment(
        model,
        Training(
            optimizer=Optimizer(torch.optim.SGD, target=model, lr=0.0),
            loss_cls=torch.nn.MSELoss,
            epochs=1,
            verbose=0,
        ),
        train_data=Batch(ArrayDataset((np.zeros((1, 1), dtype=np.float32), np.zeros((1, 1), dtype=np.float32))), 1),
    )

    exp.train_fn(exp)

    assert events[:4] == ["dataset-plan", "handoff-plan", "prepare", "model"]


def test_torch_training_prepares_tensorflow_data_through_its_retained_method_edge():
    """TensorFlow batches reach the real Torch loop through TrainingPreparation."""
    pytest.importorskip("tensorflow")
    import dryml.tf  # noqa: F401 - activate the explicit TensorFlow adapter
    from dryml.core import TensorSpec
    from dryml.core.cardinality import Cardinality
    from dryml.data import GeneratorDataset
    from dryml.models.torch import Model, Optimizer, Training

    model = Model(torch.nn.Linear, 1, 1)
    trainer = Training(
        optimizer=Optimizer(torch.optim.SGD, target=model, lr=0.0),
        loss_cls=torch.nn.MSELoss, epochs=1, verbose=0,
    )
    exp = Experiment(
        model, trainer,
        train_data=Batch(GeneratorDataset(
            _tiny_tensorflow_pairs, cardinality=Cardinality.finite(2),
            spec=(TensorSpec("float32", shape=(1,), backend="tf"), TensorSpec("float32", shape=(1,), backend="tf")),
        ), 1),
    )

    trainer(exp)

    assert [edge.adapter for edge in trainer.method_graph().conversion_edges] == ["tf_to_torch", "tf_to_torch"]
    assert all(parameter.grad is not None for parameter in model.obj.parameters())


def test_torch_final_callback_resume_runs_one_validation_postlude_without_an_update(monkeypatch):
    from dryml.models.torch import Model, Optimizer, Training
    import dryml.models.torch.base as torch_base

    postludes = []

    class Progress:
        def __init__(self, **kwargs):
            del kwargs

        def epoch_start(self, *args, **kwargs):
            pass

        def update(self, *args, **kwargs):
            del args, kwargs

        def epoch_end(self, *args, **kwargs):
            postludes.append("progress")

        def close(self):
            pass

    monkeypatch.setattr(torch_base, "TrainingProgress", Progress)
    model = Model(torch.nn.Linear, 1, 1)
    trainer = Training(
        optimizer=Optimizer(torch.optim.SGD, target=model, lr=0.0),
        loss_cls=torch.nn.MSELoss, epochs=1, verbose=0,
    )
    data = Batch(ArrayDataset((np.zeros((2, 1), dtype=np.float32), np.zeros((2, 1), dtype=np.float32))), 1)
    exp = Experiment(model, trainer, train_data=data, val_data=data)
    evaluations = []
    monkeypatch.setattr(trainer, "_evaluate", lambda *args, **kwargs: evaluations.append("validation") or {})

    def interrupt_final_callback():
        if exp.state.step == 2:
            assert (exp.state.epoch, exp.state.next_batch) == (1, 0)
            exp.state._input_provider.capture()
            raise RuntimeError("final callback")

    with pytest.raises(RuntimeError, match="final callback"):
        trainer(exp, callbacks=(interrupt_final_callback,))

    assert exp.state.pending_epoch_postlude == 0
    assert exp.state.step == 2
    trainer(exp)
    assert exp.state.target_epoch is None
    assert exp.state.pending_epoch_postlude is None
    assert exp.state.step == 2
    assert evaluations == ["validation"]
    assert postludes == ["progress"]

    trainer(exp)
    assert exp.state.step == 4


def test_torch_training_plans_cross_backend_handoffs_once(monkeypatch):
    from dryml.models.torch import Model, Optimizer, Training
    import dryml.methods.conversion as conversion

    planned = []
    original_make_edge = conversion.make_edge

    def record_edge(*args, **kwargs):
        planned.append(args[0])
        return original_make_edge(*args, **kwargs)

    monkeypatch.setattr(conversion, "make_edge", record_edge)
    model = Model(torch.nn.Linear, 1, 1)
    trainer = Training(
        optimizer=Optimizer(torch.optim.SGD, target=model, lr=0.0),
        loss_cls=torch.nn.MSELoss, epochs=1, verbose=0,
    )
    exp = Experiment(
        model, trainer,
        train_data=Batch(ArrayDataset((np.zeros((3, 1), dtype=np.float32), np.zeros((3, 1), dtype=np.float32))), 1),
    )

    trainer(exp)

    assert len(planned) == 2
    assert len(trainer.training_preparation.conversion_edges) == 2
    assert all(edge is not None for edge in trainer.training_preparation.conversion_edges)
    assert trainer.training_preparation.consumer_specs[0].backend.value == "torch"
    assert trainer.method_graph().conversion_edges == trainer.training_preparation.conversion_edges


def test_torch_unknown_stream_retains_validation_metrics_across_progress_retry(monkeypatch):
    from dryml.models.torch import Model, Optimizer, Training
    import dryml.models.torch.base as torch_base

    class UnknownArrayDataset(ArrayDataset):
        def __len__(self):
            raise NotImplementedError

    class Progress:
        attempts = 0
        received = []

        def __init__(self, **kwargs):
            del kwargs

        def epoch_start(self, *args, **kwargs):
            pass

        def update(self, *args, **kwargs):
            del args, kwargs

        def epoch_end(self, *args, **kwargs):
            type(self).attempts += 1
            type(self).received.append(kwargs["metrics"])
            if type(self).attempts == 1:
                raise RuntimeError("progress postlude")

        def close(self):
            pass

    monkeypatch.setattr(torch_base, "TrainingProgress", Progress)
    model = Model(torch.nn.Linear, 1, 1)
    trainer = Training(
        optimizer=Optimizer(torch.optim.SGD, target=model, lr=0.0),
        loss_cls=torch.nn.MSELoss, epochs=1, verbose=0,
    )
    data = Batch(UnknownArrayDataset((np.zeros((2, 1), dtype=np.float32), np.zeros((2, 1), dtype=np.float32))), 1)
    exp = Experiment(model, trainer, train_data=data, val_data=data)
    evaluations = []
    monkeypatch.setattr(trainer, "_evaluate", lambda *args, **kwargs: evaluations.append("validation") or {"loss": 3.0})

    with pytest.raises(RuntimeError, match="progress postlude"):
        trainer(exp)
    assert evaluations == ["validation"]
    retained_metrics = exp.state.pending_epoch_metrics
    assert retained_metrics is not None
    assert retained_metrics["val_loss"] == 3.0

    trainer(exp)
    assert evaluations == ["validation"]
    assert Progress.received == [retained_metrics, retained_metrics]


def test_torch_validation_loss_weights_a_short_final_batch_by_examples(monkeypatch):
    """Validation loss remains an example mean for uneven authored batches."""
    from dryml.models.torch import Model, Optimizer, Training
    import dryml.models.torch.base as torch_base

    class Progress:
        received = []

        def __init__(self, **kwargs):
            del kwargs

        def epoch_start(self, *args, **kwargs):
            pass

        def update(self, *args, **kwargs):
            del args, kwargs

        def epoch_end(self, *args, **kwargs):
            del args
            type(self).received.append(kwargs["metrics"])

        def close(self):
            pass

    monkeypatch.setattr(torch_base, "TrainingProgress", Progress)
    model = Model(torch.nn.Linear, 1, 1, bias=False)
    trainer = Training(
        optimizer=Optimizer(torch.optim.SGD, target=model, lr=0.0),
        loss_cls=torch.nn.MSELoss, epochs=1, verbose=0,
    )
    train_data = Batch(ArrayDataset((
        np.zeros((1, 1), dtype=np.float32), np.zeros((1, 1), dtype=np.float32),
    )), 1)
    val_data = Batch(ArrayDataset((
        np.zeros((3, 1), dtype=np.float32),
        np.asarray([[0.0], [0.0], [3.0]], dtype=np.float32),
    )), 2)

    trainer(Experiment(model, trainer, train_data=train_data, val_data=val_data))

    assert Progress.received[0]["val_loss"] == pytest.approx(3.0)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"monitor": ""}, ValueError),
        ({"monitor": "accuracy"}, ValueError),
        ({"patience": True}, TypeError),
        ({"patience": -1}, ValueError),
        ({"mode": "auto"}, ValueError),
        ({"min_delta": -1.0}, ValueError),
        ({"min_delta": float("nan")}, ValueError),
    ],
)
def test_torch_early_stopping_rejects_invalid_configuration(kwargs, error):
    from dryml.models.torch import EarlyStoppingTraining, Model, Optimizer

    model = Model(torch.nn.Linear, 1, 1)
    optimizer = Optimizer(torch.optim.SGD, target=model, lr=0.0)
    with pytest.raises(error):
        EarlyStoppingTraining(
            optimizer=optimizer,
            loss_cls=torch.nn.MSELoss,
            epochs=3,
            verbose=0,
            **kwargs,
        )


def test_torch_early_stopping_accepts_shortened_target_and_retains_decision():
    from dryml.models.torch import EarlyStoppingTraining, Model, Optimizer

    data = Batch(ArrayDataset((
        np.zeros((2, 1), dtype=np.float32),
        np.ones((2, 1), dtype=np.float32),
    )), 1)
    model = Model(torch.nn.Linear, 1, 1)
    trainer = EarlyStoppingTraining(
        optimizer=Optimizer(torch.optim.SGD, target=model, lr=0.0),
        loss_cls=torch.nn.MSELoss,
        epochs=5,
        monitor="loss",
        patience=0,
        mode="min",
        min_delta=0.0,
        restore_best_weights=False,
        verbose=0,
    )
    exp = Experiment(model, trainer, train_data=data)

    trainer(exp)

    assert exp.state.epoch == 2
    assert exp.state.target_epoch is None
    assert trainer.early_stopping.best_epoch == 0
    assert trainer.early_stopping.wait == 1
    assert trainer.early_stopping.accepted_target == 2


def test_torch_early_stopping_reports_stop_then_closes_telemetry(tmp_path):
    """Saved stop behavior remains separate from invocation observer cleanup."""

    from dryml.models.torch import EarlyStoppingTraining, Model, Optimizer

    repo = Repo(stores=tmp_path)
    data = Batch(ArrayDataset((
        np.zeros((2, 1), dtype=np.float32),
        np.ones((2, 1), dtype=np.float32),
    ), repo=repo), 1, repo=repo)
    model = Model(torch.nn.Linear, 1, 1, repo=repo)
    trainer = EarlyStoppingTraining(
        optimizer=Optimizer(torch.optim.SGD, target=model, lr=0.0, repo=repo),
        loss_cls=torch.nn.MSELoss,
        epochs=5,
        monitor="loss",
        patience=0,
        restore_best_weights=False,
        verbose=0,
        repo=repo,
    )
    exp = Experiment(model, trainer, train_data=data, repo=repo)
    events = []

    class Observer:
        def __call__(self, logs):
            events.append(dict(logs))

        def close(self):
            events.append("closed")

    exp.train(
        callbacks=[Observer()],
        managed=ManagedConfig(state_repo=repo),
    )

    epoch_events = [
        event for event in events
        if isinstance(event, dict) and event["event"] == "epoch_end"
    ]
    assert [event["stopped"] for event in epoch_events] == [False, True]
    assert events[-1] == "closed"
    assert trainer.early_stopping.accepted_target == 2


@pytest.mark.parametrize("checkpoint_requested", [True, False])
def test_torch_strict_stop_telemetry_resumes_without_extra_updates(tmp_path, checkpoint_requested):
    """A stopped observer failure permits recovery only with a requested current record."""

    from dryml.core.repo import RepoSaveError
    from dryml.models.torch import EarlyStoppingTraining, Model, Optimizer

    repo = Repo(DirStore(tmp_path / "state"))
    failed_control = DirStore(tmp_path / "failed-control")
    resume_control = DirStore(tmp_path / "resume-control")
    data = Batch(ArrayDataset((
        np.zeros((2, 1), dtype=np.float32),
        np.ones((2, 1), dtype=np.float32),
    ), repo=repo), 1, repo=repo)
    model = Model(torch.nn.Linear, 1, 1, repo=repo)
    optimizer = Optimizer(torch.optim.Adam, target=model, lr=0.0, repo=repo)
    trainer = EarlyStoppingTraining(
        optimizer=optimizer,
        loss_cls=torch.nn.MSELoss,
        epochs=5,
        monitor="loss",
        patience=0,
        restore_best_weights=True,
        verbose=0,
        repo=repo,
    )
    exp = Experiment(model, trainer, train_data=data, repo=repo)

    def fail_stopped_epoch(logs):
        if logs["event"] == "epoch_end" and logs["stopped"]:
            if checkpoint_requested:
                repo.save(exp, deep_capture=True)
            raise RuntimeError("strict stopped epoch")

    with pytest.raises(RuntimeError, match="strict stopped epoch"):
        exp.train(
            callbacks=[fail_stopped_epoch],
            observer_strict=True,
            managed=ManagedConfig(
                state_repo=repo, control_store=failed_control,
            ),
        )

    assert (exp.state.epoch, exp.state.step, exp.state.target_epoch) == (2, 4, 5)
    assert exp.state.pending_epoch_postlude is None
    assert trainer.early_stopping.accepted_target == 2
    assert trainer.early_stopping.restored is True
    stopped_model = {
        name: value.detach().clone() for name, value in model.obj.state_dict().items()
    }
    stopped_optimizer_steps = [
        int(state["step"].item()) for state in optimizer.obj.state.values()
    ]
    assert exp.state._input_provider is None
    assert exp.state.input_started and exp.state.input_recovery == "exact"
    if not checkpoint_requested:
        assert exp.state.dataset_state is None
        with pytest.raises(RepoSaveError) as failure:
            repo.save(exp, deep_capture=True)
        assert isinstance(failure.value.__cause__, ValueError)
        assert "current matching record" in str(failure.value.__cause__)
        with pytest.raises(ValueError, match="current matching record"):
            trainer(exp)
        assert (exp.state.epoch, exp.state.step, exp.state.target_epoch) == (2, 4, 5)
        assert exp.state.dataset_state is None
        torch.testing.assert_close(model.obj.state_dict(), stopped_model)
        assert [
            int(state["step"].item()) for state in optimizer.obj.state.values()
        ] == stopped_optimizer_steps
        return

    assert exp.state.dataset_state.position == exp.state.input_position
    checkpoint = repo.save(exp, deep_capture=True)
    resumed = repo.load_state_ref(checkpoint, reuse_live="never")

    final = resumed.train(managed=ManagedConfig(
        state_repo=repo, control_store=resume_control,
    )).final_state_ref
    status = resumed.train.status(
        state_repo=repo, control_store=resume_control,
    )

    assert final.graph_equal(status.final)
    assert final.graph_equal(resumed.last_state_ref)
    assert (resumed.state.epoch, resumed.state.step, resumed.state.target_epoch) == (2, 4, None)
    torch.testing.assert_close(resumed.model.obj.state_dict(), stopped_model)
    assert [
        int(state["step"].item())
        for state in resumed.train_fn.optimizer.obj.state.values()
    ] == stopped_optimizer_steps


def test_torch_early_stopping_completes_full_target_before_patience():
    from dryml.models.torch import EarlyStoppingTraining, Model, Optimizer

    data = Batch(ArrayDataset((
        np.zeros((2, 1), dtype=np.float32),
        np.ones((2, 1), dtype=np.float32),
    )), 1)
    model = Model(torch.nn.Linear, 1, 1)
    trainer = EarlyStoppingTraining(
        optimizer=Optimizer(torch.optim.SGD, target=model, lr=0.0),
        loss_cls=torch.nn.MSELoss,
        epochs=2,
        monitor="loss",
        patience=2,
        restore_best_weights=False,
        verbose=0,
    )
    exp = Experiment(model, trainer, train_data=data)

    trainer(exp)

    assert exp.state.epoch == 2
    assert exp.state.target_epoch is None
    assert trainer.early_stopping.accepted_target is None


@pytest.mark.parametrize(
    ("validation_metrics", "match"),
    [({}, "missing"), ({"loss": float("nan")}, "finite")],
)
def test_torch_early_stopping_rejects_missing_or_nonfinite_monitor(
    monkeypatch, validation_metrics, match,
):
    from dryml.models.torch import EarlyStoppingTraining, Model, Optimizer

    data = Batch(ArrayDataset((
        np.zeros((1, 1), dtype=np.float32),
        np.ones((1, 1), dtype=np.float32),
    )), 1)
    model = Model(torch.nn.Linear, 1, 1)
    trainer = EarlyStoppingTraining(
        optimizer=Optimizer(torch.optim.SGD, target=model, lr=0.0),
        loss_cls=torch.nn.MSELoss,
        epochs=2,
        monitor="val_loss",
        patience=0,
        verbose=0,
    )
    exp = Experiment(model, trainer, train_data=data, val_data=data)
    monkeypatch.setattr(trainer, "_evaluate", lambda *args, **kwargs: validation_metrics)

    with pytest.raises(ValueError, match=match):
        trainer(exp)

    assert exp.state.step == 1
    assert exp.state.target_epoch == 2


def test_torch_early_stopping_restores_only_best_model_state(monkeypatch):
    from dryml.models.torch import EarlyStoppingTraining, Model, Optimizer

    data = Batch(ArrayDataset((
        np.ones((2, 1), dtype=np.float32),
        np.zeros((2, 1), dtype=np.float32),
    )), 2)
    model = Model(torch.nn.Linear, 1, 1)
    optimizer = Optimizer(torch.optim.Adam, target=model, lr=0.1)
    trainer = EarlyStoppingTraining(
        optimizer=optimizer,
        loss_cls=torch.nn.MSELoss,
        epochs=5,
        monitor="val_loss",
        patience=0,
        restore_best_weights=True,
        verbose=0,
    )
    exp = Experiment(model, trainer, train_data=data, val_data=data)
    validation = iter((1.0, 2.0))
    monkeypatch.setattr(
        trainer,
        "_evaluate",
        lambda *args, **kwargs: {"loss": next(validation)},
    )
    observed = {}
    original = trainer._finish_training_behavior_epoch

    def finish(exp, epoch, metrics):
        observed[epoch] = {
            name: value.detach().clone() for name, value in model.obj.state_dict().items()
        }
        return original(exp, epoch, metrics)

    monkeypatch.setattr(trainer, "_finish_training_behavior_epoch", finish)

    trainer(exp)

    torch.testing.assert_close(model.obj.state_dict(), observed[0])
    assert exp.state.epoch == 2
    assert next(iter(optimizer.obj.state.values()))["step"].item() == 2
    assert trainer.early_stopping.restored is True


def test_torch_early_stopping_postlude_resume_retains_one_decision(monkeypatch, tmp_path):
    from dryml.models.torch import EarlyStoppingTraining, Model, Optimizer
    import dryml.models.torch.base as torch_base

    class Progress:
        attempts = 0

        def __init__(self, **kwargs):
            del kwargs

        def epoch_start(self, *args, **kwargs):
            pass

        def update(self, *args, **kwargs):
            del args, kwargs

        def epoch_end(self, *args, **kwargs):
            del args, kwargs
            type(self).attempts += 1
            if type(self).attempts == 2:
                exp.state._input_provider.capture()
                raise RuntimeError("progress postlude")

        def close(self):
            pass

    monkeypatch.setattr(torch_base, "TrainingProgress", Progress)
    data = Batch(ArrayDataset((
        np.zeros((2, 1), dtype=np.float32),
        np.ones((2, 1), dtype=np.float32),
    )), 1)
    model = Model(torch.nn.Linear, 1, 1)
    trainer = EarlyStoppingTraining(
        optimizer=Optimizer(torch.optim.SGD, target=model, lr=0.0),
        loss_cls=torch.nn.MSELoss,
        epochs=5,
        monitor="loss",
        patience=0,
        restore_best_weights=True,
        verbose=0,
    )
    exp = Experiment(model, trainer, train_data=data)

    with pytest.raises(RuntimeError, match="progress postlude"):
        trainer(exp)
    assert trainer.early_stopping.wait == 1
    assert exp.state.pending_epoch_postlude == 1

    repo = Repo(stores=tmp_path)
    checkpoint = repo.save_object(exp, deep_capture=True)
    resumed = repo.load_state_ref(checkpoint, reuse_live="never")
    resumed.train_fn(resumed)

    assert resumed.train_fn.early_stopping.wait == 1
    assert resumed.state.target_epoch is None


def test_torch_managed_early_stopping_returns_exact_terminal_state(tmp_path):
    """Managed completion associates the shortened mixed-point graph itself."""

    from dryml.models.torch import EarlyStoppingTraining, Model, Optimizer

    repo = Repo(stores=tmp_path)
    data = Batch(ArrayDataset((
        np.zeros((2, 1), dtype=np.float32),
        np.ones((2, 1), dtype=np.float32),
    )), 1)
    model = Model(torch.nn.Linear, 1, 1)
    trainer = EarlyStoppingTraining(
        optimizer=Optimizer(torch.optim.SGD, target=model, lr=0.0),
        loss_cls=torch.nn.MSELoss,
        epochs=5,
        monitor="loss",
        patience=0,
        restore_best_weights=True,
        verbose=0,
    )
    exp = Experiment(model, trainer, train_data=data)

    final = exp.train(managed=ManagedConfig(state_repo=repo)).final_state_ref
    status = exp.train.status(state_repo=repo)
    restored = repo.load_state_ref(final, reuse_live="never")

    assert final.graph_equal(status.final)
    assert final.graph_equal(exp.last_state_ref)
    assert (restored.state.epoch, restored.state.step, restored.state.target_epoch) == (2, 4, None)
    assert restored.train_fn.early_stopping.accepted_target == 2
    assert restored.train_fn.early_stopping.restored is True
