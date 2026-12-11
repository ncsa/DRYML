"""Deterministic progress lifecycle tests, including tiny CPU Torch epochs."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from dryml.data import ArrayDataset, Batch, Epoch
from dryml.models.progress import TrainingProgress


class UnknownArrayDataset(ArrayDataset):
    """Array-backed fixture withholding its declared yield count."""

    def __len__(self):
        raise NotImplementedError


@pytest.fixture
def bars(monkeypatch):
    """Record rendering calls without requiring tqdm or notebook widgets."""
    created = []

    class Bar:
        def __init__(self, *, total, desc, leave, initial=0):
            self.opening_total = self.total = total
            self.desc = desc
            self.n = initial
            self.postfix = {}
            self.history = []
            self.closed = False
            created.append(self)

        def set_postfix(self, metrics, refresh=True):
            self.postfix = dict(metrics)
            self.history.append(dict(metrics))

        def update(self, n):
            self.n += n

        def refresh(self):
            pass

        def close(self):
            self.closed = True

    monkeypatch.setitem(sys.modules, "tqdm.auto", SimpleNamespace(tqdm=Bar))
    return created


@pytest.mark.parametrize("kind", ("exact", "bound", "learned"))
def test_torch_progress_uses_epoch_views_and_running_mean(bars, monkeypatch, kind):
    """Each epoch has its own truthful count and mean, not flattened/global steps."""
    torch = pytest.importorskip("torch")
    import dryml.models.torch.base as torch_base
    from dryml.models import Experiment
    from dryml.models.torch import Model, Optimizer, Training

    monkeypatch.setattr(torch_base, "_resolve_device", lambda _: torch.device("cpu"))
    source = ArrayDataset if kind == "exact" else UnknownArrayDataset
    data = Batch(source((np.zeros((4, 1), np.float32),
                         np.arange(1, 5, dtype=np.float32).reshape(-1, 1))), 1)
    if kind != "learned":
        data = Epoch(data, len=3)
    model = Model(torch.nn.Linear, 1, 1, bias=False)
    trainer = Training(
        optimizer=Optimizer(torch.optim.SGD, target=model, lr=0.0),
        loss_cls=torch.nn.MSELoss, epochs=2, verbose=1,
    )
    exp = Experiment(model, trainer, train_data=data)
    losses = trainer(exp)

    assert exp.state.epoch == 2
    assert len(bars) == 2
    assert all(bar.closed for bar in bars)
    assert ["Epoch 1/2" in bars[0].desc, "Epoch 2/2" in bars[1].desc] == [True, True]
    counts = [4, 4] if kind == "learned" else [3, 1]
    assert [bar.n for bar in bars] == counts
    assert [bar.total for bar in bars] == counts
    expected_opening = {"exact": [3, 1], "bound": [3, 3], "learned": [None, 4]}
    assert [bar.opening_total for bar in bars] == expected_opening[kind]
    if kind == "bound":
        assert all("up to" in bar.desc for bar in bars)
    if kind == "learned":
        assert "estimate" in bars[1].desc
    offset = 0
    for bar, count in zip(bars, counts):
        epoch_losses = losses[offset:offset + count]
        for index, metrics in enumerate(bar.history[:count], start=1):
            assert float(metrics["loss"]) == pytest.approx(
                sum(epoch_losses[:index]) / index, rel=1e-3,
            )
        assert float(bar.postfix["loss"]) == pytest.approx(
            sum(epoch_losses) / count, rel=1e-3,
        )
        offset += count


def test_epoch_progress_finalizes_short_sections_and_validation(bars):
    """An upper bound is corrected only on completion and validation stays visible."""
    progress = TrainingProgress(per_epoch=True)
    progress.epoch_start(1, epochs=2, total=5, total_kind="bound")
    progress.update(2, {"loss": 7.0})
    progress.epoch_end(1, epochs=2, metrics={"loss": 4.0, "val_loss": 3.0})
    progress.close()
    assert bars[0].n == bars[0].total == 2
    assert bars[0].postfix == {"loss": "4", "val_loss": "3"}
    assert bars[0].closed


def test_epoch_progress_does_not_finalize_interrupted_work(bars):
    """Closing an interrupted view preserves its unfinished count."""
    progress = TrainingProgress(per_epoch=True)
    progress.epoch_start(1, total=5)
    progress.update(2, {"loss": 7.0})
    progress.close()
    progress.close()
    assert bars[0].n == 2 and bars[0].total == 5 and bars[0].closed


def test_epoch_progress_resumed_suffix_and_outgrown_estimate(bars):
    """A suffix keeps its offset/label, and estimates never cap actual updates."""
    progress = TrainingProgress(per_epoch=True)
    progress.epoch_start(1, total=3, initial=2, total_kind="estimate")
    progress.update(2, {"loss (resumed)": 7.0})
    progress.epoch_end(1, metrics={})
    assert bars[0].n == bars[0].total == 4
    assert bars[0].postfix == {"loss (resumed)": "7"}
    assert bars[0].closed


@pytest.mark.parametrize("verbose", (0, 2))
def test_epoch_progress_silent_or_summary_only(bars, capsys, verbose):
    """Non-bar modes retain their existing silent/epoch-summary behavior."""
    progress = TrainingProgress(per_epoch=True, verbose=verbose)
    progress.epoch_start(1, epochs=2, total=3)
    progress.update(3, {"loss": 7.0})
    progress.epoch_end(1, epochs=2, metrics={"loss": 4.0})
    progress.close()
    assert not bars
    assert capsys.readouterr().out == ("" if verbose == 0 else "Epoch 1/2 - loss: 4\n")


def test_epoch_progress_postlude_without_batches_prints_summary(bars, capsys):
    """Resuming a pending postlude reports metrics without fabricating a new bar."""
    progress = TrainingProgress(per_epoch=True)
    progress.epoch_end(1, epochs=2, metrics={"loss": 4.0})
    assert not bars
    assert capsys.readouterr().out == "Epoch 1/2 - loss: 4\n"


def test_epoch_progress_without_tqdm_prints_summary(monkeypatch, capsys):
    """The optional renderer can be absent without losing epoch summaries."""
    monkeypatch.setitem(sys.modules, "tqdm.auto", None)
    progress = TrainingProgress(per_epoch=True)
    progress.epoch_start(1, total=2)
    progress.update(2, {"loss": 3.0})
    progress.epoch_end(1, metrics={"loss": 2.0})
    progress.close()
    assert capsys.readouterr().out == "Epoch 1 - loss: 2\n"


def test_torch_progress_interruption_and_resume(bars, monkeypatch):
    """Retry shows an accepted offset and never invents a full-epoch loss."""
    torch = pytest.importorskip("torch")
    import dryml.models.torch.base as torch_base
    from tests.models.test_dataset_training_integration import _dataset_continuation_experiment

    monkeypatch.setattr(torch_base, "_resolve_device", lambda _: torch.device("cpu"))
    exp = _dataset_continuation_experiment("torch", epochs=1, sectioned=False)
    exp.train_fn.verbose = 1

    def interrupt():
        exp.state._input_provider.capture()
        raise RuntimeError("interrupt after accepted update")

    with pytest.raises(RuntimeError, match="interrupt after accepted update"):
        exp.train_fn(exp, callbacks=(interrupt,))
    assert len(bars) == 1 and bars[0].closed
    assert bars[0].total is None
    assert exp.state.next_batch == 1
    exp.train_fn(exp)
    assert len(bars) == 2 and bars[1].closed
    assert bars[1].n == bars[1].total == 4
    assert "loss (resumed)" in bars[1].history[0]
    assert "loss" not in bars[1].history[0]
    assert exp.state.epoch == 1 and exp.state.step == 4


def test_torch_zero_work_does_not_open_a_bar(bars):
    """Zero requested epochs stay source-inert and do not create a display."""
    pytest.importorskip("torch")
    from tests.models.test_dataset_training_integration import _dataset_continuation_experiment

    exp = _dataset_continuation_experiment("torch", epochs=0)
    exp.train_fn.verbose = 1
    assert exp.train_fn(exp) == []
    assert not bars


def test_legacy_progress_remains_invocation_wide(bars):
    """Other native backends do not opt into Torch's new epoch lifecycle."""
    progress = TrainingProgress(total=4)
    progress.update(2, {"loss": 3.0})
    progress.epoch_end(1, metrics={"loss": 2.0})
    progress.update(2, {"loss": 5.0})
    progress.close()
    assert len(bars) == 1
    assert bars[0].n == bars[0].total == 4
    assert bars[0].postfix == {"loss": "5"}
