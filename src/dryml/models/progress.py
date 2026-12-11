"""Optional training-progress rendering without owning training state."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def metric_value(value: Any) -> Any:
    """Convert common tensor/scalar metric values into display-friendly values."""
    if hasattr(value, "detach"):
        value = value.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


def _format_metric(value: Any) -> str:
    value = metric_value(value)
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def format_metrics(metrics: Mapping[str, Any]) -> str:
    return " - ".join(f"{name}: {_format_metric(value)}" for name, value in metrics.items())


class TrainingProgress:
    """Render invocation-wide progress or explicitly opened per-epoch bars.

    Args:
        total: Optional invocation-wide update count.
        verbose: Zero silences output, one uses optional ``tqdm.auto``, and
            larger values print completed-epoch summaries only.
        desc: Display label, also prefixed to per-epoch labels.
        per_epoch: If true, defer bar creation to :meth:`epoch_start` and close
            each bar at :meth:`epoch_end`. The default preserves legacy behavior.

    Rendering performs output only; it never establishes durable training progress.
    Missing tqdm falls back to epoch summaries. Other rendering errors propagate.
    """

    def __init__(
        self, *, total: int | None = None, verbose: int = 1,
        desc: str = "Training", per_epoch: bool = False,
    ):
        """Retain display policy and optionally open an invocation-wide bar."""
        self.total = total
        self.verbose = int(verbose)
        self.desc = desc
        self.per_epoch = per_epoch
        self._bar = None
        if not per_epoch:
            self._open_bar(total=total, desc=desc)

    def _open_bar(self, *, total, desc, initial=0):
        if self.verbose == 1:
            try:
                from tqdm.auto import tqdm
            except Exception:
                tqdm = None
            if tqdm is not None:
                self._bar = tqdm(total=total, desc=desc, leave=True, initial=initial)

    def epoch_start(
        self, epoch: int, *, epochs: int | None = None,
        total: int | None = None, initial: int = 0, total_kind: str = "exact",
    ) -> None:
        """Open a per-epoch bar without consuming training data.

        Args:
            epoch: One-based current epoch label.
            epochs: Optional final epoch label.
            total: Optional full-epoch update count, including ``initial``.
            initial: Previously accepted updates in a resumed epoch.
            total_kind: ``"exact"``, ``"bound"`` (labeled "up to"), or
                ``"estimate"`` (labeled as such). Display totals do not cap work.

        Raises:
            ValueError: If per-epoch mode is disabled or total_kind is invalid.
            Exception: Rendering failures propagate to the caller.

        Side Effects:
            Closes any previous bar without declaring it complete, then opens
            an independent bar when verbose is one and tqdm is available.
        """
        if not self.per_epoch or total_kind not in ("exact", "bound", "estimate"):
            raise ValueError("epoch_start requires per_epoch mode and a valid total_kind.")
        self.close()
        self.total = total
        label = f"Epoch {epoch}/{epochs}" if epochs is not None else f"Epoch {epoch}"
        qualifier = {"exact": "", "bound": " (up to)", "estimate": " (estimate)"}[total_kind]
        if total is None:
            qualifier = ""
        self._open_bar(total=total, desc=f"{self.desc} - {label}{qualifier}", initial=initial)

    def update(self, n: int = 1, metrics: Mapping[str, Any] | None = None) -> None:
        """Advance by n accepted updates and display supplied scalar metrics.

        This method does not aggregate metrics or persist state. A per-epoch
        display estimate grows if actual work exceeds it. Rendering errors
        propagate; silent and summary-only modes do nothing.
        """
        if self.verbose <= 0:
            return
        if self._bar is None:
            return
        if self.per_epoch and self._bar.total is not None:
            self._bar.total = max(self._bar.total, self._bar.n + n)
        if metrics:
            self._bar.set_postfix({name: _format_metric(value) for name, value in metrics.items()})
        self._bar.update(n)

    def epoch_end(
            self,
            epoch: int,
            *,
            epochs: int | None = None,
            metrics: Mapping[str, Any] | None = None) -> None:
        """Finalize one completed epoch using its supplied aggregate metrics.

        Epoch labels are one-based; epochs is an optional final label. In
        per-epoch mode, replace an open bar's total with its observed count,
        display metrics, and close it. Without a bar, print a summary unless
        silent. Legacy invocation-wide bars are left unchanged. No training
        state is modified; rendering errors propagate.
        """
        if self.verbose <= 0:
            return
        if self._bar is not None:
            if self.per_epoch:
                self.total = self._bar.total = self._bar.n
                if metrics:
                    self._bar.set_postfix(
                        {name: _format_metric(value) for name, value in metrics.items()},
                        refresh=False,
                    )
                self._bar.refresh()
                self.close()
            return
        label = f"Epoch {epoch}/{epochs}" if epochs is not None else f"Epoch {epoch}"
        if metrics:
            print(f"{label} - {format_metrics(metrics)}")
        else:
            print(label)

    def close(self) -> None:
        """Close rendering resources idempotently without claiming completion.

        An interrupted bar keeps its unfinished count and total. No training
        state is modified; rendering/cleanup errors propagate.
        """
        if self._bar is not None:
            self._bar.close()
            self._bar = None
