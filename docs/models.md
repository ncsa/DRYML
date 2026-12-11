# Models API

Status: draft.

The Models API provides DRYML object abstractions for model composition, training, evaluation, and backend integration. Models are DRYML objects and methods, so they can participate in object graphs, datasets, repos, and saved workflows.

## Core Types

Important public types:

- `Model`
- `ParameterCounts`
- `MeasurementUnavailableError`
- `AutoEncoder`
- `TrainFunction`
- `TrainState`
- `Experiment`
- `ExperimentData`
- `ExperimentDataError`
- `TrainingObservation`
- `model_parameter_counts`
- `parameter_counts_from_parameters`

Backend packages add specialized wrappers for TensorFlow, PyTorch, sklearn, XGBoost, statsmodels, and other frameworks. The JAX/Flax NNX/Optax APIs described below are **experimental** and may change based on use.

## Model As Method

The base `Model` is a `dryml.methods.Method`, which means it can be used in
dataset mapping and Method pipelines. Import authoring APIs from
`dryml.methods`; the legacy `dryml.code` Method imports are removed.

```python
from dryml.data import Map

predictions = Map(dataset, model)
```

The method interface supports direct selection and pure output-spec inference.
Spec-aware callers such as `Map` select one local implementation from the input
spec; this does not change the model's eager/learning Method state. If a model
has an explicit `output_spec`, it propagates batching information from the input
spec.

## Output Specs

Models can infer output specs from input specs when the wrapper has pure
framework metadata. DRYML never calls a model with fabricated data or changes
train/eval mode to infer a spec. Supply `output_spec` for custom or opaque
models that have no supported metadata route.

```python
from dryml.core import TensorSpec
from dryml.models import Model

model = Model(output_spec=TensorSpec("float32", shape=(10,)))
```

When the input spec is batched and the output spec is unbatched, DRYML can batch the output spec automatically. A non-dropping data batch has dynamic batch-size metadata because its final batch may be shorter than the requested size. TensorFlow and PyTorch selected element calls add and remove a one-item batch axis; selected batched calls do not add a second axis, while ordinary direct calls retain the wrapper's raw model behavior.

Prepared TensorFlow and PyTorch models declare their native input and output
backends. A dense Dataset or inference-data boundary can therefore retain one
visible CPU host-copy handoff before invocation instead of relying on an eager
wrapper conversion. This applies only to data/inference values. TensorFlow/Torch
model-component composition never inserts a bridge: mixed-framework
`AutoEncoder` preparation fails before source acquisition. Same-framework
AutoEncoder calls remain native and retain connected gradients. TensorFlow tape
participation cannot generally be detected, so invoking Dataset preprocessing as
a differentiable or compiled body is unsupported.

Native element adaptation is finalized using the selected consumer-input tree
before the retained conversion wraps it. Replacing the element invoker cannot
drop its handoff or add a second crossing. Same-native composition has no
conversion edge; AutoEncoder may cross at its outer data boundary but never
between its native components. Native training prepares the Dataset plan before
planning x/y handoffs, uses its captured outputs for train/validation specs and
example counts, and never reselects to correct metadata per batch.
`TrainingPreparation.from_dataset(owner, prepared, backend)` admits captured
output facts only after Method inputs are fully declared. Native cursor
construction enforces the same admission, even if an unresolved Map declares
known native outputs. Zero-edge inputs still validate their producer constraints
without copying, changing identity, or breaking gradients. Explicit TensorFlow,
Torch, and experimental JAX zero-work admission precedes Dataset preparation and loss/runtime
setup. Runtime adapter activation remains lazy and does not require a training
context merely to recognize or convert a concrete CPU JAX value.

## AutoEncoder

`AutoEncoder` composes an encoder model and decoder model.

```python
from dryml.models import AutoEncoder

autoencoder = AutoEncoder(encoder=encoder_model, decoder=decoder_model)
```

Calling the autoencoder applies encoder then decoder. Output-spec inference follows the same composition.

## Training Functions

`TrainFunction` represents training behavior as a DRYML method. Backend-specific training functions implement the details for TensorFlow, PyTorch, sklearn, or other systems.

Training functions should update model state and training metadata while keeping stable construction identity separate from runtime results.

### Measurements

`ParameterCounts(total, trainable)` reports scalar native parameter counts, not
parameter tensors, buffers, or optimizer slots. A native parameter shared by
multiple wrappers is counted once by object identity. A frozen parameter counts
in `total`; it contributes to `trainable` only when at least one participating
model path exposes that same native object as effectively trainable. Counts are
available directly from `dryml.tf.measurements.parameter_counts(native_model)`
and `dryml.torch.measurements.parameter_counts(native_model)`, without a DRYML
runtime or wrapper. `Model.parameter_counts()` uses the existing DRYML graph
traversal for composites and applies the same native identity deduplication.

`model_parameter_counts(model, *, repo=None)` measures a DRYML model or
single-backend composite through its declared native parameter objects. It returns
`ParameterCounts` and raises `MeasurementUnavailableError` for unbuilt/lazy or
unknown-shape parameters, and `TypeError` for unsupported or mixed backends. It
does not call, build, compile, save, or otherwise mutate a model; an optional
`Repo` is used only to traverse a composite graph.

`parameter_counts_from_parameters(parameters, trainable_parameters)` returns
identity-deduplicated `ParameterCounts` from native parameter iterables. It raises
`MeasurementUnavailableError` when a shape cannot be read without execution and
does not initialize a backend or mutate its inputs. A parameter present only on a
trainable path is included in both totals.

`MeasurementUnavailableError` means a native model is unbuilt, lazy, or has an
unknown parameter shape. It is not equivalent to a valid built zero-parameter
model, which returns `ParameterCounts(0, 0)`. Measurements read metadata only:
they do not invoke a forward pass, build/compile a model, start a runtime, or
save state.

`dryml.models.measurements.dataset_size(dataset)` returns declared effective
Dataset example cardinality from the final Dataset persisted by an Experiment.
It returns `Cardinality.finite(n)`,
`Cardinality.UNKNOWN`, or `Cardinality.INFINITE` without opening a cursor;
unknown and infinite inputs are never scanned to manufacture a count. It delegates
to `Dataset.example_cardinality()`, so an opaque native batch count is never
relabeled as an example count.

### Retained Accounting

`TrainState` retains `examples_seen`, a weighted observation-loss window, a
separate recovery-stable weighted epoch-loss accumulator,
the next unprocessed batch position, an invocation target epoch, a bounded
pending epoch-postlude fact with finite completed-epoch metrics, and an immutable pending safe-point observation
alongside model/optimizer progress. Supplied
TensorFlow, Torch, and experimental JAX trainers advance these facts only after a successful
optimizer update, so failed updates and evaluation do not add exposure. Repeated
epochs add exposure rather than changing effective Dataset size. The reported
observation loss is weighted by actual batch examples, including short final
batches. A restored unfinished invocation completes its retained target rather
than adding the configured epoch count again; a later call after completion is a
fresh invocation.

Its closed version-3 persistence state rejects incompatible versions and missing
or unknown fields, and validates finite loss
facts, exact nonnegative counters, lifecycle enums, pending-postlude coherence,
and pending-observation type before installing restored progress. Historical
three-slot `(epoch, step, phase)` and attempt-based payloads are rejected intact;
there is no automatic conversion or default-filling reader.

### Invocation-owned input recovery

`TrainFunction.input_session(exp, *, positive=True, exact=True, repo=None)` creates
an invocation-local context manager. The reusable trainer owns no cursor. Enter
this boundary before loss factories, optimizer binding, or native preparation.
For fresh zero work, pass `positive=False`: no Dataset preparation/opening or
continuation capture occurs. Data-free custom training also needs no dummy input
or record. `TrainState.input_started` is an exact bool independent of optimizer
step/epoch accounting; later zero-work calls preserve an already started lane.

A positive session opens the existing Dataset with explicit acceptance, or
restores its last captured `DatasetState` after validating target/source evidence.
It calls `traversal.enable_replay_recovery_if_needed()` without source-type
dispatch. Indexed and declared-direct-only inputs do not enable replay; mixed
inputs select recovery per occurrence. Fresh statically unqualified preparation
retains positional compatibility. A backend with transient native owners or
unsupported execution options must select `exact=False` during fresh admission.
An established exact lane never falls back after restore/acquisition failure.
Torch `Training`, explicit TensorFlow `Training`, and experimental JAX `Training`
use this boundary. They retain one preparation and one traversal across adjacent
explicit epochs; finite boundary-free inputs reopen once per implicit pass.
Data admits frozen source/operator capability without acquiring factories,
capturing state, or copying array payloads. Existing native-source adapters,
completed caches, custom sources, and transient TF/Torch optimizers retain the
positional lane with no continuation. A persisted backend Optimizer is necessary
for exact optimizer recovery. Keras `BasicTraining` uses the same provider and
accepted-owner fencing with the private token bridge described below; transient
optimizers retain the positional lane.

Backend `iter_training_batches(data, preparation, *, epoch=0)` accepts either a
`PreparedDataset` (independent pass) or an `EpochView` (borrowed section, requiring
`epoch=0`). `view.training_batches(preparation).reserve()` converts a lightweight
candidate once without accepting it. Converted and raw candidates share one
single-use token; exhausted cursor closure leaves adjacent sections alive.
Conversion failure aborts input before exposure/native mutation and preserves its
primary error if source cleanup also fails.
`dryml.data.BatchPreparation` (also `dryml.data.native.BatchPreparation`) is the dependency-light structural protocol
for that retained `prepare(x, y) -> (x, y)` handoff.

Inside the session, reserve from an epoch view and perform each native update
inside `session.update(candidate)`. Call `record_train_update(...,
input_candidate=candidate)` before leaving that guard. This endpoint records
accounting and accepts the input token, normalizes known final boundaries, and
releases Core's reservation before invoking safe-point callbacks. Candidate
validation and owner checks precede mutation. Core owner evidence is prepared
once and read-through freshness/exclusion checks remain active per update; no
per-update graph reconstruction, SQL, full continuation construction, model
rollback copy, or extra native completion barrier is introduced.
The immediate reservation reuses its preceding local check only where no user or
native effect intervenes. Acceptance still revalidates after native work; boundary
synchronization retains both checks around its possible hook. Owner-thread,
binding, invalidation, and Core exclusion checks remain active across updates.

Torch training retains an invocation-local raw selected adapter only for exact
built-in `dryml.models.torch.Model` instances in eager mode with
`default_batched=None`. It uses canonical `find_implementation(backend="torch")`
without forcing batched intent. Each value still crosses argument and return
signature delivery and the existing tensor-conversion/device-placement body under
the native-owner lease. Each training batch checks the current mode/default;
learning, cached, or explicit batch defaults retire the local adapter and use
ordinary dispatch. A subsequent eligible batch selects afresh. Custom/subclass and
composite models retain ordinary dispatch. No shared Method mode, learned graph,
or per-value validation result is cached by this optimization. These bounded
work-count reductions do not establish a throughput improvement.

TensorFlow's explicit `dryml.models.tf.Training` loop retains the same raw selected
adapter for exact built-in `dryml.models.tf.Model` and `dryml.models.tf.Sequential`
instances with those eager/default controls. Canonical
`find_implementation(backend="tf")` preserves raw batching intent, argument/return
delivery, native placement, and pending model restoration on every call under the
existing update lease. Mode/default transitions retire the local adapter and
re-entry selects afresh; subclasses and custom models keep dynamic dispatch.
This does not change compiled Keras `BasicTraining` or native user batching.

Unknown EOF/empty-section discovery is installed with `session.sync_boundary()`
without inventing an optimizer step. Complete the retained epoch postlude before
`session.handoff()` permits the next physical pass. Repeated synchronization does
not recount a boundary. Native mutation/accounting/frontier interruptions retire
all affected owners through Core's existing invalidation/cache eviction boundary;
recover through fresh durable loading. A backend that positively identifies a
delayed native mutation failure calls `session.invalidate_native()` even after
local acceptance. Capture/value failures and callback failures alone do not
invalidate native owners or fabricate rollback.

`TrainState.dataset_state` is the **last captured record**, separate from cheap
live input sequence, epoch/offset, completion flags, and replay policy. It may be
stale while a session is active. Logging-only callbacks do not capture. An actual
Experiment save requests a matching record through a transient provider; normal
positive exact completion captures before closure only when the record is absent
or stale, including initial/no-new-update and boundary-only completion. All exits
retire the provider. Same-live retry/save after exceptional exact closure requires
a current matching record **and valid native owners**; otherwise it rejects before
preparation and requires durable reload. Accepted callback work remains accepted.
Conflicting-thread saves fail explicitly; they never pull the source on another
thread or wait for its owner while holding save locks.

Experiment's constructor and graph topology are unchanged. Its existing payload
hooks write metadata-only TrainState v3 plus one optional `dataset-state/`
inventory, bound by manifest digest and accepted sequence. Standalone TrainState
pickle values embed at most one detached record. Providers, locks, live tokens,
cursors and invokers are excluded from both encodings. `TrainState.validate()`
validates live accounting independently of persistence and permits stale captured
references without encoding/copying them; JAX candidate validation uses this path.
Missing, corrupt, incompatible or mismatched pairs reject before TrainState
assignment. Version-2 TrainState/Experiment payloads are rejected intact, without
migration. Core's enclosing inventory and managed checkpoint association remain
the sole publication authority; a failed capture/save preserves prior checkpoints.
The bounded comparison tool in [Data](data.md#public-types-and-measurement-controls)
reports input capture separately from normal training. Its direct input/model-SGD
checkpoint probes are not managed publication qualification. Native grouped Keras
may report once per 32 updates; that different callback guarantee is an optimized
native comparison, not evidence of exact per-update DRYML parity. Real JAX training
qualification requires Optax; pure JAX availability alone is insufficient.

TensorFlow `fit`, explicit TensorFlow loops, and Torch loops validate all DRYML
callbacks before training work and invoke them only after this retained state is
truthful. Keras uses DRYML-owned train-step facts for the actual completed-update
mean loss, example count and consumed input token, before native user callbacks.
Explicit TF and Torch accept only mean-reduced supplied losses; sum, unreduced, and indeterminate loss
contracts fail before model or optimizer mutation. Exact restoration delivers
saved pending input before continuing the saved producer frontier. Positional
compatibility can replay to `next_batch` without reapplying completed updates.
An update completing an epoch is normalized to the next epoch/batch-zero
position before its callbacks. Explicit TensorFlow and Torch retain validation
results before progress, so a progress failure does not repeat validation. Keras
safe-point recovery is deliberately narrow: arbitrary native callbacks cannot be
combined with a DRYML safe-point callback because their generic event/log replay
cannot be truthful. The dedicated saved early-stopping adapter below supports its
own validation postlude without broadening that callback guarantee. Ordinary
uninterrupted Keras callback and validation behavior remains native. Keras also requires exactly one optimizer
update per batch callback (`steps_per_execution=1`, no gradient accumulation)
and accounts for static regularizers and dynamic `add_loss` objectives in the
exact differentiated scalar before advancing retained state. Setup
failures that retain no update clear their new target, while supported saved
early-stopping trainers complete an accepted shortened target. sklearn's one-shot trainer accepts the
common callback keyword but rejects intermediate safe points before fitting
because it has no per-update boundary.

After a mid-epoch restore, native step/window observations remain available, but
the trainers do not present the resumed suffix's loss or metric aggregate as a
full-epoch metric.

#### Private one-shot candidate acceptance

Models now provides a private acceptance helper for opaque-fit backend trainers.
It collects the authored Dataset through `materialize_supervised(...,
strict_numpy=True)`, preserving dense NumPy dtypes/order and counting the actual
examples, including short final batches. It validates proposed accounting on a
detached `TrainState` before any native fitting: one `record_fit(examples=N)` and
one `finish_epoch()`. This means one coarse fit step, one completed epoch, N
exposure, and next-batch zero, with no invented loss, solver/tree iteration
telemetry, or pending epoch postlude. Unfinished iterative progress is rejected;
this helper cannot continue inside an opaque fit.

The backend owns fresh private native construction, fit, fitted-fact/convergence
validation, and final native-byte/canonical-metadata encoding. Model preparation
and `prep_eval` cleanup finish before encoding and acceptance. Native failure,
invalid accounting, nonconvergence, cleanup failure, encoding failure, or
interruption therefore retains the previous accepted native predictions, fitted
facts, payload, and successful counters. Cleanup never replaces an escaping
primary error, including a `BaseException` interruption. Accepted state is one
backend-owned plain instance bundle; its final payload bytes are encoded once.
The helper installs that bundle and the detached TrainState using a small local
rollback boundary with no external hooks, I/O, native calls, callbacks, or cleanup
between installations. Local installation failure restores both previous slots.
Direct same-model concurrent fit/restore and mutation through borrowed native
inspection are unsupported.

Intermediate safe-point callbacks and observer-session requests fail before
source acquisition. Consuming opaque trainers declare both capabilities false;
`ManagedConfig.callbacks` remain a separate terminal checkpoint lane.
`Experiment.train` owns lifecycle phase: a failed attempt may set `phase="failed"`
while prior successful-fit counters and predictions remain intact. It also owns
the final StateRef, checkpoint association, terminal Artifacts/history, and
completed-fit replay. A postacceptance publication or evaluation error retains
the accepted fit and propagates without a successful terminal receipt; the local
helper cannot repair association or provide continuation within native fitting.

The maintained CPU XGBoost
adapter consumes this seam; see [XGBoost](xgboost.md) for its API, strict NumPy
boundary, retained UBJSON codec, and bounded native qualification. The maintained
[statsmodels adapter](statsmodels.md) also consumes it for OLS and binary Logit,
with complete retained Results state. Existing sklearn training uses its established
lifecycle rather than this candidate-first helper.

Training prepares declared x/y Dataset specs once in the trainer's inspectable
`method_graph()`. Its producer/consumer specs and direct dense conversion edges
are retained as Method-owned graph facts; each yielded value only executes those
selected edges before native differentiation. Validation uses the same prepared
edge contract. No per-yield route selection, implicit
cross-backend generator conversion, or Dataset execution inside a tape/backward
body is supported.

TensorFlow `BasicTraining` supplies Keras a native `tf.data.Dataset` built from
that once-prepared Dataset plan. It never applies another batch, shuffle, repeat,
or native positional skip. A logical epoch is one finite fit segment; only the
view's exact remaining cardinality supplies native steps. Unknown/short final
sections use observed EOF, without inventing updates. Explicit
TensorFlow and Torch loops consume closeable native prepared-batch cursors, and
Torch exposes an `IterableDataset`/single-process DataLoader bridge for native
wrappers that require one. In all cases adapter reads, including native
read-ahead, do not advance retained progress: post-update trainer hooks own that
state.

The explicit TensorFlow `Training` loop inspects each actual loss result rather
than caching its shape from the loss configuration. Native eager CPU float32/64
scalars use a native identity for training and validation, preserving their values,
dtype and native placement while avoiding a redundant `Mean` and its gradient work.
Training differentiates that scalar target with the native default unit seed. Vectors,
symbolic tensors (including unknown rank), custom/non-tensor results, other
dtypes and devices retain `tf.reduce_mean`, including its failure behavior.
Mean-loss admission and example-weighted accounting are unchanged. This scoped
work reduction does not establish throughput or native-performance qualification.

#### Keras consumed-input window

One invocation owns a dedicated source thread and a private window (default eight
unacknowledged batches, 64 MiB retained-value limit, native prefetch two). Source
pull, retained conversion, capture and cleanup execute on that thread outside
condition locks. Mutable host buffers are detached when retained; immutable native
tensors can be shared. The window includes envelopes already fetched into native
queues: delivery never frees capacity. Production can overlap an optimizer update.

Native generator factory calls borrow exclusive segment-consumer leases from this
owner. Sequential reinvocation continues delivery without resetting the source or
ordinals; competing and stale leases reject. Each envelope is a private dictionary
`{x, y, token}`; nested user dictionaries remain inside their respective branches.
The scalar int64 token binds the invocation and exact next ordinal. Its bounded
allocation remains exactly representable through Keras's existing scalar-report
conversion and raises on exhaustion rather than wrapping.

Graph assertions dominate stateful forward calls as well as optimizer/metric
effects in both compiled and eager execution. Completion publication depends on
the actual native effects. Token/loss/example facts piggyback Keras's existing
report synchronization and are removed before native callbacks, telemetry,
progress and History; no recovery-only Python graph callback or token readback is
added. Uncertain native failures invalidate every affected owner. A callback error
after completed acceptance alone does not invalidate them.

Requested saves and exact finalization ask the source owner to park, then capture
its producer frontier and **every** unaccepted converted value in one Data-owned
DatasetState. Restoring allocates fresh runtime authority and delivers that saved
window without rerunning authored transformation/conversion. The private
`training_window=1` codec protocol is checked with the other v1 protocols; ordinary
Dataset.open rejects a training-window record, which requires this adapter.
Experiment's existing payload/managed save remains the only checkpoint authority.
Unknown implicit EOF parks next-pass acquisition until the previous postlude is
complete. Logging-only callbacks invoke no capture hooks.

Capture and cancellation wake capacity-blocked and parked owners. The private
acknowledgment deadline defaults to 30 seconds. An uncooperative Python pull cannot
be forcibly interrupted: timeout retires the bridge/provider, raises a causal
TimeoutError with `cleanup_pending=True`, and prevents partial or late publication.
When the pull returns, its owner discards the result and closes once. No caller
thread closes a running producer. Dynamic capture failure preserves prior durable
checkpoints and either permits safe live continuation or propagates the failure.

Qualification uses TensorFlow 2.19.0 / Keras 3.13.2 on CPU. Deterministic tests prove
three retained batches (24 bytes for the tiny paired float32 fixture), native-queued
B/C during blocked A, durable exact suffix/slot/loss agreement, and one accounting
model, one compile, and unchanged trace counts `[1, 1, 1]` across three short fit
segments. That short-section fixture retained two batches / 16 bytes, with capacity
eight and native prefetch two. Native fit setup still occurs per logical section;
compilation/preparation is reused.
Native callbacks and invocation telemetry retain one lifecycle across these fit
segments: model/parameter setup and `on_train_begin` run once at the first actual
segment, with `params["epochs"]` equal to the retained invocation target.
Batch, epoch and validation events keep their native ordering after the relevant
DRYML accounting. Callback state (including native plateau/early-stop patience)
survives section boundaries. `on_train_end` runs once after normal completion or
a native stop, with the final segment's public logs and the same combined
`model.history` returned by the trainer. As in native Keras, an escaping
source/native/callback exception does not synthesize `on_train_end`; an admitted
retry starts a new callback lifecycle. Zero-work calls emit no begin/end or
callback setup. This does not add persistence/replay for arbitrary native
callbacks or relax the safe-point restrictions above; saved early-stopping
behavior remains owned by `BasicEarlyStoppingTraining`.
`steps_per_execution=1` remains a named pre-existing native parity gap. Comparative
throughput and optimized native grouped execution belong to U8; these work-count
proofs do not establish throughput parity.

Experimental JAX training follows the same retained preparation and cardinality
authority. It consumes the authored batches through a closeable JAX iterator;
its JITted transition does not own Dataset selection, batching, or progress.

Keras retained loss is the scalar objective differentiated for each accepted
completed update, including built-in regularizers and dynamic `add_loss`
contributions reported by nested layers. To keep its example-weighted aggregation
truthful, supplied Keras `class_weight`, `sample_weight`, and `loss_weights` are
rejected rather than reported with a different denominator. Mean-reduced
unweighted losses are supported. Unknown-but-finite Keras streams may complete
normally without DRYML safe-point callbacks; callbacks require a declared finite
deterministic batch count, and infinite streams require an explicit finite bound
before training starts.

### Torch Training Progress

Torch `Training` and `EarlyStoppingTraining` use `verbose=1` by default. Each
logical Dataset epoch gets a separate `tqdm.auto` bar labeled `Epoch n/N`.
Counts are **training batches**, not examples. The bar displays running
batch-mean loss and finishes with completed-epoch metrics, including validation
metrics when configured. This preserves the trainer's existing unweighted mean
of batch losses; it is not an example-weighted mean for uneven batches.

Totals come from the current `EpochView`, not the flattened Dataset length.
Exact view cardinality gives an exact total. A known upper bound (for example,
`Epoch` over an unknown-length generator) is labeled **up to**. If neither is
known, the first epoch has no total; a later epoch uses the last fully observed
epoch's batch count as an **estimate**. Counts are learned within one invocation,
not persisted, and never limit iteration. Completed bars use the actual observed
count, including short final sections.

Interrupted bars close without being marked complete. Resumed bars include
previously accepted batches in their counter, but their running loss is labeled
`loss (resumed)` because it covers only the newly processed suffix. This display
does not change accepted-update accounting, callbacks, or checkpoint semantics.
`verbose=0` is silent; values greater than one print one summary per completed
epoch. If tqdm is unavailable, `verbose=1` also falls back to summaries.
TensorFlow and JAX progress behavior is unchanged.

### Managed Early Stopping

Keras `BasicEarlyStoppingTraining` and Torch/JAX `EarlyStoppingTraining` are saved
specialized training behaviors, not invocation telemetry callbacks. All three
accept `monitor`, nonnegative exact-integer `patience`, `mode="min"` or
`mode="max"`, finite nonnegative `min_delta`, and `restore_best_weights`.
`min_delta` is an absolute threshold and equality is not improvement. The first
completed epoch establishes the best value; each later non-improving completed
epoch increments `wait`, and training stops when `wait > patience`. Thus
`patience=0` stops after the first completed non-improving epoch.

The monitor is read only from a truthful completed-epoch postlude. The supported
training monitor is `loss`; validation monitors use a nonempty `val_` prefix,
including `val_loss`, and require a validation Dataset.
A validation monitor without validation data, a missing completed metric, a
nonfinite value, or invalid configuration fails explicitly rather than silently
shortening training. Arbitrary `validation_freq` scheduling remains deferred and
is not claimed by this integration.

The TrainFunction checkpoint retains the best metric, wait count, best completed
epoch, last processed postlude, and accepted shortened target. When restoration is
enabled, it also retains a bounded best Model snapshot. A restored pending
validation/decision postlude reuses its completed
metrics and processes that epoch idempotently, without repeating an optimizer
update or incrementing `wait` twice. A genuinely new invocation resets these
invocation facts.

With `restore_best_weights=False`, the stopping epoch's Model and Optimizer state
remain installed. With it enabled, DRYML restores only Model parameters and
Model-owned mutable weights/buffers from the best completed epoch, exactly once.
Optimizer slots and progression remain at the stopping epoch; JAX Model RNG also
remains at the stopping epoch. This is intentionally a mixed-point graph, not a
full training rewind. `Experiment.train` publishes a new terminal checkpoint
after optional restoration and exposes that exact SavedNode through
`InvocationResult.final_state_ref`; managed completion
and history associate the same reference. Publication, association, or history
failure propagates and does not report a terminal receipt.

Keras uses a DRYML-owned epoch adapter for this behavior, so managed safe points
and its supported validation postlude no longer reject
`BasicEarlyStoppingTraining`. This does not make arbitrary saved native Keras
callbacks replayable. Invocation telemetry remains a separate concern.

### Invocation Telemetry

`Experiment.train(callbacks=None, observer_strict=False, managed=None)` accepts a
bounded collection of reporting-only observers for that invocation. This is a
separate lane from `ManagedConfig.callbacks`: managed callbacks run strictly after
a durable checkpoint has been published and associated, while training telemetry
observes native training events and is not a checkpoint, Artifact, history row, or
completion authority.

Keras `BasicTraining` and `BasicEarlyStoppingTraining` accept local
`tf.keras.callbacks.Callback` instances and deliver the ordinary native callback
methods with Keras's native log mappings. DRYML accounting and saved behavior hooks
run before invocation telemetry at their truthful native boundaries. Native
callbacks saved on a Keras trainer remain behavior-capable configuration and still
have the existing managed-replay restrictions; they are not silently reclassified
as recoverable telemetry. Callers must supply reporting-only invocation callbacks.
DRYML rejects known built-in behavior controls, including Keras early stopping,
learning-rate scheduling, termination, checkpoint, backup, and EMA-swap callbacks;
`BasicEarlyStoppingTraining` remains the supported saved early-stop lane. This
closed classification is not a semantic sandbox and cannot prove that an arbitrary
custom callback is reporting-only.

Torch and experimental JAX training use a smaller host-side contract because their
DRYML-owned loops have no universal native callback protocol. Each observer is a
callable receiving one mapping. `event` is `train_batch_end` or `epoch_end`;
accepted-update mappings include zero-based `epoch` and `batch`, retained `step`
and `examples_seen`, and host scalar `loss`/available metrics. Epoch mappings carry
the completed epoch position, metrics, and `stopped` decision. Delivery occurs
outside backward/JIT and only after the accepted update, coordinated owner state,
DRYML safe-point hooks, and progress reporting are truthful. Pending-postlude
recovery does not replay a missed external event.

Local calls may supply live backend-compatible instances. Core Execute calls must
instead supply only `F(...)`/`FactorySpec(...)` entries; the admitted worker builds
fresh observer instances from that configuration. A live callback/client is
rejected by Execute capture before worker training. Factory configuration is
transported for the invocation only and is never inserted into the Experiment or
TrainFunction definition, checkpoint, early-stopping state, or managed ordinary-
argument digest. Changing or omitting observers, or changing `observer_strict`, on
a compatible unfinished invocation therefore retains the same managed run and
accepted update position. Factory values should identify how the worker constructs
the observer; credentials and live service clients belong in its selected runtime,
not in the configuration.

An ordinary observer `Exception` emits one bounded `RuntimeWarning` per observer
and training continues by default. `observer_strict=True` propagates the original
failure after any already accepted update and checkpoint remain authoritative; it
does not report terminal completion or roll work back. Interruption and cancellation
are never downgraded to telemetry warnings. At most 64 observers are accepted, no
background delivery queue is created, and an observer's optional `close()` is
called once in reverse construction order after normal completion, managed early
stop, failure, or interruption. Cleanup never masks an already escaping workload
failure. External events remain best-effort and nonauthoritative: worker loss can
drop or duplicate them, and DRYML does not inspect a callback to prove it is
reporting-only. Mutation, early stopping, scheduling, or other training behavior
must use a saved behavior integration instead.

### Dataset-Owned Training Input

Supplied trainers consume one canonical Dataset yielding `(inputs, targets)`.
Use `dryml.data.as_supervised(...)` to select source fields, and apply `Take`,
`Shuffle`, `Batch`, `Repeat`, and related operators to that Dataset before
constructing the Experiment. TensorFlow/Keras, explicit TensorFlow, and Torch
require both branches to be explicitly batched; use `Batch(dataset, 1)` when a
singleton update is intended. They preserve authored selection, order, and batch
boundaries and validate the actual examples in every accepted batch. sklearn
materializes either canonical examples or authored batches once for `fit`, records
one successful-fit transition, and exposes no optimizer safe points. Its retained
exposure is the number of submitted examples (including the actual size of each
authored batch), not the number of Dataset yields or optimizer updates.

Trainer constructors no longer accept `batch_size`, `num_examples`, `shuffle`,
`shuffle_seed`, `shuffle_buffer_size`, `x_path`, or `y_path`. Saved definitions
containing these retired fields fail during definition projection before source,
model, optimizer, or Store mutation. Rebuild the trainer and move those controls
to its Dataset; there is no legacy migration mode.

The retained `training_preparation` exposes the canonical input/target consumer
specs and selected handoff edges for TensorFlow, Torch, and experimental JAX.
This is inspection evidence only; accepted updates and checkpoints remain owned
by `TrainState` and the managed Experiment lifecycle.

## Experiments

`Experiment` is a serializable object intended to group model, data, training configuration, and results.

A typical experiment graph might include:

- model
- training dataset
- validation dataset
- training function
- metrics
- artifacts

Because this graph is made of DRYML objects, it can be saved, queried, loaded, and reused.

`Experiment.train(managed=...)` is a resumable managed operation returning an
`InvocationResult`. Its `.value` is `None`; `.final_state_ref` is the exact terminal
SavedNode. The trainer's backend return remains available on direct TrainFunction
calls. Experiment adds
one invocation-local observer ahead of caller `ManagedConfig.callbacks` without
changing the caller's configuration or callback list. The observer uses this fixed
order for every training safe point and for the terminal state:

1. The managed lifecycle publishes and associates the exact Experiment checkpoint.
2. Experiment writes or reopens its retry-stable pending `ExperimentData` row.
3. It binds every Artifact recipe's `this` to that checkpoint, then evaluates or
   recovers Artifacts in configured order, publishing each completed result.
4. It publishes the row's `completed` status. An Artifact failure stops later
   Artifacts and attempts to record `failed` status with completed predecessors.
5. Caller observers run in their original order; a requested interruption is then
   decided by managed lifecycle handling.

`this.model` and `this.test_data` therefore come from the exact saved Experiment
checkpoint. `test_data` is a materializing Dataset slot: it accepts deterministic
stateless definitions as well as saved reference authority, and Artifact recipes
receive its exact checkpoint projection. A missing value or invalid recipe binding
fails rather than falling back to training or validation data. Empty Artifact
configuration still creates a completed facts-only row.

Before changing training phase, model, progress, or checkpoint state,
`Experiment.train` preflights every inert Artifact recipe. Active roots may only
be `this`; the framework validates the symbolic checkpoint binding, concrete
Artifact definition, and a resumable managed `compute` operation with no required
ordinary arguments. Every normal managed completion supplies an InvocationResult
and final SavedNode, independently of the authored return annotation. This validation neither builds
an Artifact nor loads or computes model/Dataset payloads. Fully resolved recipes
with no `this` root are retained unchanged.

Pending observations retain their occurrence key, UTC-millisecond timestamp,
trajectory predecessor, stable run ID, sequence, and terminal marker in `TrainState` before checkpoint
publication. Retrying the same checkpoint updates that row instead of duplicating
it; revisiting the same StateRef through a later trajectory creates a distinct row.
History remains readable if a referenced checkpoint payload later becomes
unavailable, but explicitly loading that checkpoint still fails.

Occurrence keys are `v2:<run_id>:<sequence>`. Ordinary resume retains the run and
sequence; each admitted call, including replay, receives a fresh invocation ID.
The terminal checkpoint is selected with `managed.final_state(checkpoint)`, so
finalization performs no second capture or checkpoint callback. Restored terminal
observations repair their existing history directly without recapturing payloads.
Completed replay performs no training, restore, capture, return normalization,
Artifact evaluation, telemetry construction/delivery, or consumer completion hook.
Rerun is explicit; a supplied starting SavedNode requires `rerun=True`, with
precedence supplied start, recorded initial, then current live state. Unavailable
selected state fails without fallback. Mixed-point best-weight, optimizer and
progress selection remains TrainFunction policy.

### Opaque-fit recovery and worker evidence (U5)

For the maintained CPU XGBoost and statsmodels trainers, the boundary is:

1. Accept the native fit and coarse progress (one fit step, one epoch, actual N).
2. Stage the terminal observation, then publish the Experiment state.
3. Associate that checkpoint in managed control authority.
4. Evaluate/publish history and Artifacts, then run configured managed callbacks
   and request checks.
5. Select that same terminal checkpoint as final, then acknowledge durable result,
   final association, and managed completion.

An accepted fit or published snapshot **before step 3** is not a durable
completed-fit resume guarantee. Failure propagates without a final receipt while
the live accepted native state and counters remain truthful. Reopening prior
unfitted authority and explicitly starting a new attempt can fit again. Calling
the already-trained live Experiment is not a guarantee of repairing terminal
staging or association.

After association, an unfinished terminal observation can be restored through
ordinary managed resume. It reuses the same occurrence key, timestamp and exposure
without another native fit or checkpoint serialization. Its exact retained
SavedNode remains the history/evaluation authority. Completed Artifact receipts survive a later history
failure. Native statsmodels diagnostic caches may change without changing these
retained bytes; replay never invokes native serialization again.

The successful result's `.final_state_ref` matches the operation's `status.final`.
History rows bind to their own evaluated checkpoints; each Artifact binds to that
row's exact model projection and its own completed compute receipt. Do not assume
different publication moments necessarily produce equal StateRefs. Neither native
payload validity nor an accepted fit substitutes for managed association authority.
Unavailable training loss and parameter counts remain missing in history, not zero.

`tests/models/test_estimator_experiments.py` and the native cases in
`test_experiment_recovery.py` exercise these boundaries on small synthetic CPU
arrays. All four model families also fit/publish in actual same-host Core
subprocesses, followed by fresh exact caller Repo reconstruction and prediction
parity. Independent worker submissions use distinct Store/control, spool and
temporary-resource roots. Missing/incompatible dependency admission leaves no
accepted fit or successful counters; an injected workload error and teardown error
remain independently visible as invocation failure and incomplete-cleanup evidence.
These tests use the existing worker protocol, not a new runtime or sandbox.

Fitted and unfitted aliased native graphs are exercised through both DirStore and
committed ZipStore. An entered restore-hook failure invalidates the covered graph,
clears state receipts/hashes and evicts live candidates even when a backend retains
its prior private bundle. Recovery loads fresh exact authority with
`reuse_live="never"`; prior native predictions do not rescue graph validity.
The initial evidence above used the specified Linux/Python 3.12 mixed environment.
Subsequent isolated Ubuntu/Windows Python 3.12.15 qualification passed all four
required cells at `fa01d177`, including real installed-wheel workers, with exact
inventories and zero native skips. See
[Testing](testing.md#required-hosted-cells) for revision-specific evidence and the
historical Windows Conda worker DLL path. Current CI consolidates framework tests
on Linux with one pip-installed stack and selects XGBoost 3.4.1; the older
XGBoost 3.4.2 evidence does not qualify that new stack. Wider reader-version combinations remain
unqualified; configuring a cell alone is not evidence that it passed.

For completed `Value` Artifacts, history scalar columns retain finite Python
scalars and lossless zero-dimensional native values. Conversion is bounded and
lazy (`item()` and, where needed, zero-dimensional `numpy()`); non-scalar values
are omitted from scalar columns while their Artifact StateRef remains available.

## Experiment History

`ExperimentData` is an ordinary persisted Object containing checkpoint history for
one projected `Experiment` object-view Node. Its constructor accepts only
that non-materializing `Ref[Node]` subject; it does not own an Experiment,
model, or Dataset payload. Exact checkpoint and Artifact SavedNode values remain
in rows, so reading history never restores those referenced payloads.
Embedded references use core's closed `dryml-node-graph/v1` codec, which retains
supported canonical Definition values and frozen dense constructor arrays
losslessly without opening the referenced checkpoint payload.

`ExperimentData.find(experiment, repo=..., store=...)` returns a fresh current
history object or `None` when the subject has no current history name. Corrupt or
incomplete named authority raises an authority/load error. `get_or_create(...)`
selects one writable Store, creates the first empty snapshot through the
Store-local `experiment_data_current_v4-<projection-digest>` Node-name CAS, and may
recover only one valid empty alias-less initial snapshot. It never chooses an
arbitrary matching query result. Both helpers accept the Experiment Node and use
its object projection as the association; direct construction uses `Ref[Node]`.

Current-name lookup reads the name and its saved Node under one metadata cut,
with at most eight attempts and bounded backoff on concurrent cut changes, before
restoring history private state. Initial/recovery discovery uses one buffered
query terminal so a changed Store restarts the complete candidate selection before
construction, restoration or publication. Partial candidate prefixes are never
combined across cuts. Exhausted retries and malformed authority remain failures;
these metadata retries do not replay training, checkpoint capture, restoration
hooks or Artifact computation. Independent Experiment workers may publish to the
same local Store under its normal publication and history CAS contracts.

`add_row(...)` validates an exact checkpoint and optional predecessor projection,
then returns an opaque row key. Supplying a callback occurrence key makes identical
retries idempotent; an omitted key generates a UUID and has no retry-identity
guarantee. `update_row(...)` merges ordered expected Artifact inputs/results and
supported scalar cells. It rejects conflicting immutable facts, replacement of a
completed result, reserved scalar names, and completed status without every expected
result. Pending or failed rows may become completed only after every expected result
is present.

Call `publish(repo=..., store=...)` after local row changes. It fresh-loads the
current history, reapplies idempotent changes, saves an immutable snapshot, and
CAS-advances the selected Store name, retrying stale writers at most eight times.
After a successful name CAS, cut-invalidated read-back retries only the metadata
read, without saving another snapshot or repeating that CAS. A genuinely changed
name still enters the existing stale-writer recovery path.
Failed publication preserves local queued changes and can leave a safe immutable
orphan snapshot. An enabled-index failure after the current-name CAS still raises:
the installed name remains authoritative, but does not prove acknowledged index
coverage. Repair the exact pending Store mutation before retrying publication.
`data` lazily imports pandas and returns a recursively detached
DataFrame: missing cells are `pd.NA`, explicit nulls are `None`, and arbitrarily
large integer facts remain integers. The authoritative payload is closed
`experiment_data.json` format `dryml-experiment-data` version 4. Earlier histories
and Experiment state records are rejected intact rather than converted. History
references do not retain private data forever; explicit state cleanup preserves
history and completed ordinary results while later materialization can report
unavailable state without recomputing work.

Use `ExperimentData.scalar_column(artifact, field=None)` when turning a configured
Artifact name and optional top-level scalar field into a history column. It escapes
backslashes and dots in components and rejects built-in history-field collisions.

`ExperimentDataError` is raised before local mutation when an association,
reference, row fact, scalar, status transition, or closed v4 codec payload violates
the history contract. It has no Store side effect. `TrainingObservation` is the
immutable typed safe-point value retained inside `TrainState`; its
`training_loss` property returns the window's weighted mean or `None` when no
successful update contributed. Constructing either type does not invoke a trainer,
load a checkpoint, or import an optional ML backend.

## Backend Wrappers

Backend wrappers adapt external model objects to DRYML semantics.

Examples include:

- TensorFlow wrappers and training functions
- PyTorch wrappers and training functions
- sklearn model wrappers
- XGBoost model wrappers
- statsmodels OLS and binary Logit wrappers

Backend wrappers should keep external runtime state in object state and keep stable configuration in definitions.

### Maintained CPU XGBoost

`dryml.models.xgb` exports passive `Model`, `ClassifierModel`, `RegressionModel`
and `BasicTraining` recipes. Native CPU gbtree/hist fitting uses detached
candidates and Models' one-shot accounting; call/probabilities are `(N,K)` float32,
classifier labels `(N,)` int64, and regression `(N,)` float32. Pure NumPy metadata,
explicit selected element lifting, foreign-spec rejection and exact retained
`xgboost1` UBJSON state use the existing Method/Data/Core ownership boundaries.
See [XGBoost](xgboost.md) for closed options, supported reader versions, failure
behavior, concurrency limitations and current qualification scope.

### Maintained CPU statsmodels

`dryml.models.statsmodels` exports passive `Model`, `RegressionModel`,
`ClassifierModel` and `BasicTraining`. OLS uses native pseudoinverse rank semantics;
binary Logit requires explicit Newton convergence and finite parameters. Both use
finite dense float64 copies, optional exactly-one prepended intercept, pure NumPy
metadata and guarded Method/Map selection. OLS predictions are `(N,)` float64;
Logit call/probabilities are `(N,2)` float64 with columns `[0,1]`, and labels are
`(N,)` int64 with threshold equality selecting 1. Complete version-bound native
Results and exact retained payload bytes belong to the `statsmodels1` codec.
Borrowed Results inspection retains training data on disk and duplicates native
Results/bytes in memory. See [statsmodels](statsmodels.md) for options, lifecycle,
scientific policy, inspection/state contracts and current bounded qualification.

### XGBoost and statsmodels: Native Characterization (U1)

Native-only reference tests remain in
`tests/models/test_xgb_models.py` and `tests/models/test_statsmodels_models.py`.
The maintained XGBoost API replaces the retired `Meta`/`Component` compute
integration, and statsmodels has its own backend namespace. Native evidence below,
by itself, does not qualify
DRYML Dataset, Method, Experiment, Repo, recovery, or worker integration.

On Linux x86-64, Python 3.12.13, CPU XGBoost 3.4.2, statsmodels 0.15.0,
NumPy 2.1.3, SciPy 1.18.0, pandas 3.0.5, and sklearn 1.9.0 (XGBoost only),
the seeded dense-array references establish:

| Reference | Observed held-out behavior | Native facts |
|---|---|---|
| XGBoost binary / multiclass | Accuracy 1.0000 / 0.9375; majority baselines 0.5625 / 0.4375 | `(N, K)` float32 probabilities, class columns `0..K-1`, `(N,)` int64 labels |
| XGBoost scalar regression | MSE 0.256744; constant baseline 11.263378 | `(N,)` float32 predictions |
| OLS, intercept off/on and duplicate columns | MSE approximately 0.000885; all below half the corresponding constant baseline | `(N,)` float64; pseudoinverse coefficients agree with NumPy least squares within `2e-15` |
| Binary Logit, intercept off/on | Accuracy 0.96875; majority baseline 0.578125 | Newton converges in 7 iterations; native positive-class probabilities agree with the logistic formula exactly on these fixtures |

XGBoost uses CPU `gbtree`/`hist`, 48 depth-three trees, one thread, seed zero,
and task-specific `binary:logistic`, `multi:softprob`, or `reg:squarederror`.
Training has 128 rows and held-out prediction has 64. NaN features are exercised;
infinite features and nonfinite regression targets fail natively. Native unfitted,
wrong-width, invalid class-vocabulary, and corrupt-payload failures are covered.
Classification quality must exceed majority accuracy by at least 0.10; regression
MSE must be below half the constant baseline, independently of reopen parity.

OLS uses 96 training rows and 64 held-out rows. Intercept-off passes the original
design; intercept-on prepends exactly one constant without detecting existing
constants. Duplicated features and constants retain native pseudoinverse/rank
semantics (including `SingularMatrixWarning`) with finite parameters. Logit uses
128 nonseparable training rows, Newton `maxiter=100`, `tol=1e-8`, `disp=False`,
and full convergence output. A one-iteration fit returns finite parameters with
`converged=False`: returning Results is insufficient acceptance evidence.
Perfect prediction raises with `raise_on_perfect_prediction=True` on that instance
only; a deterministic perfect starting prediction exercises this boundary without
claiming a universal separation detector. One-row native predictions retain the
batch axis. The reference class conversion uses `[1-p, p]`, columns `[0, 1]`,
float64 probabilities and int64 labels, with threshold equality selecting 1.
`missing='raise'` rejects NaN design/targets without dropping rows, but is **not**
a finite-parameter guard: OLS can return nonfinite coefficients for infinite
targets. The maintained statsmodels adapter validates both finite inputs and candidate parameters.

#### Native payload inventory and identity

XGBoost native `.ubj` files contain the learned model, feature/class facts exposed
by the sklearn interface, and its `scikit_learn` attribute. File and bytearray
loads reproduce predictions with measured maximum error zero (`1e-6` comparison
tolerance). Binary, multiclass, and regression payloads measured 36,051, 133,451,
and 53,163 bytes; save/load/save bytes matched on this stack. Model IO is not a
complete training-configuration snapshot: the wrapper metadata owns
task, original feature width, class order/dtypes, and compatibility facts.

Statsmodels `Results.save(..., remove_data=False)` writes one complete native
pickle. Live and restored Results retain `exog`, `endog`, `data.orig_exog`, and
`data.orig_endog`, coefficients, predictions, standard errors, covariance,
confidence intervals, likelihood, observation count, and summary inspection.
Saving does not remove live data or populate diagnostic caches in these cases.
Native save/load/save nevertheless **does not preserve bytes**: the OLS pickle
measured 8,502 then 8,597 bytes; Logit measured 6,348 then 6,421 bytes. Read-only
diagnostic inspection populated caches, producing 10,579 / 6,782 byte pickles,
while prediction and inspection semantics remained equal (`1e-8` tolerance).
These sizes are characterization facts, not portable format constants.

The `xgboost1` / `statsmodels1` codecs therefore encode accepted
native bytes plus canonical version-one metadata once and retain those exact
bytes for unchanged restored saves. Semantic equality or native reserialization
cannot replace exact checkpoint replay. Both codecs retain the accepted encoding.
Full Results **and** their retained payload bytes occupy workload-sized memory;
the pickle retains training arrays on disk too. Data removal is outside this
contract. Native Results inspection may populate nonsemantic caches; external
native mutation is outside the supported accepted-fit contract.

The reader policy is exact native, applicable sklearn, numerical-stack,
and Python major/minor matching. `dryml[xgboost]` and `dryml[statsmodels]` pin their
respective complete reader stacks in the backend documentation (currently
XGBoost 3.4.1, replacing the historical 3.4.2 candidate above); core's looser NumPy/pandas requirements
do not qualify other native combinations. Native use requires Python 3.12 even
though core supports Python >=3.10. Extras do not silently omit native packages on
other Python versions; successful dependency resolution alone is not native
qualification. Python patch/build/platform details are recorded, while the reader
gate uses major/minor. The above is one Linux native observation, not
cross-version or isolated Windows evidence. The [native CI contract](testing.md#native-estimator-qualification)
requires all four isolated cells to execute their assigned cases with zero skips.

Legacy source inspection found an archive member `model.text`, temporary `.text`
files, eager `xgboost` import, and retired `load_compute_imp`/`save_compute_imp`
hooks. The maintained adapter rejects rather than migrates this format. Core hooks are
additive: every class-local state hook in the MRO receives the unchanged codec.
`Pickleable` contributes `heavy.pkl` independently, so native-codec wrappers
use `Serializable` without inheriting automatic native-object pickling.
Existing `tests/core/test_state_codec_hooks.py` owns the additive-hook regression;
it is reused rather than duplicated. Legacy rejection, malformed metadata,
candidate-first installation, and core restore invalidation are now exercised
for both adapters. Experiment/recovery/worker evidence is described above;
the four isolated platform cells passed at the revision recorded in
[Testing](testing.md#required-hosted-cells). This rollout does
not automatically close issue #38 or broaden sklearn, Data, Method, ExperimentData,
TrainState, or Store formats.

### Experimental JAX Models

`dryml.models.jax.Model` is an **experimental** functional wrapper. Its
constructor records separate explicit `F(...)`/`FactorySpec` `init_fn` and
`apply_fn`, authored initializer arguments/keywords, an exact integer `seed`,
and an explicit `output_spec`; constructor spelling may change in a future
release. After JAX runtime admission, the initializer receives a distinct
initialization key followed by the authored arguments and returns exactly
`(parameters, mutable_state)`. The retained model RNG is split from that key.
The apply function receives `(parameters, mutable_state, rng_state, input_tree,
training_bool)` and returns exactly `(predictions, candidate_mutable_state,
candidate_next_rng)`. It does not update parameters or optimizer slots.

Public raw, selected-batched, selected-element, `Map`, and same-backend
`AutoEncoder` calls return only predictions. They evaluate a state snapshot and
discard candidate mutable/RNG changes, including after a failure or retry.
DRYML never runs a fabricated forward call to infer the explicit output
specification. Functional state supports plain dict/list/tuple trees of
`jax.Array` leaves; malformed candidate topology, dtype, shape, or typed-key
continuations fail before installation. `trainable_mask` is retained definition
configuration and is reapplied to restored current parameters. Training preserves
every false-mask parameter leaf exactly after the Optax candidate, including a
parameter-dependent transformation such as decoupled weight decay. Functional
models with shared parameter leaves are supported for inference, measurement, and
persistence, but are rejected before optimizer binding because this experimental
trainer does not claim shared-gradient semantics. Parameter measurement excludes
mutable state, RNG, and optimizer slots.

`dryml.models.jax.Optimizer` is also **experimental**. Its constructor records
only an Optax `F(...)` recipe and does not import Optax, create a transformation,
or allocate slots. The training-facing `bind(model)` seam reconstructs the recipe and
initializes slots on first training use against current model parameters. It
retains factory identity and parameter-template evidence, rejects incompatible
later binding before update, and restores slots only after the matching model
template is bound. Live transformations are never persisted. Inference-only
Model construction and loading therefore do not require Optax. Experimental
`TrainFunction` owns only behavior-continuation state; concrete `Training`
supplies the loop. `pure_training_transition(...)` returns candidates without
installing them so a future loop can coordinate owners at its eager commit
boundary.

`dryml.models.jax.NNXModel` (also `FlaxModel`) is the first-class experimental
Flax NNX adapter sharing that candidate seam. Its explicit module factory and
authored dimensions/configuration are rebuilt during load, must not provide the
reserved `rngs` keyword, and receive wrapper-owned `nnx.Rngs` only after runtime
admission. It partitions `Param` variables from remaining mutable/module-RNG
state, not a live NNX GraphDef or device object. The separate external model RNG
is split away from construction and remains distinct from module RNG streams.
Prediction and training candidates explicitly copy NNX Variables when merging
module state, so Flax's shared-variable default cannot mutate the live owner
before candidate installation. Public prediction discards candidate BatchNorm, dropout,
and external-RNG changes rather than mutating authoritative state.

`dryml.models.jax.Training` is the matching **experimental** Dataset-owned
trainer for functional `Model` and `NNXModel`. Construct it with an experimental
`Optimizer`, a definition-compatible scalar mean-loss callable (or an `F(...)`
factory returning one), and a nonnegative epoch count. It accepts no selection,
batching, shuffle, path, or trainer-owned data controls: its Experiment must
provide canonical explicitly batched `(inputs, targets)` Datasets. The trainer
plans its JAX handoffs once, then consumes the closeable JAX-native prepared
iterator without applying another batch or shuffle. Finite sources retain short
final batches and account their actual example count; infinite sources require an
authored finite bound. Unknown finite sources are supported only without DRYML
safe-point callbacks.

Zero requested epochs validate the Experiment's declared Dataset/callback inputs
and complete the retained invocation lifecycle without preparing or opening a
source, applying a model, importing/binding Optax, allocating slots, or updating
owners. Prepared `Batch`, `Map`, and `Unbatch` pipelines forward their logical
epoch to an enclosed seed-aware `Take(...)` boundary; `Take` retains strict
exhaustion, fixed-prefix, and zero-acquisition behavior. Ordinary non-epoch-aware
Dataset pipelines retain their normal fresh traversal per epoch.

Training acquires the input update reservation before reading Model parameters,
mutable state, RNG, or Optimizer slots. Inside that reservation, native arguments
with a committed anchor whose existing shardings agree on one device receive
explicit placement before the JIT call; already committed arrays pass through
unchanged. Entirely uncommitted arguments and missing, mixed or multi-device
placement retain ordinary JAX inference, including `jax.default_device` policy.
This prevents a placement-only second specialization when committed prepared
batches make the first candidate committed. Placement retains dtype, weak type,
typed-key implementation, and device/sharding choice; repeated leaf references share one
placement result within that call. Host-backed restored typed keys use the same
single-device placement, preserving their bits and implementation.
No placement evidence or candidate arrays are cached across updates or callbacks.
It holds that reservation while computing the pure JITted parameter-only
gradient/Optax candidate, waiting for its arrays,
validating state, and eagerly installing all owner state and TrainState accounting
together. Concurrent updates sharing a Model fail explicitly on contention before
computing a stale candidate. Pure pre-installation failures leave unchanged owners
valid; failed installation repair invalidates affected owners. Callbacks and managed
checkpoints run only after that accepted transition and reservation release, so a
callback/publication failure retains the truthful update. An interruption during
the bounded transition repairs the prior Model, Optimizer, TrainFunction, and
progress state before it propagates. Resume reopens the same logical Dataset epoch
and skips only accepted yielded batches; a seed-aware `GeneratorDataset` under
`Take` therefore retains its selected epoch seed while resuming. Validation is
snapshot-only: candidate mutable state and RNG are always discarded. JAX Training
does not yet support general trainer metrics or arbitrary native callbacks. Its
invocation telemetry is limited to the host-side mapping contract above. Its
saved `EarlyStoppingTraining` specialization supports only completed
training/validation loss facts under the managed contract above; no broader
callback or metric API is implied.

Every JAX owner writes a versioned host-array envelope and validates its complete
runtime topology, path structure, shared-leaf topology, dtype, shape, typed-key
implementation, and factory identity before installation. Parameters alone are
counted by `Model.parameter_counts()` and `dryml.jax.measurements`. A failed
graph restore is invalidated by the normal Store restore boundary and must be
loaded again as a fresh exact graph.

## Sequential Layer Factories

TensorFlow Keras and PyTorch `Sequential` models require explicit layer
factories. Import `F` from `dryml` (or `dryml.core`); it is the same
`FactorySpec` class and records an inert, call-shaped construction recipe. The
backend resolves short layer names only when it constructs the model.

```python
from dryml import F
from dryml.models.tf import Sequential

model = Sequential(layer_defs=[
    F("Flatten"),
    F("Dense", 32, activation="relu"),
    F("Dense", 10),
])
```

The outer `layer_defs` container may be a list or tuple, but every element must
be an `F(...)` or `FactorySpec(...)` value. Bare strings and tuple/list layer
shorthand are rejected. Factory construction preserves supplied positional and
keyword arguments without inspecting target signatures, inserting defaults, or
persisting a backend namespace; target resolution and constructor errors remain
visible when the Sequential model is constructed.

This is deliberately different from Object construction, whose canonical CDef
uses bound constructor parameters and declared defaults. Factory identity is the
supplied call recipe: `F("Dense", 32)` is not normalized into
`F("Dense", units=32)` and does not capture omitted defaults. A later backend
default change can therefore alter construction from the unchanged declaration.
`FactorySpec.coerce(...)` remains an independently invoked conversion utility;
Sequential never performs that conversion implicitly.

For migration only, an old layer declaration such as
`[("Dense", 32, {"activation": "relu"})]` becomes
`[F("Dense", 32, activation="relu")]`. The former is no longer accepted by
Sequential; the outer layer sequence remains unchanged.

## Train State

`TrainState` records coarse training lifecycle state. Use it to distinguish untrained, trained, and related phases where supported by the training API.

## Common Pattern

```python
from dryml.core import Repo

repo = Repo()

# model, dataset, and trainer are DRYML objects.
experiment = Experiment(
    model=model,
    train_data=train_dataset,
    train_fn=train_fn,
    checkpoint_every_steps=32,
    repo=repo,
)

repo.save_object(experiment)
```

`Experiment(..., checkpoint_every_steps=...)` accepts a positive exact integer
for intermediate optimizer-step checkpoints, or `None` (the default) for
terminal-only checkpointing. The terminal checkpoint and its Artifact evaluation
always occur. Invalid cadence values fail during construction before model or
training state mutation. Exact constructor signatures vary by model and
experiment class. Prefer backend-specific docs and docstrings for detailed
parameters.

## Evaluation Results

Metric factories return inert Artifact Folds rather than training-history scalars.
Their Dataset and Model inputs are retained as non-materializing references, so a
direct managed call or supported same-host worker materializes them only for
compute. The completed metric's exact StateRef restores its lightweight result
without reloading that model or Dataset; recomputation still requires the selected
input authority. Factories neither start a backend, download data, nor provision a
Ray target.

## Common Pitfalls

- Do not put trained weights in definitions.
- Keep backend handles out of stable identity unless they are intentionally part of configuration.
- Make input/output specs explicit when automatic inference is ambiguous.
- Use contexts when backend execution requires specific resources.

## Related Docs

- [Methods](methods.md)
- [Tensor Specs](tensor_specs.md)
- [Data API](data.md)
- [Contexts](context.md)
- [Artifacts API](artifacts.md)
