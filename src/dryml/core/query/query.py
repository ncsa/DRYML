"""Immutable Query V3 identity expressions and typed occurrence traversal.

Plans declare compatible execution policies; each terminal's SourceCapture owns
effective controls, detached authority, and cumulative verification admissions.
Terminals retain every producer/scope presentation before destination coalescing.
Auto recovery belongs only to actual index consumers; explicit cycles precede
fresh evaluation cuts, with started maintenance work charged even on failure.
True intent is a process-local shared one-shot request; bindings preserve operand
lineage while requests retain only compatible completion and attempt outcomes.
Absent optional indexes create neither maintenance scan obligations nor completion.
Terminals expose authority, budget, and cardinality failures rather than partial
answers. Evaluation may read records and refresh permitted derived indexes but
never constructs Objects, reads state payloads, or changes Store authority.
Explicit iterators start on first advancement and retain detached captures, not
Store fences or SQLite views, between incremental matches or traversal steps.
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from functools import cmp_to_key
import os
import threading
from typing import Any, Generator, TYPE_CHECKING

from ..canonical import matching_container_family
from ..definition import ConcreteDefinition, Definition, selector_match
from ..freeze import FrozenDict
from ..links import DefLink
from ..object import Object
from ..params import Match
from ..quoted import QuotedDef, SelectorSpec
from ..selector import Selector
from ..symbol import maybe_symbol_ref, resolve_symbol
from ..utils.types import is_nonclass_callable
from .model import (
    ClassMatchPolicy,
    QueryDomainError,
    QueryExplanation,
    QueryCardinalityError,
    QueryIndexUnavailable,
    QueryStats,
    RefreshPolicy,
)
from .path import (
    DefinitionPath,
    Kwarg,
    Parameter,
    QueryPathError,
    iter_value_edges,
)
if TYPE_CHECKING:
    from .identity import IdentitySet, OccurrenceSet


_DEFAULT_GENERATOR_WITNESS_LIMIT = 65_536


def _iterator_owner():
    """Identify the process and thread that started a streaming terminal."""
    return os.getpid(), threading.current_thread()


class _RefreshAttempt:
    """One cohort's process-local outcome, retained exactly by its joined callers."""

    def __init__(self):
        self.owner = threading.get_ident()
        self.condition = threading.Condition()
        self.done = False
        self.failure = None

    def finish(self, failure):
        with self.condition:
            if not self.done:
                self.failure = failure
                self.done = True
            self.condition.notify_all()

    def wait(self):
        from .model import QueryIndexBusy, QueryIndexError

        if self.owner == threading.get_ident():
            raise QueryIndexBusy("Query refresh reentrancy into its own in-flight request.")
        with self.condition:
            self.condition.wait_for(lambda: self.done)
            if self.failure is not None:
                raise QueryIndexError(
                    f"Joined query refresh owner {self.failure}; retry in a later terminal."
                ) from None


class _RefreshRequest:
    """Ephemeral synchronization and compatible target completion, never facts."""

    def __init__(self):
        self._pid = os.getpid()
        self._lock = threading.Lock()
        self.completed = {}
        self.in_flight = {}

    def _process_lock(self):
        pid = os.getpid()
        if self._pid != pid:
            self._lock = threading.Lock()
            self.completed = {}
            self.in_flight = {}
            self._pid = pid
        return self._lock

    def completed_domain(self, domain):
        """Avoid opening pending targets under prohibited scans; not a reuse proof."""
        with self._process_lock():
            return any(item.authority_domain == domain for item in self.completed.values())

    def check(self, descriptor):
        """Check under the request lock, including exact in-flight compatibility."""
        from .model import QueryIndexIncompatible

        previous = self.completed.get(descriptor.destination)
        flight = self.in_flight.get(descriptor.destination)
        if previous is None and flight is not None:
            previous = flight[0]
        if previous is not None and previous != descriptor:
            raise QueryIndexIncompatible("Query refresh target compatibility changed within a request.")


@dataclass(frozen=True, slots=True, eq=False)
class _RefreshBinding:
    """Bind intent to an immutable producer expression or authority scope."""

    request: _RefreshRequest
    scope: object
    producer: bool = False


def _refresh_target(target, requests, capture):
    """Join exact older outcomes, then own at most one remaining pending cohort."""
    descriptor = target.descriptor
    destination = descriptor.destination
    requests = tuple(sorted(set(requests), key=id))
    owned = None
    claimed = ()
    try:
        while True:
            with ExitStack() as locks:
                for request in requests:
                    locks.enter_context(request._process_lock())
                    request.check(descriptor)
                pending = tuple(request for request in requests if destination not in request.completed)
                if not pending:
                    capture.record_refresh_action("reused")
                    return
                flights = tuple(dict.fromkeys(
                    request.in_flight[destination][1] for request in pending
                    if destination in request.in_flight
                ))
                if any(attempt.owner == threading.get_ident() for attempt in flights):
                    from .model import QueryIndexBusy

                    raise QueryIndexBusy("Query refresh reentrancy into its own in-flight request.")
                if not flights:
                    owned = _RefreshAttempt()
                    claimed = pending
                    for request in claimed:
                        request.in_flight[destination] = (descriptor, owned)
            if flights:
                for attempt in flights:
                    attempt.wait()
                capture.record_refresh_action("waited")
                continue
            stats = QueryStats()
            try:
                if getattr(target.index, "_store_projection", False):
                    target.index.refresh(True, stats=stats, scan_admission=capture.require_scan)
                else:
                    target.index.refresh(True, stats=stats)
            finally:
                capture.merge_maintenance_stats(stats)
            with ExitStack() as locks:
                for request in claimed:
                    locks.enter_context(request._process_lock())
                for request in claimed:
                    request.completed[destination] = descriptor
                    del request.in_flight[destination]
                owned.finish(None)
            break
    except BaseException as error:
        if owned is not None:
            with ExitStack() as locks:
                for request in claimed:
                    locks.enter_context(request._process_lock())
                with owned.condition:
                    published = owned.done
                if not published:
                    for request in claimed:
                        request.completed.pop(destination, None)
                        if request.in_flight.get(destination, (None, None))[1] is owned:
                            del request.in_flight[destination]
                # Published outcomes are immutable; repeat notification in case
                # interruption crossed publication but preceded notify_all.
                # Never retain exceptions/tracebacks that could retain cuts.
                owned.finish("failed" if isinstance(error, Exception) else "interrupted")
        raise


def _query_match(
    selector, target, *, strict: bool, class_match: ClassMatchPolicy
) -> bool:
    """Query-layer verifier: selector semantics plus exact ConcreteDefinition anchors."""
    if isinstance(selector, Object):
        selector = selector.definition
    if isinstance(target, Object):
        target = target.definition
    if isinstance(selector, Selector):
        selector = selector.root

    from ..node import Node
    from ..selector import QueryPredicate
    if isinstance(selector, (Node, QueryPredicate)):
        from .node_pattern import _PreparedPredicate
        return _PreparedPredicate(QueryPredicate(selector), strict=strict,
                                  class_match=class_match).matches(target)

    from ..cdef_graph import EdgeKind

    if (
        isinstance(selector, DefLink)
        and selector.kind is EdgeKind.REF
        and isinstance(selector.target, (QuotedDef, SelectorSpec))
    ):
        selector = selector.target
    if (
        isinstance(target, DefLink)
        and target.kind is EdgeKind.REF
        and isinstance(target.target, (QuotedDef, SelectorSpec))
    ):
        target = target.target

    if isinstance(selector, ConcreteDefinition):
        return isinstance(target, ConcreteDefinition) and selector.graph_equal(target)

    from ..factory import FactorySpec

    if isinstance(selector, FactorySpec):
        return _query_match_factory(
            selector, target, strict=strict, class_match=class_match
        )

    if isinstance(selector, DefLink):
        if selector.kind is EdgeKind.MATERIALIZE:
            target_value = (
                target.target
                if isinstance(target, DefLink) and target.kind is EdgeKind.MATERIALIZE
                else target
            )
            return _query_match(
                selector.target, target_value, strict=strict, class_match=class_match
            )
        if selector.kind is EdgeKind.REF:
            if not isinstance(target, DefLink) or target.kind is not EdgeKind.REF:
                return False
            return _query_match(
                selector.target, target.target, strict=strict, class_match=class_match
            )
        return False

    quoted_types = (QuotedDef, SelectorSpec)
    quoted_match_types = (QuotedDef, SelectorSpec, Selector, Definition)
    if isinstance(selector, quoted_types) or isinstance(target, quoted_types):
        if (
                not isinstance(selector, quoted_match_types)
                or not isinstance(target, quoted_match_types)):
            return False
        sel_value = (
            selector.value if isinstance(selector, QuotedDef)
            else selector.selector if isinstance(selector, SelectorSpec) else selector
        )
        tgt_value = (
            target.value
            if isinstance(target, QuotedDef)
            else target.selector if isinstance(target, SelectorSpec) else target
        )
        if isinstance(sel_value, Selector):
            sel_value = sel_value.root
        if isinstance(tgt_value, Selector):
            tgt_value = tgt_value.root
        return _query_match(
            sel_value, tgt_value, strict=strict, class_match=class_match
        )

    if isinstance(selector, Match):
        return selector.matches(target, present=True)

    if isinstance(selector, Definition):
        if not isinstance(target, (Definition, ConcreteDefinition)):
            return False
        if selector.cls is not None:
            if not _query_match_class(
                selector.cls, target.cls, strict=strict, class_match=class_match
            ):
                return False
        if isinstance(target, ConcreteDefinition):
            # V2 identities persist semantic names rather than a particular
            # positional/keyword call spelling.  Partial binding deliberately
            # omits defaults, so only supplied parameters constrain matching.
            try:
                selector_parameters = selector.parameters
            except TypeError:
                # Missing/Present selectors may intentionally mention a
                # parameter absent from the live constructor. Bind the known
                # portion, then retain those structural absence constraints.
                from ..bound_args import _constructor_signature, bind_partial_arguments

                if selector.cls is None or not isinstance(selector.cls, type):
                    raise
                signature = _constructor_signature(selector.cls)
                known_kwargs = {
                    name: value
                    for name, value in selector.kwargs.items()
                    if name in signature.parameters
                }
                unknown_kwargs = {
                    name: value
                    for name, value in selector.kwargs.items()
                    if name not in signature.parameters
                }
                args = () if selector.args is None else tuple(selector.args)
                bound = bind_partial_arguments(selector.cls, args, known_kwargs)
                selector_parameters = dict(bound.items())
                selector_parameters.update(unknown_kwargs)
            for name, child in selector_parameters.items():
                if name not in target.parameters:
                    if isinstance(child, Match) and child.matches(None, present=False):
                        continue
                    return False
                if not _query_match(
                    child,
                    target.parameters[name],
                    strict=strict,
                    class_match=class_match,
                ):
                    return False
            return True
        from ..categorical import _is_prepared_selector_definition, _semantic_parameters

        if _is_prepared_selector_definition(selector):
            target_parameters = _semantic_parameters(target)
            for name, child in selector.parameters.items():
                if name not in target_parameters:
                    if isinstance(child, Match) and child.matches(None, present=False):
                        continue
                    return False
                if not _query_match(
                    child,
                    target_parameters[name],
                    strict=strict,
                    class_match=class_match,
                ):
                    return False
            return True
        if selector.args is not None:
            if target.args is None:
                return False
            if not _query_match(
                selector.args, target.args, strict=strict, class_match=class_match
            ):
                return False
        for key, child in selector.kwargs.items():
            if key not in target.kwargs:
                if isinstance(child, Match) and child.matches(None, present=False):
                    continue
                return False
            if not _query_match(
                child, target.kwargs[key], strict=strict, class_match=class_match
            ):
                return False
        return True

    if isinstance(selector, (dict, FrozenDict)):
        if not isinstance(target, (dict, FrozenDict)):
            return False
        for key, child in selector.items():
            if key not in target:
                if isinstance(child, Match) and child.matches(None, present=False):
                    continue
                return False
            if not _query_match(
                child, target[key], strict=strict, class_match=class_match
            ):
                return False
        return True

    family = matching_container_family(selector, target)
    if family in {"list", "tuple"}:
        if len(selector) != len(target):
            return False
        return all(
            _query_match(sel_child, tgt_child, strict=strict, class_match=class_match)
            for sel_child, tgt_child in zip(selector, target)
        )

    if family == "set":
        return _unordered_match(
            selector,
            target,
            lambda sel_child, tgt_child: _query_match(
            sel_child,
            tgt_child,
            strict=strict,
            class_match=class_match,
            ),
        )

    return _query_match_leaf(selector, target, strict=strict, class_match=class_match)


def _query_match_factory(
    selector, target, *, strict: bool, class_match: ClassMatchPolicy
) -> bool:
    """Verify exact or Match-bearing partial FactorySpec call patterns."""

    from ..factory import FactorySpec, _contains_match

    if not isinstance(target, FactorySpec):
        return False
    if not _query_match(
        selector.target, target.target, strict=strict, class_match=class_match
    ):
        return False
    if len(selector.args) != len(target.args):
        return False
    if not all(
        _query_match(left, right, strict=strict, class_match=class_match)
        for left, right in zip(selector.args, target.args)
    ):
        return False

    is_pattern = _contains_match(selector)
    if not is_pattern and tuple(selector.kwargs) != tuple(target.kwargs):
        return False
    return all(
        key in target.kwargs
        and _query_match(
            value, target.kwargs[key], strict=strict, class_match=class_match
        )
        for key, value in selector.kwargs.items()
    )


def _query_match_class(
    selector, target, *, strict: bool, class_match: ClassMatchPolicy
) -> bool:
    selector_ref = maybe_symbol_ref(selector, functions=False)
    target_ref = maybe_symbol_ref(target, functions=False)
    if selector_ref is not None and target_ref is not None:
        if selector_ref == target_ref:
            return True
        if strict or class_match == "exact":
            return False
        try:
            selector_obj = resolve_symbol(selector_ref)
            target_obj = resolve_symbol(target_ref)
        except Exception:
            return False
        if isinstance(selector_obj, type) and isinstance(target_obj, type):
            return issubclass(target_obj, selector_obj)
        return False

    if isinstance(selector, type) and isinstance(target, type):
        if strict or class_match == "exact":
            return selector is target
        return issubclass(target, selector)

    return _query_match_leaf(selector, target, strict=strict, class_match=class_match)


def _query_match_leaf(
    selector, target, *, strict: bool, class_match: ClassMatchPolicy
) -> bool:
    if is_nonclass_callable(selector):
        if strict:
            raise TypeError(
                "Callable selectors are not allowed in strict query matching."
            )
        return bool(selector(target))

    selector_ref = maybe_symbol_ref(selector, functions=False)
    target_ref = maybe_symbol_ref(target, functions=False)
    if selector_ref is not None and target_ref is not None:
        if selector_ref == target_ref:
            return True
        if strict or class_match == "exact":
            return False
        try:
            selector_obj = resolve_symbol(selector_ref)
            target_obj = resolve_symbol(target_ref)
        except Exception:
            return False
        if isinstance(selector_obj, type) and isinstance(target_obj, type):
            return issubclass(target_obj, selector_obj)
        return False

    try:
        return selector_match(selector, target, strict=strict)
    except TypeError:
        return False


def _unordered_match(selector_values, target_values, edge_predicate) -> bool:
    selector_list = list(selector_values)
    target_list = list(target_values)
    if len(selector_list) != len(target_list):
        return False

    edges = [
        [idx for idx, tgt in enumerate(target_list) if edge_predicate(sel, tgt)]
        for sel in selector_list
    ]
    order = sorted(range(len(selector_list)), key=lambda idx: len(edges[idx]))
    matched_to_selector: dict[int, int] = {}

    def augment(sel_idx: int, seen: set[int]) -> bool:
        for tgt_idx in edges[sel_idx]:
            if tgt_idx in seen:
                continue
            seen.add(tgt_idx)
            if tgt_idx not in matched_to_selector or augment(
                matched_to_selector[tgt_idx], seen
            ):
                matched_to_selector[tgt_idx] = sel_idx
                return True
        return False

    for sel_idx in order:
        if not augment(sel_idx, set()):
            return False
    return True


def _projection_origin_paths(
        projected: Any,
        source: Any,
        origins: Any,
) -> dict[DefinitionPath, tuple[DefinitionPath | None, Any]]:
    """Map each projected occurrence to its exact preceding source occurrence.

    The map follows the transformation itself instead of matching values. This
    keeps distinct aliases, interned scalars, and changed set-member addresses
    separate while a query composes multiple projections.
    """

    from ..categorical import _is_prepared_selector_definition, _semantic_parameters

    paths: dict[DefinitionPath, tuple[DefinitionPath | None, Any]] = {}
    active: set[tuple[int, int]] = set()

    def source_parameter_path(value: Any, name: str) -> DefinitionPath | None:
        if isinstance(value, ConcreteDefinition):
            return DefinitionPath((Parameter(name),))
        if _is_prepared_selector_definition(value):
            return DefinitionPath((Kwarg(name),))
        # Authored calls can synthesize positional and variadic semantic
        # buckets, so only the value itself is authoritative at this boundary.
        return None

    def source_edge_path(value: Any, child: Any) -> DefinitionPath:
        matches = [
            edge.segment for edge in iter_value_edges(value) if edge.value is child
        ]
        if len(matches) != 1:
            raise QueryPathError(
                "Semantic projection lost an exact source occurrence correspondence."
            )
        return DefinitionPath((matches[0],))

    def visit(
            projected_value: Any,
            source_value: Any,
            projected_path: DefinitionPath,
        source_path: DefinitionPath | None,
    ) -> None:
        paths[projected_path] = (source_path, source_value)
        projected_edges = iter_value_edges(projected_value)
        if not projected_edges:
            return
        key = (id(projected_value), id(source_value))
        if key in active:
            raise QueryPathError(
                "Cycle while recording semantic query projection origins."
            )
        active.add(key)
        try:
            if _is_prepared_selector_definition(projected_value):
                if not isinstance(source_value, (Definition, ConcreteDefinition)):
                    raise QueryPathError(
                        "Semantic projection has no definition source for prepared parameters."
                    )
                source_parameters = _semantic_parameters(source_value)
                for edge in projected_edges:
                    if (
                        not isinstance(edge.segment, Kwarg)
                        or edge.segment.name not in source_parameters
                    ):
                        raise QueryPathError(
                            "Semantic projection lost a prepared parameter source."
                        )
                    relative_source_path = source_parameter_path(
                        source_value,
                        edge.segment.name,
                    )
                    child_source_path = (
                        None
                        if source_path is None or relative_source_path is None
                        else source_path.join(relative_source_path)
                    )
                    visit(
                        edge.value,
                        source_parameters[edge.segment.name],
                        projected_path.child(edge.segment),
                        child_source_path,
                    )
                return

            member_origins = origins.set_members.get(id(projected_value))
            if member_origins is not None:
                for edge in projected_edges:
                    matches = [
                        source_member
                        for projected_member, source_member in member_origins
                        if projected_member is edge.value
                    ]
                    if len(matches) != 1:
                        raise QueryPathError(
                            "Semantic projection lost a transformed set-member correspondence."
                        )
                    relative_source_path = source_edge_path(source_value, matches[0])
                    visit(
                        edge.value,
                        matches[0],
                        projected_path.child(edge.segment),
                        (
                            None
                            if source_path is None
                            else source_path.join(relative_source_path)
                        ),
                    )
                return

            source_edges = {
                edge.segment: edge for edge in iter_value_edges(source_value)
            }
            for edge in projected_edges:
                source_edge = source_edges.get(edge.segment)
                if source_edge is None:
                    raise QueryPathError(
                        "Semantic projection changed an occurrence without recording its source."
                    )
                visit(
                    edge.value,
                    source_edge.value,
                    projected_path.child(edge.segment),
                    None if source_path is None else source_path.child(edge.segment),
                )
        finally:
            active.remove(key)

    visit(projected, source, DefinitionPath(), DefinitionPath())
    return paths


@dataclass(frozen=True, slots=True)
class _V3Restriction:
    """One immutable V3 membership restriction and its bound authority scope."""

    kind: str
    value: Any
    scope: Any | None = None
    prepared: Any = field(default=None, compare=False, repr=False)

    def __post_init__(self):
        if self.kind != "sel":
            return
        from ..node import Node
        from ..definition import ConcreteDefinition
        from ..node import _as_node_view
        from ..selector import QueryPredicate
        from ..generator import GeneratorSelector
        from .node_pattern import _PreparedPredicate
        selector = self.value
        if isinstance(selector, Selector):
            if isinstance(selector.root, (Node, ConcreteDefinition)):
                object.__setattr__(self, "prepared", _PreparedPredicate(
                    QueryPredicate(_as_node_view(selector.root)), strict=selector.strict, class_match=selector.cls_policy))
        elif isinstance(selector, (Node, QueryPredicate, GeneratorSelector)):
            object.__setattr__(self, "prepared", _PreparedPredicate(QueryPredicate(selector)))
        elif isinstance(selector, ConcreteDefinition):
            object.__setattr__(self, "prepared", _PreparedPredicate(QueryPredicate(_as_node_view(selector)), strict=True, class_match="exact"))


def _same_v3_scope(left, right) -> bool:
    """Return whether two defaults name the same authority object, not a key."""

    if left is None or right is None:
        return False
    from .source import RepoSource, StoreSource

    return (
        isinstance(left, StoreSource)
        and isinstance(right, StoreSource)
        and left.store is right.store
    ) or (
        isinstance(left, RepoSource)
        and isinstance(right, RepoSource)
        and left.repo is right.repo
        and left.weak == right.weak
    )


def _bounded_identity_entries(entries, limit: int):
    """Retain only the canonical prefix without sorting the whole result domain."""

    selected = []
    for key, entry in entries.items():
        _retain_bounded_identity_entry(selected, key, entry, limit)
    return {key: entry for key, entry in selected}


def _retain_bounded_identity_entry(selected, key, entry, limit: int) -> None:
    """Insert one candidate into a small canonical-prefix selection buffer."""

    if limit == 0:
        return
    selected.append((key, entry))
    selected.sort(key=cmp_to_key(_compare_bounded_identity_entries))
    if len(selected) > limit:
        selected.pop()


def _compare_bounded_identity_entries(left, right) -> int:
    """Use canonical graph encodings only for colliding identity digests."""

    from .identity import _canonical_tie

    left_key, right_key = left[0], right[0]
    left_prefix = (left_key.kind, left_key.digest)
    right_prefix = (right_key.kind, right_key.digest)
    if left_prefix != right_prefix:
        return -1 if left_prefix < right_prefix else 1
    left_tie = _canonical_tie(left_key._value)
    right_tie = _canonical_tie(right_key._value)
    return (left_tie > right_tie) - (left_tie < right_tie)


def _compare_bounded_occurrences(left, right) -> int:
    """Compare typed occurrence keys, encoding roots only on digest ties."""

    from .identity import _occurrence_path_key

    left_key, right_key = left[0], right[0]
    first, second = left_key.owner, right_key.owner
    prefix_a, prefix_b = (first.kind, first.digest), (second.kind, second.digest)
    if prefix_a != prefix_b:
        return -1 if prefix_a < prefix_b else 1
    if first._value is not second._value and first.sort_key != second.sort_key:
        return -1 if first.sort_key < second.sort_key else 1
    path_a, path_b = _occurrence_path_key(left_key.path), _occurrence_path_key(right_key.path)
    if path_a != path_b:
        return -1 if path_a < path_b else 1
    first, second = left_key.target, right_key.target
    prefix_a, prefix_b = (first.kind, first.digest), (second.kind, second.digest)
    if prefix_a != prefix_b:
        return -1 if prefix_a < prefix_b else 1
    if first._value is second._value:
        return 0
    return (first.sort_key > second.sort_key) - (first.sort_key < second.sort_key)


@dataclass(frozen=True, slots=True)
class _AlgebraSource:
    """Deferred identity algebra whose operands share one terminal capture."""

    left: "IdentityQuery"
    right: "IdentityQuery"
    operation: str

    def __post_init__(self) -> None:
        if self.operation not in {"union", "intersection"}:
            raise ValueError("Query V3 algebra operation is unsupported.")


def union(left, right, *others):
    """Combine fixed and live identity universes without assigning a new scope.

    Args:
        left: IdentityQuery or IdentitySet supplying initial members.
        right: Second IdentityQuery or IdentitySet operand.
        *others: Additional identity operands, evaluated in the supplied order.

    Returns:
        A fixed IdentitySet when all operands are fixed; otherwise a deferred
        IdentityQuery that merges complete identities and detached evidence.

    Raises:
        TypeError: If any operand is not an identity query or fixed set.

    Side Effects:
        Fixed-only combinations never read a source; source-backed queries
        remain unevaluated until an explicit terminal.
    """

    from .identity import IdentitySet

    result = left
    for other in (right, *others):
        if isinstance(result, IdentitySet):
            result = result.union(other) if isinstance(other, IdentitySet) else result.query().union(other)
        elif isinstance(result, IdentityQuery):
            result = result.union(other)
        else:
            raise TypeError("Query V3 union requires identity queries or fixed sets.")
    return result


def intersection(left, right, *others):
    """Intersect fixed and live identity universes under the algebra scope rules.

    Args:
        left: Initial IdentityQuery or IdentitySet.
        right: Second identity operand.
        *others: Additional operands evaluated in order.

    Returns:
        A source-free IdentitySet for fixed-only operands, otherwise a deferred
        IdentityQuery with conservative default authority.

    Raises:
        TypeError: If an operand is not an identity query or fixed set.

    Side Effects:
        No source access occurs until a query terminal; fixed-only work stays
        detached from Stores.
    """

    from .identity import IdentitySet

    result = left
    for other in (right, *others):
        if isinstance(result, IdentitySet):
            result = result.intersection(other) if isinstance(other, IdentitySet) else result.query().intersection(other)
        elif isinstance(result, IdentityQuery):
            result = result.intersection(other)
        else:
            raise TypeError("Query V3 intersection requires identity queries or fixed sets.")
    return result


@dataclass(frozen=True, slots=True)
class IdentityQuery:
    """Compose deferred restrictions over complete CDef and reference identities.

    Instances come from :meth:`dryml.core.Repo.query`, :meth:`Store.query`, or a
    fixed :class:`IdentitySet`. Restriction methods return immutable plans; an
    explicit terminal captures required Store facts once and returns an
    :class:`IdentitySet`, closeable iterator, or scalar identity. Query evaluation
    reads no payloads and never constructs Objects, allocates ObjectIds, writes
    authority, observes host state, or executes workloads.

    The terminal's outer controls govern producers, external restriction scopes,
    algebra, closure, occurrence targets, and projections. Algebra operands must
    declare compatible policies before composition; a later explicit override
    governs the whole expression. SourceCapture retains cumulative admission work
    across cut replacement and retry, separately from scan and page IO.
    Pending True/always cycles precede fresh evaluation; auto recovers only actual
    index consumers. Conflicting visible destination ownership/configuration raises
    QueryIndexIncompatible before maintenance, configured explicit unavailability
    raises QueryIndexUnavailable, and scan controls apply even to ready validation.
    True creates a process-local request shared by ordinary derivatives and shallow
    copies. Algebra preserves operand-local bindings, even for independent requests
    derived from the same source; new external scopes extend them. Absent optional
    targets require no maintenance scan and receive no completion credit. Explicit
    refresh overrides replace intent without changing originals.
    Same-request callers single-flight, observing their joined attempt's outcome;
    failed/interrupted targets remain retryable and successful targets survive later
    maintenance or evaluation failure. Self-reentry raises QueryIndexBusy; interrupted
    owners preserve their exception while waiters receive actionable QueryIndexError.
    Requests contain no facts/readers/results, reset to pending after fork before
    acquiring inherited synchronization, and provide no serialization/deepcopy contract.

    Attributes:
        source: Producer or fixed membership that supplies the initial universe.
        restrictions: Ordered immutable identity, metadata, and source filters.
        default_scope: Optional unambiguous authority scope for later operations.
        max_witness_limit: Optional exact GeneratorSelector verification bound.
        refresh_policy: False disables maintenance; auto recovers consumed indexes;
            True reconciles each target once per shared request; always reconciles
            each participating terminal. Completed True uses auto demand behavior.
        scan_policy_mode: Authority-inventory scan policy.
        max_verify_limit: Optional cumulative detached identity admission bound.
        max_depth_limit: Optional later relationship traversal depth bound.
        indexed_required: Whether unproved V3 index coverage is rejected.
        take_limit: Optional explicit bounded terminal prefix size.
    """

    source: Any
    restrictions: tuple[_V3Restriction, ...] = ()
    default_scope: Any | None = None
    max_witness_limit: int | None = _DEFAULT_GENERATOR_WITNESS_LIMIT
    refresh_policy: RefreshPolicy = "auto"
    scan_policy_mode: str = "allow"
    max_verify_limit: int | None = None
    max_depth_limit: int | None = None
    indexed_required: bool = False
    take_limit: int | None = None
    candidate_page_size: int = 32
    _refresh_bindings: tuple[_RefreshBinding, ...] | None = field(
        default=None, compare=False, repr=False,
    )

    def __post_init__(self):
        """Validate declared cadence and establish lazy direct-construction intent.

        No source IO occurs. Invalid refresh values raise ValueError. Private
        process-local bindings are shared by immutable derivation, excluded from
        value comparison, and retain no evaluation evidence or backend readers.
        """
        policy = self.refresh_policy
        if type(policy) is not bool and not (isinstance(policy, str) and policy in {"auto", "always"}):
            raise ValueError("refresh policy must be False, 'auto', True, or 'always'.")
        if self._refresh_bindings is None:
            bindings = ()
            if policy is True:
                request = _RefreshRequest()
                bindings = (
                    _RefreshBinding(request, self.source, producer=True),
                    *(_RefreshBinding(request, scope) for scope in self._external_authority_scopes()),
                )
            object.__setattr__(self, "_refresh_bindings", bindings)

    @classmethod
    def from_store(cls, store) -> "IdentityQuery":
        """Create an unevaluated V3 universe from one Store producer.

        Args:
            store: Store whose authoritative and derived knowledge seeds the plan.

        Returns:
            A query with ``store`` as its default authority scope.

        Raises:
            TypeError: Immediately if ``store`` is unsupported.

        Side Effects:
            None. The Store is not read until a terminal executes.
        """

        from .source import StoreSource

        source = StoreSource(store)
        return cls(source, default_scope=source)

    @classmethod
    def from_repo(cls, repo, *, weak: bool = True) -> "IdentityQuery":
        """Create an unevaluated V3 universe from one Repo producer.

        Args:
            repo: Repo supplying connected Store and retained-cache knowledge.
            weak: Include weak cache entries as well as strong entries.

        Returns:
            A query with ``repo`` as its default authority scope.

        Raises:
            TypeError: If ``weak`` is not an exact bool.

        Side Effects:
            None. Stores and caches are not read until a terminal executes.
        """

        from .source import RepoSource

        source = RepoSource(repo, weak=weak)
        return cls(source, default_scope=source)

    @classmethod
    def from_retained_repo_lookup(cls, repo, *, weak: bool = True) -> "IdentityQuery":
        """Create the private root-or-cache universe for retained Repo lookups.

        Args:
            repo: Repo supplying explicit roots and retained cache entries.
            weak: Include weak cache entries as well as strong entries.

        Returns:
            An unevaluated identity query for retained non-query Repo APIs.

        Raises:
            TypeError: If ``weak`` is not an exact bool.

        Side Effects:
            None until a terminal executes.
        """

        from .source import RetainedRepoLookupSource

        source = RetainedRepoLookupSource(repo, weak=weak)
        return cls(source, default_scope=source)

    @classmethod
    def from_set(cls, members) -> "IdentityQuery":
        """Create an unevaluated V3 refinement over a fixed IdentitySet.

        Args:
            members: Detached :class:`IdentitySet` membership and evidence.

        Returns:
            A query restricted to the supplied fixed identities, detached from any
            live refresh request that produced their evidence.

        Raises:
            TypeError: If ``members`` is not an IdentitySet.

        Side Effects:
            None. No external authority is adopted or read.
        """

        from .identity import IdentitySet

        if not isinstance(members, IdentitySet):
            raise TypeError("IdentityQuery.from_set requires an IdentitySet.")
        return cls(members)

    def sel(self, value=None) -> "IdentityQuery":
        """Restrict the complete producer knowledge by a structural or exact selector.

        Definitions remain structural even when complete; ConcreteDefinitions,
        exact references, and GeneratorSelector support retain their stricter
        established meanings. Exact live references include embedded identities,
        materializing projections, and retained cache receipts; they do not imply
        independent storage or metadata eligibility. ``None`` is a no-op.
        Supplied live-class Template/Ref roles are interpreted using their
        persisted carriers, without loosening fixed fields or quoted payloads.

        Args:
            value: Node, QueryPredicate, complete CDef, Selector,
                GeneratorSelector, or ``None``.

        Returns:
            An immutable query with the selector appended, or this query for
            ``None``.

        Raises:
            TypeError: If the selector type is unsupported.

        Side Effects:
            Prepares metadata and inspects trusted annotations on supplied live
            classes. Matching and source/index access wait until a terminal; no
            omitted defaults, symbolic target resolution or construction occurs.
        """

        if value is None:
            return self
        from ..definition import ConcreteDefinition, Definition
        from ..generator import GeneratorSelector
        from ..selector import Selector, QueryPredicate

        if not isinstance(value, (Definition, ConcreteDefinition, Selector, QueryPredicate, GeneratorSelector)):
            raise TypeError("IdentityQuery.sel requires a Definition, selector, generator, or exact reference.")
        return self._append("sel", value)

    def cdefs(self) -> "IdentityQuery":
        """Restrict retained members to CDefs without expanding membership."""

        return self._append("kind", "cdef")

    def object_refs(self) -> "IdentityQuery":
        """Restrict retained members to object-projection Nodes without expansion."""

        return self._append("kind", "object_ref")

    def state_refs(self) -> "IdentityQuery":
        """Restrict retained members to saved Nodes without projection or expansion."""

        return self._append("kind", "state_ref")

    def saved(self) -> "IdentityQuery":
        """Select complete saved Node graphs, without asserting local availability.

        Returns an immutable plan. Terminals validate saved membership separately
        from local state data and raise QueryError for incomplete authority.
        """
        return self._append("kind", "state_ref")

    def local_states(self, *, origin=None, compatible_with=None) -> "IdentityQuery":
        """Select distinct full-key LocalStates, independently of donor identities.

        origin is an optional exact concrete creation Node; compatible_with is an
        optional concrete destination. Necessary keys narrow candidates; exact
        creation/compatibility checks remain mandatory. Returns a deferred plan;
        identity constraints raise QueryDomainError at execution. No IO occurs.
        """
        query = self._append("kind", "local_state")
        if origin is not None:
            query = query._append("origin", origin.creation_view())
        if compatible_with is not None:
            from ..definition import ConcreteDefinition
            if not isinstance(compatible_with, ConcreteDefinition):
                raise TypeError("compatible_with requires a concrete destination Node.")
            query = query._append("compatible", compatible_with)
        return query

    def state_key(self, key) -> "IdentityQuery":
        """Restrict LocalStates by an exact full StateKey (direct hit and miss).

        key must be StateKey or TypeError is raised. Returns a deferred plan;
        exact authority lookup needs no SQLite or inventory and reads no payload.
        """
        from ..state_values import StateKey
        if not isinstance(key, StateKey):
            raise TypeError("state_key requires a full StateKey.")
        return self._append("state_key", key)

    def available(self) -> "IdentityQuery":
        """Restrict LocalStates to currently published data-directory availability.

        Returns a deferred plan. This metadata fact does not authenticate payload
        bytes or promise future availability; use a Store read lease for payloads.
        """
        return self._append("available", None)

    def retained(self) -> "IdentityQuery":
        """Restrict LocalStates to authoritative physical retention grants.

        Returns a deferred plan, reading grants at execution without changing
        retention policy. Managed lifecycle associations remain a separate owner.
        """
        return self._append("retained", None)

    def page_size(self, size) -> "IdentityQuery":
        """Set the positive candidate-page bound; return an unevaluated plan.

        size must be an exact positive int or ValueError is raised. Pages detach
        before preparation/yield and continuation changes fail explicitly.
        """
        if type(size) is not int or size < 1:
            raise ValueError("page size must be a positive exact int.")
        return replace(self, candidate_page_size=size)

    def closure(self, edges=None) -> "IdentityQuery":
        """Expand retained identities through literal directed relationships.

        The returned plan inherits controls and shared refresh lineage; explicit
        outer overrides govern the input stage and traversal. New identities
        consume the shared admission budget, while depth and Generator witness
        budgets remain separate.

        Args:
            edges: An immutable :class:`EdgePolicy`; omitted selects every
                retained association, materializing edge, and reference edge.

        Returns:
            An immutable identity query whose terminal includes these input
            identities and every identity reachable through the selected policy.

        Raises:
            TypeError: If ``edges`` is not an EdgePolicy.

        Side Effects:
            None until a terminal evaluates the input query. Expansion only
            inspects detached identity values and never loads payloads or finds
            reverse saved-state relationships.
        """

        from .relationships import normalize_edge_policy

        return replace(
            self,
            source=_RelationshipClosure(
                self, normalize_edge_policy(edges),
            ),
            restrictions=(),
        )

    def nested(self, selector=None, *, edges=None) -> "OccurrenceQuery":
        """Create strict non-empty typed relationship occurrences from these roots.

        Args:
            selector: Optional target selector with the established V3 identity
                meanings. ``None`` retains every reachable target.
            edges: Immutable relationship policy, defaulting to all retained
                directed relationship kinds.

        Returns:
            An immutable occurrence query retaining root identities, typed paths,
            and exact target identities, sharing this root's refresh request.

        Raises:
            TypeError: If the selector or policy is unsupported.

        Side Effects:
            None. Evaluation remains deferred and never searches for reverse
            object-view-to-saved-Node relationships.
        """

        from .relationships import normalize_edge_policy

        return OccurrenceQuery(
            self, selector=selector, edges=normalize_edge_policy(edges),
            max_depth_limit=self.max_depth_limit,
        )

    def object_id(self, value) -> "IdentityQuery":
        """Restrict Node candidates containing one ObjectId.

        Args:
            value: Exact ObjectId required at any retained reference path.

        Returns:
            An immutable restricted query.

        Raises:
            TypeError: If ``value`` is not an ObjectId.

        Side Effects:
            None until a terminal executes.
        """

        from ..reference_values import ObjectId

        if not isinstance(value, ObjectId):
            raise TypeError("object_id requires an ObjectId.")
        return self._append("object_id", value)

    def namespace(self, prefix) -> "IdentityQuery":
        """Restrict reference candidates to a normalized namespace prefix.

        Args:
            prefix: Iterable namespace prefix accepted by ObjectId validation.

        Returns:
            An immutable restricted query.

        Raises:
            TypeError: If the namespace is not iterable or has invalid elements.
            ValueError: If namespace validation rejects the prefix.

        Side Effects:
            None until a terminal executes.
        """

        from ..reference_values import _normalize_namespace

        return self._append("namespace", _normalize_namespace(tuple(prefix)))

    def contains(self, value) -> "IdentityQuery":
        """Restrict aggregates to a proper owned subtree object projection.

        Args:
            value: Node object projection below a root.

        Returns:
            An immutable restricted query.

        Raises:
            TypeError: If ``value`` is not a Node.

        Side Effects:
            None until a terminal executes.
        """

        from ..node import Node

        if not isinstance(value, Node):
            raise TypeError("contains requires a Node.")
        return self._append("contains", value)

    def state_hash(self, value: str) -> "IdentityQuery":
        """Restrict StateRefs to an existing complete local state hash.

        Args:
            value: Canonical local-state hash.

        Returns:
            An immutable restricted query.

        Raises:
            TypeError: If the hash is not a string.
            ValueError: If the hash format is invalid.

        Side Effects:
            None until a terminal executes.
        """

        from ..reference_values import _validate_state_hash

        _validate_state_hash(value)
        return self._append("state_hash", value)

    def alias(self, value: str, *, scope=None) -> "IdentityQuery":
        """Restrict by aliases captured from the authority scope bound now.

        Args:
            value: Non-empty alias name.
            scope: Store or Repo authority, defaulting to the producer scope.

        Returns:
            An immutable alias restriction extending inherited refresh requests
            to a newly attached authority scope.

        Raises:
            ValueError: If ``value`` is not a non-empty string.
            QueryDomainError: If no unambiguous scope is available.
            TypeError: If ``scope`` is unsupported.

        Side Effects:
            None until a terminal captures aliases under an authority fence.
        """

        if not isinstance(value, str) or not value:
            raise ValueError("alias requires a non-empty string.")
        return self._append("alias", value, self._bound_scope(scope))

    def stored(self, *, scope=None) -> "IdentityQuery":
        """Restrict members by their kind-specific captured stored authority.

        Args:
            scope: Store or Repo authority, defaulting to the producer scope.

        Returns:
            An immutable stored-membership restriction extending inherited
            refresh requests to a newly attached authority scope.

        Raises:
            QueryDomainError: If no unambiguous scope is available.
            TypeError: If ``scope`` is unsupported.

        Side Effects:
            None until a terminal reads authority or verified derived candidates.
        """

        return self._append("stored", None, self._bound_scope(scope))

    def cached(self, *, scope=None, weak: bool = True) -> "IdentityQuery":
        """Retain members found in one selected Repo cache view, without adding any.

        Args:
            scope: Repo whose cache membership is tested, or the input Repo
                producer's bound default. Fixed and Store sources require it.
            weak: Include weak and strong entries when true; strong only when false.

        Returns:
            An unevaluated identity restriction over the existing input universe.

        Raises:
            TypeError: For a non-Repo scope or non-boolean tier selection.
            QueryDomainError: If a fixed or Store producer lacks explicit scope.

        Side Effects:
            Terminal evaluation reads retained cache entries once; it never
            constructs Objects, captures states, or populates a cache.
        """

        from .source import RepoSource

        if type(weak) is not bool:
            raise TypeError("cached weak must be an exact bool.")
        selected = self.default_scope if scope is None else self._normalize_scope(scope)
        if not isinstance(selected, RepoSource):
            raise QueryDomainError("cached requires an explicit Repo scope.")
        return self._append("cached", weak, selected)

    def where(self, predicate, *, scope=None) -> "IdentityQuery":
        """Conjoin typed metadata without changing the identity query family.

        Args:
            predicate: Typed Query V3 metadata predicate.
            scope: Store or Repo authority, defaulting to the producer scope.

        Returns:
            An immutable metadata restriction extending inherited refresh
            requests to a newly attached authority scope.

        Raises:
            TypeError: If the predicate or scope is unsupported.
            QueryDomainError: If no unambiguous scope is available.

        Side Effects:
            None until a terminal captures metadata under authority fences.
        """

        from .metadata import _require_predicate

        return self._append("metadata", _require_predicate(predicate), self._bound_scope(scope))

    def in_source(self, source) -> "IdentityQuery":
        """Restrict contribution evidence and bind later authority defaults.

        Args:
            source: Contributing Store or Repo represented in captured evidence.

        Returns:
            An immutable source-evidence restriction.

        Raises:
            TypeError: If ``source`` is not a Store or Repo producer.

        Side Effects:
            None until a terminal executes.
        """

        scope = self._normalize_scope(source)
        return replace(self._append("source", source), default_scope=scope)

    def union(self, other: "IdentityQuery | IdentitySet") -> "IdentityQuery":
        """Return a deferred complete-identity union with shared source cuts.

        The result keeps a default authority scope only when both operand plans
        name the same Store or Repo object.  Different producers therefore
        compose without choosing authority by source order.
        Operand-local refresh bindings are preserved without rebinding either
        request to the other's existing producer or external authority scopes.

        Args:
            other: Identity query or fixed IdentitySet to combine.

        Returns:
            A deferred complete-identity union.

        Raises:
            TypeError: If ``other`` is unsupported.
            QueryDomainError: If execution policies conflict.

        Side Effects:
            None until a terminal evaluates both operands under shared cuts.
        """

        return self._combine(other, "union")

    def intersection(self, other: "IdentityQuery | IdentitySet") -> "IdentityQuery":
        """Return a deferred complete-identity intersection with shared cuts.

        Matching identities retain the evidence supplied by both operands.  As
        with :meth:`union`, an ambiguous authority default is deliberately
        removed rather than selected from operand order.
        Refresh requests retain operand-local producer/scope bindings; completed
        disjoint operands do not acquire cross-operand maintenance obligations.

        Args:
            other: Identity query or fixed IdentitySet to combine.

        Returns:
            A deferred complete-identity intersection.

        Raises:
            TypeError: If ``other`` is unsupported.
            QueryDomainError: If execution policies conflict.

        Side Effects:
            None until a terminal evaluates both operands under shared cuts.
        """

        return self._combine(other, "intersection")

    def take(self, limit: int) -> "IdentitySet":
        """Evaluate an explicitly bounded canonical identity prefix.

        Args:
            limit: Non-negative exact number of globally deduplicated members.

        Returns:
            A fixed IdentitySet whose requested limit remains visible through
            later fixed-set refinement; use its query() to compose further.

        Raises:
            ValueError: If ``limit`` is not a non-negative exact integer.
            QueryIndexError: If indexed-only paging cannot prove readiness and
                completeness, including current main authority.
            QueryWouldScanError: If complete fallback requires a forbidden scan.
            QueryVerifyBudgetExceeded: If cumulative candidate admissions exceed
                the terminal's verification budget. Invalid Store authority
                remains a visible Store error, including before empty pages.

        Side Effects:
            Evaluates the query under authority fences. Eligible stored-CDef
            plans preflight permitted recovery outside retained readers, then
            pin non-repairing SQLite views through main inspection, paging, and
            direct proof. Unsupported completeness releases all cuts before
            inventory fallback, retaining cumulative work. Recovery changes only
            derived state. No global federated snapshot is promised.
        """

        if type(limit) is not int or limit < 0:
            raise ValueError("take limit must be a non-negative exact int.")
        return replace(self, take_limit=limit).collect()

    def max_witnesses(self, limit: int | None) -> "IdentityQuery":
        """Set the shared GeneratorSelector verification witness budget.

        The effective outer limit applies across algebra, root and occurrence
        target selection, and projections, independently of identity admissions.

        Args:
            limit: Positive exact witness count, or ``None`` for no bound.

        Returns:
            An immutable query carrying the verification budget.

        Raises:
            ValueError: If ``limit`` is not positive, exact, or ``None``.

        Side Effects:
            None until a terminal verifies generator support.
        """

        if limit is not None and (type(limit) is not int or limit <= 0):
            raise ValueError("max_witnesses limit must be a positive exact int or None.")
        return replace(self, max_witness_limit=limit)

    def refresh(self, policy: RefreshPolicy = "auto") -> "IdentityQuery":
        """Return a plan with the requested derived-index refresh policy.

        ``False`` leaves derived indexes untouched. ``"auto"`` recovers only
        indexes consumed by the selected execution path, leaving unused dirty
        indexes alone. ``True`` creates a fresh lazy one-shot request covering the
        effective expression. Ordinary derivatives/shallow copies share it; each
        compatible target completes once and later execution uses auto demand
        behavior. ``"always"`` reconciles every participating terminal. All explicit
        overrides replace inherited obligations on this expression, preserving
        originals. Ready validation does not force replacement; use the Store's
        ``rebuild_query_index()`` for unconditional replacement. Authoritative Store
        records are never rewritten. Construction, ordinary explain, and zero
        prefixes remain inert.
        This effective outer policy includes external scopes and projections;
        explicit refresh cannot authorize a scan forbidden by scan/index controls.
        Pending callers require admission before owning or joining work. Joined
        callers observe that exact attempt's outcome, including failure followed
        by another caller's successful retry. Failure/interruption leaves targets
        retryable; partial success and later evaluation failure retain completion.
        Absent optional targets require no maintenance scan or completion credit;
        if later available, they still require admission for their pending cycle.

        Args:
            policy: Exact bool or the strings ``"auto"`` and ``"always"``.

        Returns:
            An immutable query carrying the selected policy and, for True, a new
            process-local request without authority evidence or backend readers.

        Raises:
            ValueError: If ``policy`` is outside the exact policy domain.
            QueryIndexBusy: At a terminal, for same-thread request self-reentry.
            QueryIndexError: At a terminal, for a joined failed/interrupted owner;
                the original owner retains its original exception. Scan/index
                admission, backend and authority failures remain visible.

        Side Effects:
            None until a terminal executes. Terminal evaluation may open,
            validate, rebuild, or replace derived query-index sidecars.
        """

        return replace(self, refresh_policy=policy, _refresh_bindings=None)

    def scan_policy(self, policy: str) -> "IdentityQuery":
        """Return a plan controlling required authoritative inventory scans.

        ``"allow"`` scans silently, ``"warn"`` emits one ``RuntimeWarning`` per
        terminal requiring a scan, and ``"forbid"`` raises
        :class:`QueryWouldScanError` before scanning.
        The policy includes external stored/alias/metadata scopes and index
        recovery, even when the producer itself is a fixed collection.

        Args:
            policy: One of ``"allow"``, ``"warn"``, or ``"forbid"``.

        Returns:
            An immutable query carrying the selected authority-scan policy.

        Raises:
            ValueError: If ``policy`` is not ``"allow"``, ``"warn"``, or
                ``"forbid"``.

        Side Effects:
            None until a terminal executes; ``"warn"`` may then emit a warning.
        """

        if not isinstance(policy, str) or policy not in {"allow", "warn", "forbid"}:
            raise ValueError("scan policy must be 'allow', 'warn', or 'forbid'.")
        return replace(self, scan_policy_mode=policy)

    def require_indexed(self) -> "IdentityQuery":
        """Require proved V3 index coverage rather than authority fallback.

        Returns:
            An immutable query that also forbids authority inventory scans.

        Raises:
            None while building the plan. Terminals raise QueryIndexUnavailable
            when the required coverage or direct authority proof is absent.

        Side Effects:
            None until a terminal validates the derived index.
        """

        return replace(self, scan_policy_mode="forbid", indexed_required=True)

    def max_verify(self, limit: int | None) -> "IdentityQuery":
        """Bound cumulative graph-exact identity admissions for one terminal.

        Ordinary inventory reserves its entire detached domain before filtering or
        scalar stopping; pages reserve candidates before direct verification.
        Replicas and repeated stages share admissions within an unchanged cut.
        Replacement/demand/retry cuts readmit without refunding spent work.
        Unverified ordering lookahead, metadata reads, and recovery scans are IO,
        not admissions. Zero-prefix terminals acquire and verify nothing.

        Args:
            limit: Non-negative exact candidate count, or ``None`` for no bound.

        Returns:
            An immutable query carrying the verification budget.

        Raises:
            ValueError: If ``limit`` is negative, inexact, or not ``None``.
            QueryVerifyBudgetExceeded: At execution, before a domain or candidate
                would exceed the cumulative budget.

        Side Effects:
            None until a terminal verifies candidates.
        """

        if limit is not None and (type(limit) is not int or limit < 0):
            raise ValueError("max_verify limit must be a non-negative exact int or None.")
        return replace(self, max_verify_limit=limit)

    def max_depth(self, limit: int | None) -> "IdentityQuery":
        """Set the relationship-depth safety budget for closure or nesting.

        An explicit outer limit governs nested traversal stages and projections;
        this budget remains separate from candidate and Generator witness work.

        Args:
            limit: Non-negative exact depth, or ``None`` for no bound.

        Returns:
            An immutable query carrying the traversal budget.

        Raises:
            ValueError: If ``limit`` is negative, inexact, or not ``None``.

        Side Effects:
            None until a relationship terminal executes.
        """

        if limit is not None and (type(limit) is not int or limit < 0):
            raise ValueError("max_depth limit must be a non-negative exact int or None.")
        return replace(self, max_depth_limit=limit)

    def explain(self, *, analyze: bool = False, sql: bool = False) -> QueryExplanation:
        """Describe whether this immutable V3 plan requires an authority scan.

        ``sql`` is accepted for interface parity but reports no backend detail.
        Exact saved-Node plans require complete knowledge when analyzed; the
        selective positive Boolean proof belongs only to eligible ``exists()``.
        ``analyze`` evaluates the plan and includes its final result count.
        ``verified_count`` reports cumulative identity admissions;
        ``store_scan_count`` reports started inventories, including failed/retried
        maintenance and fallback. ``refresh_action`` reports actual work with
        precedence rebuild > validate > waited > reused > none, independently of
        declared cadence. Waiters are not charged their owner's inventories.
        Page row/decode counts remain separate, including unverified lookahead.

        Args:
            analyze: Execute the plan to include runtime counts and refresh work.
            sql: Request backend detail; currently retained for interface parity.

        Returns:
            A disclosure-safe structural QueryExplanation.

        Raises:
            QueryError: If analyzed execution, authority capture, or required
                index validation fails.

        Side Effects:
            With ``analyze=True``, reads sources and may refresh derived indexes
            according to the plan. Otherwise no query source is read.
        """

        del sql
        scan_required = self._requires_authority_scan()
        result_count = None
        source_cuts = capture_rounds = demand_recaptures = 0
        if analyze:
            result_count, capture = self._run_terminal(
                lambda cut: (
                    len(self._bounded_terminal_entries(cut)[0]) if self.take_limit is not None
                    else sum(1 for _ in self._iter_terminal_members(cut))
                ),
                return_capture=True,
            )
            source_cuts = capture.source_cuts
            capture_rounds = capture.capture_rounds
            demand_recaptures = capture.demand_recaptures
            from .source import node_query_stores
            if node_query_stores(self, capture) is not None:
                scan_required = capture.store_scan_count > 0
        return QueryStats(
            refresh_action=(capture.refresh_action if analyze else "none"),
            result_count=result_count,
            fast_path=None,
            scan_required=scan_required,
            scan_reason=("V3 identity inventory requires authoritative record enumeration" if scan_required else None),
            candidate_rows_read=(capture.candidate_rows_read if analyze else 0),
            cdef_blobs_decoded=(capture.cdef_blobs_decoded if analyze else 0),
            pages_fetched=(capture.pages_fetched if analyze else 0),
            source_cuts=source_cuts,
            capture_rounds=capture_rounds,
            demand_recaptures=demand_recaptures,
            instability_retries=capture.instability_retries if analyze else 0,
            verified_count=capture.verified_count if analyze else 0,
            store_scan_count=capture.store_scan_count if analyze else 0,
        ).explanation(domain="identity", refresh=self.refresh_policy)

    def categorical(self, **kwargs) -> "IdentityQuery":
        """Append a categorical edit of the latest selector restriction.

        Args:
            **kwargs: Keyword arguments accepted by ``Selector.categorical``.

        Returns:
            An immutable query with the edited selector appended.

        Raises:
            QueryDomainError: If no selector restriction exists.
            TypeError: If selector editing rejects the arguments.

        Side Effects:
            None. Selection remains deferred.
        """

        selector = self._last_selector()
        if selector is None:
            raise QueryDomainError("categorical() requires an existing Selector restriction.")
        return self.sel(selector.categorical(**kwargs))

    def restore(self, **kwargs) -> "IdentityQuery":
        """Append the restored form of the latest selector restriction.

        Args:
            **kwargs: Keyword arguments accepted by ``Selector.restore``.

        Returns:
            An immutable query with the restored selector appended.

        Raises:
            QueryDomainError: If no selector restriction exists.
            TypeError: If selector editing rejects the arguments.

        Side Effects:
            None. Selection remains deferred.
        """

        selector = self._last_selector()
        if selector is None:
            raise QueryDomainError("restore() requires an existing Selector restriction.")
        return self.sel(selector.restore(**kwargs))

    def exact(self, definition=None, **kwargs) -> "IdentityQuery":
        """Append an exact subtree edit without discarding restrictions.

        Args:
            definition: Optional subtree definition accepted by ``Selector.exact``.
            **kwargs: Path edits accepted by ``Selector.exact``.

        Returns:
            An immutable query with the exact selector appended.

        Raises:
            QueryDomainError: If no selector restriction exists.
            TypeError: If selector editing rejects the arguments.

        Side Effects:
            None. Selection remains deferred.
        """

        selector = self._last_selector()
        if selector is None:
            raise QueryDomainError("exact() requires an existing Selector restriction.")
        return self.sel(selector.exact(definition, **kwargs))

    def collect(self):
        """Finish detached membership evaluation into a fixed IdentitySet.

        Returns:
            A deterministic fixed result with detached evidence and visible bounds.

        Raises:
            QueryError: If validation, authority capture, budgets, or required
                index coverage fails.

        Side Effects:
            Reads source authority and caches under retryable cuts and may refresh
            derived indexes according to the plan. Exact live selection completes
            relevant contributors, including embedded and retained-cache evidence.
            Covered unbounded sel/kind plans prove matches against certified
            primitive metadata, then decode matching result blocks only. Source
            membership, declaration, exact-byte and final-cut checks remain fresh;
            unsupported restrictions and explicit bounds keep the page consumer.
            Physical cut changes discard all buffered rows and Store proofs and
            permit at most eight cut attempts with bounded backoff. Spent
            verification work is not refunded; scan/index controls and initial
            Repo topology remain in force. Exhaustion raises QueryError without a
            partial result.
        """

        return self._run_terminal(self._collect_with_capture)

    def iter(self) -> Generator[Any, None, None]:
        """Yield matching identities incrementally from a detached terminal cut.

        Returns:
            A single-use, closeable generator of Node, ConcreteDefinition,
            or LocalState values in the same identity order as ``collect()``.
            Construction performs no query work; the first advancement captures
            source topology, candidate knowledge and required metadata. Matching
            then advances on demand without building a final IdentitySet.

        Raises:
            QueryError: On advancement if authority, policy, metadata or budget
                validation fails, or a started iterator changes process/thread.
                Pre-output cut changes retain normal retries; later cut changes
                fail without replaying values already delivered.
                Physical cut drift permits at most eight attempts before first
                output. No source proof from a discarded attempt survives.

        Side Effects:
            First advancement may read complete candidate/metadata inventories
            and refresh permitted derived indexes. Candidate admissions and
            metadata validation precede output, so this is not a bounded-memory
            Store scan. No Store fence or SQLite view is retained across yields.
            Close early-abandoned iterators, for example with contextlib.closing,
            to release their snapshot. Independent iterators may run concurrently.
        """

        yield from self._iterate_terminal(self._iter_values)

    def _iter_values(self, capture):
        """Preserve explicit bounds and identity order without a final result set."""
        if self.take_limit is not None:
            from .identity import _ordered_keys

            entries, _ = self._bounded_terminal_entries(capture)
            for key in _ordered_keys(entries):
                yield entries[key][0]
        else:
            items = self._iter_terminal_members(capture, ordered=True)
            try:
                for _, (value, _) in items:
                    yield value
            finally:
                items.close()

    def _iterate_terminal(self, create_iterator, *, occurrence=None):
        """Prime retryable validation before output and own suspended cleanup."""
        from .model import QueryError
        from .source import _SourceRecapture
        from ..store.authority import StoreCutChanged

        def prepare(capture):
            items = create_iterator(capture)
            try:
                return next(items, None), items
            except BaseException:
                items.close()
                raise

        owner = _iterator_owner()
        current, items = self._run_terminal(prepare, occurrence=occurrence)
        try:
            while current is not None:
                yield current
                if _iterator_owner() != owner:
                    raise QueryError("Query iterator must stay in its starting process and thread.")
                current = next(items, None)
        except (_SourceRecapture, StoreCutChanged):
            raise QueryError("Query source changed after iteration began; start a new iterator.") from None
        finally:
            items.close()

    def object_projection(self):
        """Collect and deduplicate Node object views with their source evidence.

        Returns:
            A fixed IdentitySet containing Node object views and merged evidence
            for equal projections. Values without a Node view are omitted.

        Raises:
            QueryError: If validation, authority capture, budgets, or required
                index coverage fails.

        Side Effects:
            Executes this query under the same authority cuts as ``collect()``.
            Unbounded default-domain selection by plain state-independent Node
            chains may fuse discovery with projection. State-sensitive, branching,
            quoted, bounded and composed plans retain selection before projection.
        """

        from .source import RepoSource, StoreSource
        from .node_pattern import _projection_invariant_chain
        from ..node import Node

        query = self
        if (type(self.source) in {RepoSource, StoreSource} and self.take_limit is None
                and self.restrictions
                and all(r.kind == "sel" and isinstance(r.value, Node)
                        and _projection_invariant_chain(r.value) for r in self.restrictions)):
            query = self.object_refs()
        return query.collect().object_projection()

    def count(self) -> int:
        """Return the distinct identity count after all validation.

        Returns:
            Number of identities retained by the plan and any explicit bound.

        Raises:
            QueryError: If validation, authority capture, budgets, or required
                index coverage fails.

        Side Effects:
            Executes the query without constructing a complete fixed result.
            Covered unbounded Store/Repo selections use certified primitive graph
            evidence and fresh authority checks without decoding snapshot Nodes.
            Other plans retain ordinary candidate verification and bounds.
        """

        if self.take_limit is not None:
            return self._run_terminal(lambda cut: len(self._bounded_terminal_entries(cut)[0]))
        return self._run_terminal(self._count_identities)

    def _count_identities(self, capture):
        from .indexed_count import _try_identity_count

        indexed = _try_identity_count(self, capture)
        if indexed is not None:
            return indexed
        return sum(1 for _ in self._iter_terminal_members(capture))

    def exists(self) -> bool:
        """Return whether one fully valid identity remains.

        Returns:
            ``True`` after the first conclusive valid member, otherwise ``False``.

        Raises:
            QueryError: If validation or source/index access fails.

        Side Effects:
            Executes only the source work needed for a conclusive answer through
            indexed candidates or admitted complete capture. Scoped conflicts
            and metadata failures are validated before early stopping.
        """

        if self.take_limit == 0:
            return False

        return self._run_terminal(lambda cut: next(self._iter_terminal_members(cut), None) is not None)

    def one(self):
        """Return the sole retained identity.

        Returns:
            The one Node, ConcreteDefinition, or LocalState identity.

        Raises:
            QueryCardinalityError: If zero or multiple identities remain.
            QueryError: If validation or source/index access fails.

        Side Effects:
            Executes enough source work to prove singleton cardinality.
        """

        if self.take_limit is not None:
            items = self._run_terminal(lambda cut: tuple(self._bounded_terminal_entries(cut)[0].values()))
            if len(items) != 1:
                raise QueryCardinalityError(f"Expected exactly one result, found {len(items)}.")
            return items[0][0]
        items = self._run_terminal(self._up_to_two_terminal_members)
        if len(items) != 1:
            raise QueryCardinalityError(f"Expected exactly one result, found {len(items)}.")
        return items[0][1][0]

    def one_or_none(self):
        """Return zero or one identity while rejecting ambiguity.

        Returns:
            The sole identity, or ``None`` when no identity remains.

        Raises:
            QueryCardinalityError: If multiple identities remain.
            QueryError: If validation or source/index access fails.

        Side Effects:
            Executes enough source work to prove at-most-one cardinality.
        """

        if self.take_limit is not None:
            items = self._run_terminal(lambda cut: tuple(self._bounded_terminal_entries(cut)[0].values()))
            if len(items) > 1:
                raise QueryCardinalityError(f"Expected zero or one result, found {len(items)}.")
            return items[0][0] if items else None
        items = self._run_terminal(self._up_to_two_terminal_members)
        if len(items) > 1:
            raise QueryCardinalityError(f"Expected zero or one result, found {len(items)}.")
        return items[0][1][0] if items else None

    def __bool__(self) -> bool:
        raise TypeError("IdentityQuery requires an explicit terminal.")

    def _append(self, kind, value, scope=None) -> "IdentityQuery":
        query = self._with_refresh_scope(scope) if kind in {"stored", "alias", "metadata"} else self
        return replace(query, restrictions=(*self.restrictions, _V3Restriction(kind, value, scope)))

    def _exact_object_projection(self, target):
        """Seek holder candidates without turning an exact graph into a selector.

        The discovery digest of the projected graph supplies an existing indexed
        bucket, not equality or membership proof. The ordinary source consumer
        still authenticates contributions and compares the complete projection,
        including missing identities, edge roles and sharing, on every candidate.
        """
        return self.object_refs()._append("exact_object_projection", target.object_view())

    def _with_refresh_scope(self, scope):
        """Attach a newly declared authority scope without widening producer bindings."""
        if self.refresh_policy is not True or scope is None:
            return self
        bindings = list(self._refresh_bindings)
        for request in dict.fromkeys(binding.request for binding in bindings):
            if not any(binding.request is request and (
                binding.scope is scope or _same_v3_scope(binding.scope, scope)
            ) for binding in bindings):
                bindings.append(_RefreshBinding(request, scope))
        return replace(self, _refresh_bindings=tuple(bindings))

    def _run_terminal(self, evaluate, *, return_capture=False, occurrence=None):
        """Restart all dependent stages on demand growth or an invalidated cut."""

        from .model import QueryError
        from .source import SourceCapture, _SourceRecapture, _SourceCutChanged, node_query_stores
        from ..store.authority import StoreCutChanged, _pause_cut_retry

        capture = SourceCapture(self)
        if (
                capture.scan_policy_mode == "forbid"
                and not capture.indexed_required
                and self._requires_authority_scan()
                and node_query_stores(self, capture) is None
                ):
            capture.require_scan()
        if occurrence is not None:
            capture.max_depth_limit = occurrence.max_depth_limit
        if self.take_limit != 0:
            capture.index_presentations = self._index_presentations(capture, occurrence=occurrence)
            current_projection = all(hasattr(item.store, "store_uuid") for item in capture.index_presentations)
            from .source import _node_discovery_plan
            for producer in {id(item.producer): item.producer for item in capture.index_presentations}.values():
                # Occurrence presentations bind metadata scopes, not discovery sources.
                if isinstance(producer, IdentityQuery) and node_query_stores(producer, capture) is not None:
                    # Physical availability is checked by the consumer before SQL;
                    # preflight only determines whether the shape has a safe seek.
                    _node_discovery_plan(producer, capture, class_seek=True)
            if capture.refresh_policy is True or capture.refresh_policy == "always":
                # Configured SQLite can be refused before IO; optional targets must resolve first.
                if not current_projection and any(
                    getattr(item.store, "query_index_policy", None) == "sqlite"
                    and (capture.refresh_policy == "always" or any(
                        not request.completed_domain(item.store.authority_fence_key())
                        for request in item.requests
                    )) for item in capture.index_presentations
                ):
                    capture.require_scan()
                obligations = tuple(
                    (target, tuple(dict.fromkeys(
                        request for item in target.presentations for request in item.requests
                    ))) for target in capture.resolve_index_targets(explicit=True)
                )
                # Freeze and check every applicable pair before any target cycles.
                pending = capture.refresh_policy == "always" and bool(obligations)
                for target, requests in obligations:
                    for request in requests:
                        with request._process_lock():
                            request.check(target.descriptor)
                            pending |= target.descriptor.destination not in request.completed
                if pending and not current_projection:
                    capture.require_scan()
                for target, requests in obligations:
                    if capture.refresh_policy is True:
                        _refresh_target(target, requests, capture)
                    else:
                        stats = QueryStats()
                        try:
                            if getattr(target.index, "_store_projection", False):
                                target.index.refresh("always", stats=stats, scan_admission=capture.require_scan)
                            else:
                                target.index.refresh("always", stats=stats)
                        finally:
                            capture.merge_maintenance_stats(stats)
                capture.refresh_policy = "auto"
        capture.active = True
        cut_retries = 0
        while True:
            try:
                answer = evaluate(capture)
                return (answer, capture) if return_capture else answer
            except (_SourceRecapture, StoreCutChanged) as recapture:
                capture.invalidate_admissions()
                if isinstance(recapture, (_SourceCutChanged, StoreCutChanged)):
                    capture.discard_store_cuts()
                    capture.instability_retries += 1
                    cut_retries += 1
                    if cut_retries >= 8:
                        raise QueryError("Query source changed repeatedly during evaluation; start a new query.") from recapture
                    _pause_cut_retry(cut_retries - 1)
                elif recapture.invalidated:
                    capture.instability_retries += 1
                    if capture.instability_retries - cut_retries >= 3:
                        raise QueryError("Query V3 source changed during evaluation.") from None

    def _index_presentations(self, capture, *, occurrence=None):
        """Enumerate producer/scope pairs before any physical or source-key hiding."""

        from .source import RepoSource, RetainedRepoLookupSource, StoreSource
        from .source import _IndexPresentation

        presentations = []

        bindings = self._refresh_bindings if self.refresh_policy is True else ()
        active_bindings = set(bindings)

        def bound(scope, local_bindings, *, producer=False):
            return tuple(binding.request for binding in local_bindings if (
                binding.producer is producer and (
                    binding.scope is scope or (not producer and _same_v3_scope(binding.scope, scope))
                )
            ))

        def add(producer, scope, covering=(), local_bindings=()):
            if isinstance(scope, StoreSource):
                stores = (scope.store,)
            elif isinstance(scope, (RepoSource, RetainedRepoLookupSource)):
                stores = capture.repo_stores(scope.repo)
            else:
                return
            requests = tuple(dict.fromkeys((*covering, *bound(scope, local_bindings))))
            presentations.extend(_IndexPresentation(producer, scope, store, requests) for store in stores)

        def visit(query, covering=()):
            source = query.source
            local_bindings = tuple(binding for binding in query._refresh_bindings if binding in active_bindings)
            # Ancestor producer overrides cover descendants; sibling bindings do not.
            covering = tuple(dict.fromkeys((*covering, *bound(source, local_bindings, producer=True))))
            add(query, source, covering, local_bindings)
            if isinstance(source, _RelationshipClosure):
                visit(source.input_query, covering)
            elif isinstance(source, _RelationshipProjection):
                visit(source.occurrence_query.roots, covering)
            elif isinstance(source, _AlgebraSource):
                visit(source.left, covering)
                visit(source.right, covering)
            for scope in query._external_authority_scopes():
                add(query, scope, covering, local_bindings)

        visit(self)
        if occurrence is not None:
            for _, scope in occurrence.metadata_restrictions:
                add(occurrence, scope, tuple(dict.fromkeys(binding.request for binding in bindings)))
        return tuple(presentations)

    def _combine(self, other: "IdentityQuery", operation: str) -> "IdentityQuery":
        """Validate compatible terminal controls and defer one algebra stage."""

        from .identity import IdentitySet

        if isinstance(other, IdentitySet):
            other = other.query()
        if not isinstance(other, IdentityQuery):
            raise TypeError("Query V3 algebra requires an IdentityQuery or IdentitySet.")
        controls = (
            "refresh_policy", "scan_policy_mode", "max_verify_limit",
            "max_witness_limit", "max_depth_limit", "indexed_required",
        )
        if any(getattr(self, name) != getattr(other, name) for name in controls):
            raise QueryDomainError(
                "Cannot combine Query V3 plans with conflicting execution policies."
            )
        return IdentityQuery(
            _AlgebraSource(self, other, operation),
            default_scope=(
                self.default_scope
                if _same_v3_scope(self.default_scope, other.default_scope)
                else None
            ),
            max_witness_limit=self.max_witness_limit,
            refresh_policy=self.refresh_policy,
            scan_policy_mode=self.scan_policy_mode,
            max_verify_limit=self.max_verify_limit,
            max_depth_limit=self.max_depth_limit,
            indexed_required=self.indexed_required,
            _refresh_bindings=(*self._refresh_bindings, *other._refresh_bindings),
        )

    def _bound_scope(self, scope):
        if scope is None:
            if self.default_scope is None:
                raise QueryDomainError("Collection-backed authority restrictions require an explicit scope.")
            return self.default_scope
        return self._normalize_scope(scope)

    @staticmethod
    def _normalize_scope(scope):
        from ..store.store import Store
        from .source import RepoSource, StoreSource

        if isinstance(scope, (StoreSource, RepoSource)):
            return scope
        if isinstance(scope, Store):
            return StoreSource(scope)
        if hasattr(scope, "stores") and hasattr(scope, "retain_topology"):
            return RepoSource(scope)
        raise TypeError("Query V3 authority scope must be a Store or Repo producer.")

    def _metadata_scopes(self) -> frozenset[str]:
        from .metadata import _leaves

        return frozenset(
            leaf.field.scope
            for restriction in self.restrictions if restriction.kind == "metadata"
            for leaf in _leaves(restriction.value)
        )

    def _collect_with_capture(self, capture):
        """Collect this plan using a terminal-owned capture registry."""

        from .identity import IdentitySet

        if self.take_limit is None:
            members, bounded = self._terminal_entries(capture)
        else:
            members, bounded = self._bounded_terminal_entries(capture)
        limit = self.take_limit
        limit_conflict = False
        if limit is None:
            limit, limit_conflict = self._retained_requested_limit_state()
        return IdentitySet._from_entries(
            members,
            bounded=bounded,
            requested_limit=limit,
            requested_limit_conflict=limit_conflict,
            query_work=self._retained_query_work(),
            query_stats=(
                capture.candidate_rows_read,
                capture.cdef_blobs_decoded,
                capture.pages_fetched,
            ),
        )

    def _retained_query_work(self):
        """Return deduplicated work provenance captured by fixed-set sources."""

        from .identity import IdentitySet

        if isinstance(self.source, IdentitySet):
            return dict(self.source._query_work)
        if isinstance(self.source, _AlgebraSource):
            return {
                **self.source.left._retained_query_work(),
                **self.source.right._retained_query_work(),
            }
        if isinstance(self.source, _RelationshipClosure):
            return self.source.input_query._retained_query_work()
        if isinstance(self.source, _RelationshipProjection):
            return self.source.occurrence_query.roots._retained_query_work()
        return {}

    def _retained_requested_limit_state(self):
        """Return visible prefix-limit state retained by fixed-set sources."""

        from .identity import IdentitySet, _combined_requested_limit_state

        if isinstance(self.source, IdentitySet):
            return (
                self.source.requested_limit,
                self.source._requested_limit_conflict,
            )
        if isinstance(self.source, _AlgebraSource):
            return _combined_requested_limit_state(
                *self.source.left._retained_requested_limit_state(),
                *self.source.right._retained_requested_limit_state(),
            )
        if isinstance(self.source, _RelationshipClosure):
            return self.source.input_query._retained_requested_limit_state()
        if isinstance(self.source, _RelationshipProjection):
            return self.source.occurrence_query.roots._retained_requested_limit_state()
        return None, False

    def _evaluate_entries(self, capture):
        """Return complete private entries for an algebra operand, never public API."""

        members, _ = self._evaluated_entries(capture)
        return members

    def _evaluated_entries(self, capture):
        """Evaluate this plan while preserving any operand-local explicit bound."""

        return (
            self._terminal_entries(capture)
            if self.take_limit is None
            else self._bounded_terminal_entries(capture)
        )

    def _terminal_entries(self, capture):
        """Evaluate all fallible validation, then return qualified private entries."""

        from .indexed_count import _try_identity_collect
        indexed = _try_identity_collect(self, capture)
        if indexed is not None:
            return indexed, False
        from .source import node_query_stores
        if node_query_stores(self, capture) is not None:
            return dict(self._iter_terminal_members(capture)), False
        if capture.indexed_required and self._requires_authority_inventory():
            raise QueryIndexUnavailable("Query V3 index coverage is not available for this plan.")
        captured = self._captured_members(capture)
        return {
            key: entry for key, entry in self._iter_terminal_members(capture, captured)
        }, captured[2]

    def _bounded_terminal_entries(self, capture):
        """Select a canonical prefix while retaining at most its requested size."""

        assert self.take_limit is not None
        if self.take_limit == 0:
            return {}, True
        from .source import node_query_stores
        if node_query_stores(self, capture) is not None:
            import itertools
            return dict(itertools.islice(self._iter_terminal_members(capture), self.take_limit)), True
        selected = []
        for key, entry in self._iter_terminal_members(capture):
            _retain_bounded_identity_entry(selected, key, entry, self.take_limit)
        return (
            {key: entry for key, entry in selected},
            True,
        )

    def _iter_terminal_members(self, capture, captured=None, *, ordered=False):
        """Yield qualified entries without constructing a final IdentitySet.

        Metadata predicates are validated across their eligible candidate domain
        before this iterator can stop.  That preserves late authority failures
        while allowing structural cardinality sinks to retain only one or two
        members. Streaming identity terminals request canonical candidate order
        before matching, while scalar terminals retain unordered early stopping.
        """

        from .source import node_query_stores, iter_node_query
        stores = node_query_stores(self, capture)
        if stores is not None:
            yield from iter_node_query(self, capture, stores)
            return
        if capture.indexed_required and self._requires_authority_inventory():
            raise QueryIndexUnavailable("Query V3 index coverage is not available for this plan.")
        members, _, _ = self._captured_members(capture) if captured is None else captured
        stores = self._preflight_complete_sources(capture, producer_captured=True)
        if stores:
            capture.capture_stores(stores)
        capture.reserve_keys(members)
        generator_budget = capture.witness_budget()
        validation_domain = members
        metadata_matches = {}
        scope_facts = {}
        for restriction in self.restrictions:
            if restriction.kind in {"stored", "alias", "metadata"}:
                scope_facts[id(restriction)] = self._scope_facts(restriction.scope, capture)
                if restriction.kind == "alias":
                    self._matches_alias(None, restriction.value, scope_facts[id(restriction)])
            if restriction.kind == "metadata":
                facts = scope_facts[id(restriction)]
                metadata_matches[id(restriction)] = {
                    key: self._matches_metadata(entry[0], restriction.value, facts, kind=key.kind)
                    for key, entry in validation_domain.items()
                }
            elif restriction.kind == "source":
                validation_domain = {
                    key: entry for key, entry in validation_domain.items()
                    if self._source_evidence(restriction.value) in entry[1].sources
                }
        if ordered:
            from .identity import _ordered_keys

            keys = _ordered_keys(members)
        else:
            keys = iter(members)
        for key in keys:
            entry = members[key]
            for restriction in self.restrictions:
                if restriction.kind == "kind":
                    if restriction.value != key.kind:
                        break
                elif restriction.kind == "metadata":
                    if not metadata_matches[id(restriction)].get(key, False):
                        break
                elif not self._matches(
                    restriction, entry[0], entry[1], capture, generator_budget,
                    facts=scope_facts.get(id(restriction), ()),
                ):
                    break
            else:
                yield key, entry

    def _up_to_two_terminal_members(self, capture):
        """Keep only cardinality evidence required by singleton sinks."""

        items = []
        for item in self._iter_terminal_members(capture):
            items.append(item)
            if len(items) == 2:
                break
        return items

    def _requires_authority_inventory(self) -> bool:
        """Include producer and external scoped obligations throughout the plan."""

        from .identity import IdentitySet

        if self.take_limit == 0:
            return False
        if self._external_authority_scopes():
            return True
        if isinstance(self.source, IdentitySet):
            return False
        if isinstance(self.source, _RelationshipClosure):
            return self.source.input_query._requires_authority_inventory()
        if isinstance(self.source, _RelationshipProjection):
            return self.source.occurrence_query.roots._requires_authority_inventory()
        if isinstance(self.source, _AlgebraSource):
            return (
                self.source.left._requires_authority_inventory()
                or self.source.right._requires_authority_inventory()
            )
        return True

    def _requires_authority_scan(self) -> bool:
        """Report planned inventory, including external and target metadata scopes."""
        from .source import RepoSource, StoreSource, RetainedRepoLookupSource
        if isinstance(self.source, StoreSource) and getattr(self.source.store, "query_index_policy", None) in {"memory", "none"}:
            return self.take_limit != 0
        if isinstance(self.source, (RepoSource, RetainedRepoLookupSource)) or (
                isinstance(self.source, StoreSource) and hasattr(self.source.store, "store_uuid")):
            return False  # Readiness/policy is checked only by an executing terminal.
        return self._requires_authority_inventory()

    def _external_authority_scopes(self):
        """Return this stage's explicit scopes, including occurrence target demand."""

        scopes = tuple(item.scope for item in self.restrictions
                       if item.kind in {"stored", "alias", "metadata"})
        if isinstance(self.source, _RelationshipProjection):
            scopes += tuple(scope for _, scope in self.source.occurrence_query.metadata_restrictions)
        return scopes

    def _captured_members(self, capture=None):
        from .identity import IdentitySet
        from .source import (
            RepoSource,
            RetainedRepoLookupSource,
            SourceCapture,
            StoreSource,
        )
        from ..definition import ConcreteDefinition

        capture = SourceCapture() if capture is None else capture
        scopes = self._metadata_scopes()
        if isinstance(self.source, IdentitySet):
            result = self.source
        elif isinstance(self.source, _AlgebraSource):
            stores = self._preflight_complete_sources(capture)
            if stores:
                capture.capture_stores(stores)
            left, left_bounded = self.source.left._evaluated_entries(capture)
            right, right_bounded = self.source.right._evaluated_entries(capture)
            if self.source.operation == "union":
                entries = dict(left)
                for key, (value, evidence) in right.items():
                    existing = entries.get(key)
                    entries[key] = (
                        value if existing is None else existing[0],
                        evidence if existing is None else existing[1].merged_with(evidence),
                    )
            else:
                entries = {
                    key: (value, evidence.merged_with(right[key][1]))
                    for key, (value, evidence) in left.items() if key in right
                }
            return entries, capture, left_bounded or right_bounded
        elif isinstance(self.source, _RelationshipClosure):
            result = self.source.collect(capture=capture)
        elif isinstance(self.source, _RelationshipProjection):
            result = self.source.collect(capture=capture)
        elif isinstance(self.source, StoreSource):
            result = capture.capture_store(self.source, metadata_scopes=scopes).knowledge()
        elif isinstance(self.source, RepoSource):
            result = capture.capture_repo(self.source, metadata_scopes=scopes)
        elif isinstance(self.source, RetainedRepoLookupSource):
            exact_cdefs = {
                restriction.value
                for restriction in self.restrictions
                if restriction.kind == "sel" and isinstance(restriction.value, ConcreteDefinition)
            }
            result = capture.capture_retained_lookup_repo(
                self.source,
                exact_cdef=next(iter(exact_cdefs)) if len(exact_cdefs) == 1 else None,
            )
        else:
            raise TypeError(
                "IdentityQuery source must be an IdentitySet, StoreSource, RepoSource, "
                "or retained Repo lookup source."
            )
        return dict(result._entries), capture, result.bounded

    def _preflight_complete_sources(self, capture, *, producer_captured=False):
        """Complete broad operand cuts before filtering any selected root set.

        Selective stored-CDef and paged prefixes retain their existing admission
        paths. Complete knowledge operands share detached facts, including their
        own metadata demand, so later filtering cannot hide ObjectId conflicts.
        Bounded inventory and selective fallback cuts participate once complete;
        a bound alone never excludes already captured producer authority.
        An already materialized producer needs only scope demands and combined
        authority validation, not another member/evidence construction.
        """

        from .source import RepoSource, StoreSource

        if self.take_limit == 0:
            return ()
        stores = []
        if isinstance(self.source, _AlgebraSource):
            stores.extend(self.source.left._preflight_complete_sources(
                capture, producer_captured=producer_captured,
            ))
            stores.extend(self.source.right._preflight_complete_sources(
                capture, producer_captured=producer_captured,
            ))
        elif isinstance(self.source, _RelationshipClosure):
            stores.extend(self.source.input_query._preflight_complete_sources(
                capture, producer_captured=producer_captured,
            ))
        elif isinstance(self.source, _RelationshipProjection):
            stores.extend(self.source.occurrence_query._preflight_complete_sources(
                capture, producer_captured=producer_captured,
            ))
        elif isinstance(self.source, (StoreSource, RepoSource)):
            producer_stores = ((self.source.store,) if isinstance(self.source, StoreSource)
                               else capture.repo_stores(self.source.repo))
            if not producer_captured:
                self._captured_members(capture)
            stores.extend(store for store in producer_stores if capture.has_complete_store_cut(store))
        for restriction in self.restrictions:
            if restriction.kind not in {"stored", "alias", "metadata"}:
                continue
            self._scope_facts(restriction.scope, capture)
            stores.extend((restriction.scope.store,) if isinstance(restriction.scope, StoreSource)
                          else capture.repo_stores(restriction.scope.repo))
        return tuple(stores)

    def _scope_facts(self, scope, capture):
        from .source import RepoSource, StoreSource

        scopes = self._metadata_scopes()
        if isinstance(scope, StoreSource):
            stores = (scope.store,)
        elif isinstance(scope, RepoSource):
            repo = scope.repo
            with repo.retain_topology(allow_physical_duplicates=True):
                stores = capture.repo_stores(repo)
        else:
            raise TypeError("Query V3 authority scope is invalid.")
        facts = capture.capture_stores(stores, metadata_scopes=scopes)
        by_source = {fact.source: fact for fact in facts}
        names = {item.value for item in self.restrictions if item.kind == "alias" and item.scope == scope}
        for store in stores:
            fact = by_source[self._source_evidence(store)]
            if not hasattr(fact, "cut"):
                continue
            for name in names:
                with store._metadata_read():
                    record = store.read_node_name(name)
                    fact.node_aliases[name] = None if record is None else (
                        record.root_kind, store.read_node(record.root_digest, kind=record.root_kind))
                if store.authority_cut() != fact.cut:
                    from .model import QueryError
                    raise QueryError("Store changed during scoped alias capture.")
        return facts

    def _matches(self, restriction, value, evidence, capture, generator_budget, *, facts=()) -> bool:
        from ..definition import ConcreteDefinition, Definition
        from ..generator import GeneratorSelector
        from ..selector import Selector

        if restriction.kind == "nested_candidates":
            # This necessary SQL owner relation is never an acceptance proof.
            return True
        if restriction.kind == "kind":
            from ..node import Node
            from ..state_values import LocalState
            if isinstance(value, (Node, LocalState)):
                from .identity import _identity_kind
                return _identity_kind(value) == restriction.value
            return (
                (restriction.value == "cdef" and isinstance(value, ConcreteDefinition))
            )
        if restriction.kind == "source":
            return self._source_evidence(restriction.value) in evidence.sources
        if restriction.kind == "exact_object_projection":
            from ..node import Node
            return isinstance(value, Node) and value.graph_equal(restriction.value)
        if restriction.kind == "sel":
            selector = restriction.value
            if restriction.prepared is not None:
                return restriction.prepared.matches(value, generator_budget=generator_budget)
            target = value
            if isinstance(selector, GeneratorSelector):
                return self._generator_matches(selector, target, generator_budget)
            if isinstance(selector, Selector):
                if isinstance(selector.root, ConcreteDefinition):
                    return _query_match(
                        selector.root, target, strict=selector.strict,
                        class_match=selector.cls_policy,
                    )
                return _query_match(
                    selector.root, target, strict=selector.strict,
                    class_match=selector.cls_policy,
                )
            if isinstance(selector, ConcreteDefinition):
                return _query_match(
                    selector, target, strict=True, class_match="exact",
                )
            return isinstance(selector, Definition) and _query_match(
                selector, target, strict=False, class_match="selector"
            )
        if restriction.kind == "object_id":
            from ..node import Node, _all_nodes
            if isinstance(value, Node):
                return any(node.object_id == restriction.value for node in _all_nodes(value, quoted=False))
            return False
        if restriction.kind == "namespace":
            from ..node import Node, _all_nodes
            if isinstance(value, Node):
                return any(node.object_id is not None and node.object_id.namespace[:len(restriction.value)] == restriction.value
                           for node in _all_nodes(value, quoted=False))
            return False
        if restriction.kind == "contains":
            from ..node import Node, _owned_nodes
            if isinstance(value, Node):
                target = restriction.value
                return any(path and node.object_projection_equal(target)
                           for path, node in _owned_nodes(value))
            return False
        if restriction.kind == "state_hash":
            from ..node import Node, _all_nodes
            if isinstance(value, Node):
                return any(node.state is not None and node.state.key.codec_hash == restriction.value for node in _all_nodes(value, quoted=False))
            return False
        if restriction.kind == "stored":
            return any(fact.is_stored(value) for fact in facts)
        if restriction.kind == "cached":
            return value in capture.cache_knowledge(
                restriction.scope.repo, weak=restriction.value,
            )
        if restriction.kind == "alias":
            return self._matches_alias(value, restriction.value, facts)
        if restriction.kind == "metadata":
            return self._matches_metadata(value, restriction.value, facts)
        raise QueryDomainError("Query V3 restriction is unsupported.")

    @staticmethod
    def _generator_matches(selector, target, budget) -> bool:
        budget.consume()
        if not _query_match(selector.prefilter.root, target, strict=False, class_match="exact"):
            return False
        return selector.matches(target)

    @staticmethod
    def _matches_alias(value, alias, facts) -> bool:
        from .model import QueryError

        targets = [fact.node_aliases[alias] for fact in facts if fact.node_aliases.get(alias) is not None]
        if any(kind != targets[0][0] or not target.graph_equal(targets[0][1]) for kind, target in targets[1:]):
            raise QueryError("Query V3 alias authority conflicts.")
        return bool(targets) and value is not None and value.graph_equal(targets[0][1])

    @staticmethod
    def _source_evidence(source):
        """Return the same detached token used by U2 Store contribution capture."""

        from ..store.store import Store
        from .source import RepoSource, StoreSource
        from .identity import SourceEvidence

        if isinstance(source, StoreSource):
            source = source.store
        if isinstance(source, RepoSource):
            source = source.repo
        if isinstance(source, Store):
            return SourceEvidence.from_source(source.authority_fence_key())
        return SourceEvidence.from_source(source)

    @staticmethod
    def _matches_metadata(value, predicate, facts, *, kind=None) -> bool:
        from .metadata import (
            _MISSING, _leaves, _lineage_projection, _snapshot_projection,
            evaluate_captured_metadata_predicate, predicate_requires_state,
        )
        from .model import QueryError
        from .source import _MetadataReadFailure
        from ..node import Node
        if isinstance(value, Node):
            from .identity import _identity_kind
            domain = _identity_kind(value) if kind is None else kind
            if domain == "cdef" or predicate_requires_state(predicate) and domain != "state_ref":
                return False

        if not isinstance(value, Node):
            return False
        projections = {}
        for scope in {leaf.field.scope for leaf in _leaves(predicate)}:
            values = []
            for fact in facts:
                try:
                    captured = fact.captured_metadata(value, scope)
                except KeyError:
                    continue
                values.append(captured)
            if not values:
                raise QueryError("Query V3 metadata authority is unavailable.")
            if any(isinstance(item, _MetadataReadFailure) for item in values):
                raise QueryError("Query V3 metadata read failed.")
            if any(item != values[0] for item in values[1:]):
                raise QueryError("Query V3 metadata authority conflicts.")
            captured = values[0]
            if scope in {"object", "state"}:
                projections[scope] = _MISSING if captured is None else captured
            elif scope == "lineage":
                projections[scope] = _lineage_projection(captured)
            else:
                projections[scope] = _snapshot_projection(captured)
        return evaluate_captured_metadata_predicate(predicate, value, projections)

    def _last_selector(self):
        from ..definition import ConcreteDefinition, Definition
        from ..selector import Selector

        for restriction in reversed(self.restrictions):
            if restriction.kind != "sel":
                continue
            value = restriction.value
            if isinstance(value, Selector):
                return value
            if isinstance(value, (Definition, ConcreteDefinition)):
                return Selector(
                    value,
                    exact_root=value if isinstance(value, ConcreteDefinition) else None,
                )
        return None


@dataclass(frozen=True, slots=True)
class _RelationshipClosure:
    """Deferred relationship expansion applied after an input identity plan."""

    input_query: IdentityQuery
    edges: Any

    def collect(self, *, capture=None):
        """Expand captured input identities without introducing source reads."""

        from .identity import IdentitySet
        from .source import SourceCapture
        from .relationships import relationship_closure

        capture = SourceCapture(self.input_query) if capture is None else capture
        roots = self.input_query._collect_with_capture(capture)
        members = []
        for root in roots:
            for value in relationship_closure(
                    (root,), edges=self.edges, max_depth=capture.max_depth_limit,
            ):
                members.extend((value, source) for source in roots.evidence_for(root).sources)
                if not roots.evidence_for(root).sources:
                    members.append(value)
        return IdentitySet(members, bounded=roots.bounded)


@dataclass(frozen=True, slots=True)
class _RelationshipProjection:
    """Deferred existential owner or target projection over an occurrence plan."""

    occurrence_query: "OccurrenceQuery"
    projection: str

    def collect(self, *, capture=None):
        """Project identities without materializing raw occurrence paths."""

        from .identity import IdentitySet
        from .source import SourceCapture

        capture = SourceCapture(self.occurrence_query.roots) if capture is None else capture
        roots = self.occurrence_query._capture_roots(capture)
        members = []
        for value, sources in self.occurrence_query._project(self.projection, roots, capture):
            members.extend((value, source) for source in sources)
            if not sources:
                members.append(value)
        fixed = self.occurrence_query.fixed
        result = IdentitySet(
            members, bounded=roots.bounded or (fixed.bounded if fixed is not None else False),
        )
        if self.projection == "owners" and fixed is None:
            from .identity import identity_key
            result = IdentitySet._from_entries(
                {key: (value, evidence) for key, (value, evidence) in roots._entries.items()
                 if identity_key(value) in result._entries}, bounded=result.bounded,
            )
        return result


@dataclass(frozen=True, slots=True)
class OccurrenceQuery:
    """Compose deferred strict non-empty Query V3 relationship occurrences.

    The query traverses only identities retained by ``roots``. Its raw terminal
    preserves every non-empty typed path; ``owners`` and ``targets`` use direct
    existential traversal and therefore do not inherit ``max_occurrences``.

    Attributes:
        roots: Identity query supplying explicit relationship roots.
        selector: Optional target selector.
        edges: Retained directed relationship policy.
        through_kinds: Required kinds on each matching typed path.
        path_filter: Optional exact typed or graph-field path restriction.
        occurrence_limit: Optional visible raw-output cap.
        max_depth_limit: Optional traversal depth cap.
        target_kind_filter: Optional complete identity kinds retained at terminals.

    Evaluation remains deferred until an explicit terminal and only inspects
    detached identities plus captured authority required by metadata filters.
    Root terminal controls also govern target verification and external metadata
    scopes. Projections inherit those controls and this plan's depth limit; an
    explicit outer projection override governs the entire nested expression.
    Complete producer and metadata-scope authority is validated together before
    filtering, even for empty domains; scope holders do not become candidates.
    Root refresh lineage is shared by raw terminals and both projections; a new
    target metadata scope extends inherited requests without reopening existing
    targets. Fixed OccurrenceSet refinements are detached from live requests.
    Maintenance failures, self-reentry, and owner/waiter interruption follow the
    IdentityQuery lifecycle before separate fresh evaluation cuts.
    """

    roots: IdentityQuery
    selector: Any | None = None
    edges: Any = None
    through_kinds: frozenset[Any] = frozenset()
    path_filter: Any | None = None
    occurrence_limit: int | None = None
    max_depth_limit: int | None = None
    target_kind_filter: frozenset[str] | None = None
    fixed: Any | None = None
    metadata_restrictions: tuple[tuple[Any, Any], ...] = ()
    additional_selectors: tuple[Any, ...] = ()

    @classmethod
    def from_set(cls, occurrences) -> "OccurrenceQuery":
        """Refine captured occurrences without adopting a live producer.

        Args:
            occurrences: Detached :class:`OccurrenceSet` membership and evidence.

        Returns:
            A query restricted to supplied fixed occurrences, with no inherited
            live refresh request from evidence or provenance.

        Raises:
            TypeError: If ``occurrences`` is not an OccurrenceSet.

        Side Effects:
            None. No external authority is adopted or read.
        """

        from .identity import IdentitySet, OccurrenceSet
        from .relationships import EdgePolicy

        if not isinstance(occurrences, OccurrenceSet):
            raise TypeError("OccurrenceQuery.from_set requires an OccurrenceSet.")
        return cls(IdentityQuery.from_set(IdentitySet()), edges=EdgePolicy.ALL, fixed=occurrences)

    def __post_init__(self) -> None:
        from .identity import IdentitySet, OccurrenceSet
        from .relationships import EdgePolicy, RelationshipKind, RelationshipPath
        from ..utils.graph.path import GraphPath

        if not isinstance(self.roots, IdentityQuery):
            raise TypeError("OccurrenceQuery roots must be an IdentityQuery.")
        if self.fixed is not None and not isinstance(self.fixed, OccurrenceSet):
            raise TypeError("OccurrenceQuery fixed source must be an OccurrenceSet.")
        if not isinstance(self.edges, EdgePolicy):
            raise TypeError("OccurrenceQuery edges must be an EdgePolicy.")
        if not isinstance(self.through_kinds, frozenset) or not all(
                isinstance(kind, RelationshipKind) for kind in self.through_kinds
        ):
            raise TypeError("OccurrenceQuery through kinds must be RelationshipKind values.")
        if self.path_filter is not None and not isinstance(
                self.path_filter, (RelationshipPath, GraphPath)
        ):
            raise TypeError("OccurrenceQuery path must be a RelationshipPath or GraphPath.")
        if self.occurrence_limit is not None and (
                type(self.occurrence_limit) is not int or self.occurrence_limit < 0
        ):
            raise ValueError("max_occurrences must be a non-negative exact int or None.")
        if self.max_depth_limit is not None and (
                type(self.max_depth_limit) is not int or self.max_depth_limit < 0
        ):
            raise ValueError("max_depth must be a non-negative exact int or None.")
        if (
                self.target_kind_filter is not None
                and not self.target_kind_filter <= {"cdef", "object_ref", "state_ref"}):
            raise ValueError("OccurrenceQuery target kinds are unsupported.")
        if self.selector is not None:
            # Reuse the U3 selector validator without evaluating any source.
            IdentityQuery.from_set(IdentitySet()).sel(self.selector)
        for selector in self.additional_selectors:
            IdentityQuery.from_set(IdentitySet()).sel(selector)

    def sel(self, value=None) -> "OccurrenceQuery":
        """Conjoin a V3-compatible target selector without changing roots.

        Target predicates use the same receiving-role interpretation as identity
        queries, direct matching and compiled predicates; quotations remain exact.

        Args:
            value: Any selector accepted by :meth:`IdentityQuery.sel`, or
                ``None`` for an immutable no-op.

        Returns:
            An immutable occurrence query with the target restriction appended.

        Raises:
            TypeError: Immediately if the selector is unsupported.

        Side Effects:
            None. Target matching remains deferred until a terminal executes.
        """

        if value is None:
            return self
        if self.selector is not None:
            return replace(self, additional_selectors=(*self.additional_selectors, value))
        return replace(self, selector=value)

    def where(self, predicate, *, scope=None) -> "OccurrenceQuery":
        """Restrict eligible occurrence targets using one captured authority scope.

        Args:
            predicate: Valid object, state, lineage, or snapshot predicate.
            scope: Store or Repo authority; defaults only for a live producer.

        Returns:
            An immutable target-restricted occurrence query extending root refresh
            lineage to the selected metadata scope, without source acquisition.

        Raises:
            QueryDomainError: If a fixed source has no explicit authority scope.
            TypeError: If the predicate or source is unsupported.

        Side Effects:
            None until a terminal captures target metadata under source fences.
        """

        from .metadata import _require_predicate

        selected = self.roots.default_scope if scope is None else IdentityQuery._normalize_scope(scope)
        if selected is None:
            raise QueryDomainError("Fixed occurrences require an explicit scope for metadata.")
        return replace(
            self, roots=self.roots._with_refresh_scope(selected),
            metadata_restrictions=(*self.metadata_restrictions, (_require_predicate(predicate), selected)),
        )

    def cdefs(self) -> "OccurrenceQuery":
        """Restrict occurrence targets to CDefs without changing paths."""

        return replace(
            self,
            target_kind_filter=self._narrow_target_kinds("cdef"),
        )

    def object_refs(self) -> "OccurrenceQuery":
        """Restrict occurrence targets to ObjectRefs without expansion."""

        return replace(
            self,
            target_kind_filter=self._narrow_target_kinds("object_ref"),
        )

    def state_refs(self) -> "OccurrenceQuery":
        """Restrict occurrence targets to StateRefs without expansion."""

        return replace(
            self,
            target_kind_filter=self._narrow_target_kinds("state_ref"),
        )

    def target_kind(self, kind: str) -> "OccurrenceQuery":
        """Restrict targets to one explicit V3 identity kind.

        Args:
            kind: ``"cdef"``, ``"object_ref"``, or ``"state_ref"``.

        Returns:
            An immutable narrowed occurrence query.

        Raises:
            ValueError: If ``kind`` is unsupported.

        Side Effects:
            None until a terminal executes.
        """

        if kind not in {"cdef", "object_ref", "state_ref"}:
            raise ValueError("OccurrenceQuery target kind is unsupported.")
        return replace(
            self,
            target_kind_filter=self._narrow_target_kinds(kind),
        )

    def _narrow_target_kinds(self, kind: str) -> frozenset[str]:
        current = (
            frozenset(("cdef", "object_ref", "state_ref"))
            if self.target_kind_filter is None
            else self.target_kind_filter
        )
        return current & frozenset((kind,))

    def through(self, kind) -> "OccurrenceQuery":
        """Require one relationship kind on each retained typed path.

        Args:
            kind: RelationshipKind that must occur on the path.

        Returns:
            An immutable path-restricted occurrence query.

        Raises:
            TypeError: If ``kind`` is not a RelationshipKind.

        Side Effects:
            None until a terminal traverses relationships.
        """

        from .relationships import RelationshipKind

        if not isinstance(kind, RelationshipKind):
            raise TypeError("OccurrenceQuery through requires a RelationshipKind.")
        return replace(self, through_kinds=self.through_kinds | frozenset((kind,)))

    def path(self, value) -> "OccurrenceQuery":
        """Require an exact RelationshipPath or concatenated GraphPath.

        Args:
            value: Exact typed relationship path or graph-field path.

        Returns:
            An immutable path-restricted occurrence query.

        Raises:
            TypeError: If ``value`` is not a RelationshipPath or GraphPath.

        Side Effects:
            None until a terminal traverses relationships.
        """

        from .relationships import RelationshipPath
        from ..utils.graph.path import GraphPath

        if not isinstance(value, (RelationshipPath, GraphPath)):
            raise TypeError("OccurrenceQuery path requires a RelationshipPath or GraphPath.")
        return replace(self, path_filter=value)

    def max_occurrences(self, limit: int | None) -> "OccurrenceQuery":
        """Set the raw-occurrence cap without bounding direct projections.

        Args:
            limit: Non-negative exact occurrence count, or ``None`` for no cap.

        Returns:
            An immutable occurrence query carrying the output cap.

        Raises:
            ValueError: If ``limit`` is negative, inexact, or not ``None``.

        Side Effects:
            None until a raw occurrence terminal executes.
        """

        if limit is not None and (type(limit) is not int or limit < 0):
            raise ValueError("max_occurrences must be a non-negative exact int or None.")
        return replace(self, occurrence_limit=limit)

    def take(self, limit: int) -> "OccurrenceSet":
        """Return a fixed canonical prefix without collecting all raw paths.

        Args:
            limit: Non-negative exact number of globally distinct occurrences.

        Returns:
            A bounded OccurrenceSet with its requested limit and captured evidence.

        Raises:
            ValueError: If the limit is not an exact non-negative integer.

        Side Effects:
            Evaluates selected roots and necessary metadata under a retryable cut;
            zero-limit requests validate statically without reading sources.
        """

        from .identity import OccurrenceSet

        if type(limit) is not int or limit < 0:
            raise ValueError("take limit must be a non-negative exact int.")
        if limit == 0:
            return OccurrenceSet(bounded=True, requested_limit=0)
        return self.roots._run_terminal(lambda cut: self._take_with_capture(cut, limit), occurrence=self)

    def _take_with_capture(self, capture, limit):
        from .identity import OccurrenceSet

        roots = self._capture_roots(capture)
        selected = []
        for occurrence in self._iter_occurrences(capture, roots=roots):
            sources = (
                self.fixed.evidence_for(occurrence)
                if self.fixed is not None else roots.evidence_for(occurrence.owner)
            )
            selected.append((occurrence.key, (occurrence, sources)))
            selected.sort(key=cmp_to_key(_compare_bounded_occurrences))
            if len(selected) > limit:
                selected.pop()
        return OccurrenceSet._from_entries(
            dict(selected), bounded=True, requested_limit=limit,
        )

    def max_depth(self, limit: int | None) -> "OccurrenceQuery":
        """Set a failing relationship-depth safety budget for traversal.

        Args:
            limit: Non-negative exact depth, or ``None`` for no bound.

        Returns:
            An immutable occurrence query carrying the traversal budget.

        Raises:
            ValueError: If ``limit`` is negative, inexact, or not ``None``.

        Side Effects:
            None until a terminal traverses relationships.
        """

        if limit is not None and (type(limit) is not int or limit < 0):
            raise ValueError("max_depth must be a non-negative exact int or None.")
        return replace(self, max_depth_limit=limit)

    def collect(self):
        """Evaluate typed raw occurrences into a fixed OccurrenceSet.

        Returns:
            A deterministic fixed result with detached evidence and visible bounds.

        Raises:
            QueryError: If root capture, metadata validation, or traversal budgets
                fail.

        Side Effects:
            Reads root authority and required target metadata under retryable cuts.
        """

        return self.roots._run_terminal(self._collect_with_capture, occurrence=self)

    def iter(self) -> Generator[Any, None, None]:
        """Yield typed occurrences incrementally in deterministic traversal order.

        Returns:
            A single-use, closeable generator of Occurrence values. Roots use
            identity order; paths use deterministic depth-first relationship
            order, rather than globally sorting all emitted occurrences as
            ``collect()`` does. Raw occurrence caps remain in effect.

        Raises:
            QueryError: On advancement for root/metadata authority, policy or
                verification failures, a post-output recapture, or a different
                consumer process/thread. Traversal errors and interruptions
                propagate without restarting already emitted output.

        Side Effects:
            No work occurs before first advancement. Root capture, necessary
            metadata validation and permitted refresh precede lazy path matching;
            intermediate root/algebra stages may require fixed membership. A
            zero raw cap reads nothing. No Store locks/readers span yields. Close
            abandoned generators (for example with contextlib.closing) to release
            their detached snapshot; independent iterators may run concurrently.
        """

        if self.occurrence_limit == 0:
            return
        yield from self.roots._iterate_terminal(self._iter_occurrences, occurrence=self)

    def _collect_with_capture(self, capture):
        """Capture roots and target metadata in the same retryable terminal."""

        from .identity import OccurrenceSet
        from .relationships import iter_relationship_occurrences

        roots = self._capture_roots(capture)
        matches = self._target_matcher(roots, capture)
        if self.fixed is not None:
            members = []
            for occurrence in self._iter_fixed_occurrences(matches=matches):
                sources = self.fixed.evidence_for(occurrence).sources
                members.extend((occurrence, source) for source in sources)
                if not sources:
                    members.append(occurrence)
            return OccurrenceSet(
                members,
                bounded=self.fixed.bounded or self.occurrence_limit is not None,
                requested_limit=self.fixed.requested_limit if self.occurrence_limit is None else self.occurrence_limit,
            )
        occurrences = iter_relationship_occurrences(
            roots,
            matches,
            edges=self.edges,
            through=self.through_kinds,
            path=self.path_filter,
            max_occurrences=self.occurrence_limit,
            max_depth=capture.max_depth_limit,
        )
        members = []
        for occurrence in occurrences:
            sources = roots.evidence_for(occurrence.owner).sources
            members.extend((occurrence, source) for source in sources)
            if not sources:
                members.append(occurrence)
        return OccurrenceSet(
            members, bounded=self.occurrence_limit is not None or roots.bounded,
        )

    def count(self) -> int:
        """Return the distinct raw typed-occurrence count.

        Returns:
            Number of retained occurrences after any explicit raw-output cap.

        Raises:
            QueryError: If root capture, metadata validation, or traversal fails.

        Side Effects:
            Executes metadata traversal without constructing a complete fixed
            result. Covered indexed predicates use certified primitive graphs
            with fresh source-byte/declaration checks, avoiding Node decoding.
            Permitted refresh may rebuild older derived coverage once. Other
            unbounded ordinary predicates use DAG suffix counts rather
            than enumerating every shared path; explicit caps/path/depth controls
            and Generator/runtime matcher predicates retain streaming evaluation.
        """

        return self.roots._run_terminal(self._count_occurrences, occurrence=self)

    def _count_occurrences(self, capture):
        from ..generator import GeneratorSelector
        from ..selector import QueryPredicate
        from .relationships import count_relationship_occurrences
        from .indexed_count import _try_count

        indexed = _try_count(self, capture)
        if indexed is not None:
            return indexed

        def has_support(value):
            return isinstance(value, GeneratorSelector) or isinstance(value, QueryPredicate) and (
                value.kind == "support" or any(has_support(operand) for operand in value.operands))
        selectors = ((self.selector,) if self.selector is not None else ()) + self.additional_selectors
        prepared_selectors = tuple(_V3Restriction("sel", value).prepared for value in selectors)
        if (self.fixed is not None or self.occurrence_limit is not None or self.path_filter is not None
                or self.through_kinds or capture.max_depth_limit is not None
                or self.metadata_restrictions or any(has_support(value) for value in selectors)
                or any(item is None or item.runtime_matchers for item in prepared_selectors)):
            return sum(1 for _ in self._iter_occurrences(capture))
        roots = self._capture_roots(capture)
        from ..definition import ConcreteDefinition
        from ..node import Node
        from ..node_prepare import NodePreparation
        from .identity import identity_key

        owners = []

        def preparation(value):
            if not isinstance(value, (Node, ConcreteDefinition)):
                return None
            for owner in reversed(owners):
                if id(value) in owner._slots:
                    return owner
            owner = NodePreparation((value,), previous=owners[-1] if owners else None)
            owners.append(owner)
            return owner

        matches = self._target_matcher(roots, capture, node_preparation=preparation)
        count, seen = 0, set()
        for root in roots:
            key = identity_key(root)
            if key in seen:
                continue
            seen.add(key)
            owners.clear()
            preparation(root)
            count += count_relationship_occurrences((root,), matches, edges=self.edges)
        return count

    def exists(self) -> bool:
        """Return whether one qualified occurrence exists.

        Returns:
            ``True`` after the first valid occurrence, otherwise ``False``.

        Raises:
            QueryError: If root capture, metadata validation, or traversal fails.

        Side Effects:
            Executes only traversal work needed for a conclusive answer.
        """

        return self.roots._run_terminal(lambda cut: next(self._iter_occurrences(cut), None) is not None, occurrence=self)

    def one(self):
        """Return the sole qualified occurrence.

        Returns:
            The one complete typed occurrence.

        Raises:
            QueryCardinalityError: If zero or multiple occurrences remain.
            QueryError: If root capture, metadata validation, or traversal fails.

        Side Effects:
            Executes enough traversal to prove singleton cardinality.
        """

        occurrences = self.roots._run_terminal(self._up_to_two_occurrences, occurrence=self)
        if len(occurrences) != 1:
            raise QueryCardinalityError(
                f"Expected exactly one occurrence, found {len(occurrences)}."
            )
        return occurrences[0]

    def one_or_none(self):
        """Return zero or one occurrence while rejecting ambiguity.

        Returns:
            The sole occurrence, or ``None`` when no occurrence remains.

        Raises:
            QueryCardinalityError: If multiple occurrences remain.
            QueryError: If root capture, metadata validation, or traversal fails.

        Side Effects:
            Executes enough traversal to prove at-most-one cardinality.
        """

        occurrences = self.roots._run_terminal(self._up_to_two_occurrences, occurrence=self)
        if len(occurrences) > 1:
            raise QueryCardinalityError(
                f"Expected zero or one occurrence, found {len(occurrences)}."
            )
        return occurrences[0] if occurrences else None

    def owners(self) -> IdentityQuery:
        """Return an existential owner IdentityQuery inheriting root controls and lineage.

        Raw occurrence caps do not bound this projection. Explicit controls on
        the returned query govern all nested execution; capture/budget/authority
        errors remain visible at its terminals. Construction reads no sources.
        """

        return replace(
            self.roots, source=_RelationshipProjection(self, "owners"), restrictions=(),
            take_limit=None, max_depth_limit=self.max_depth_limit,
        )

    def targets(self) -> IdentityQuery:
        """Return an existential target IdentityQuery inheriting root controls and lineage.

        Raw occurrence caps do not bound this projection. Explicit controls on
        the returned query govern roots and targets; terminal failures are not
        suppressed. Construction reads no sources and does not load targets.
        """

        return replace(
            self.roots, source=_RelationshipProjection(self, "targets"), restrictions=(),
            take_limit=None, max_depth_limit=self.max_depth_limit,
        )

    def _project(self, projection: str, roots, capture):
        from .relationships import iter_relationship_owners, iter_relationship_targets

        matches = self._target_matcher(roots, capture)
        if self.fixed is not None:
            for occurrence in self._iter_fixed_occurrences(ignore_limit=True, matches=matches):
                yield (
                    occurrence.owner if projection == "owners" else occurrence.target,
                    self.fixed.evidence_for(occurrence).sources,
                )
            return
        walker = (
            iter_relationship_owners if projection == "owners" else iter_relationship_targets
        )
        for root in roots:
            for value in walker(
                (root,), matches, edges=self.edges,
                through=self.through_kinds, path=self.path_filter,
                max_depth=capture.max_depth_limit,
            ):
                yield value, roots.evidence_for(root).sources

    def _iter_occurrences(self, capture, *, roots=None):
        """Stream raw occurrences while retaining source evaluation once per terminal."""

        from .relationships import iter_relationship_occurrences

        roots = self._capture_roots(capture) if roots is None else roots
        matches = self._target_matcher(roots, capture)
        if self.fixed is not None:
            yield from self._iter_fixed_occurrences(matches=matches)
            return
        yield from iter_relationship_occurrences(
            roots,
            matches,
            edges=self.edges,
            through=self.through_kinds,
            path=self.path_filter,
            max_occurrences=self.occurrence_limit,
            max_depth=capture.max_depth_limit,
        )

    def _iter_fixed_occurrences(self, *, ignore_limit=False, matches):
        """Restrict captured paths without expanding them or reading a source."""

        from .relationships import RelationshipPath, _path_matches, _through_matches

        emitted = 0
        if self.occurrence_limit == 0 and not ignore_limit:
            return
        for occurrence in self.fixed:
            if not matches(occurrence.target):
                continue
            path = occurrence.path
            if self.path_filter is not None:
                if isinstance(path, RelationshipPath):
                    if not _path_matches(path, self.path_filter):
                        continue
                elif path != self.path_filter:
                    continue
            if self.through_kinds and (
                not isinstance(path, RelationshipPath)
                or not _through_matches(path, self.through_kinds)
            ):
                continue
            yield occurrence
            emitted += 1
            if not ignore_limit and self.occurrence_limit is not None and emitted >= self.occurrence_limit:
                return

    def _up_to_two_occurrences(self, capture):
        """Retain only the cardinality evidence needed by singleton terminals."""

        occurrences = []
        for occurrence in self._iter_occurrences(capture):
            occurrences.append(occurrence)
            if len(occurrences) == 2:
                break
        return occurrences

    def _metadata_query(self):
        """Declare target scope demand without admitting metadata holders."""

        from .identity import IdentitySet

        query = IdentityQuery.from_set(IdentitySet())
        for predicate, scope in self.metadata_restrictions:
            query = query.where(predicate, scope=scope)
        return query

    def _preflight_complete_sources(self, capture, *, producer_captured=False):
        """Select complete root and target scope cuts for one authority proof."""

        return (
            *self.roots._preflight_complete_sources(capture, producer_captured=producer_captured),
            *self._metadata_query()._preflight_complete_sources(capture),
        )

    def _capture_roots(self, capture):
        """Validate selected authority before filtering roots or traversing targets."""

        if self.metadata_restrictions:
            capture.capture_stores(self._preflight_complete_sources(capture))
        roots = self._candidate_roots(capture)._collect_with_capture(capture)
        if self.metadata_restrictions:
            capture.capture_stores(self._preflight_complete_sources(capture, producer_captured=True))
        return roots

    def _candidate_roots(self, capture):
        """Push only view-invariant exact target constraints into owner discovery.

        Bounds, metadata validation, facet-sensitive and unsupported predicates
        retain their original universe. SQL can only remove impossible owners;
        ordinary relationship traversal still proves every returned occurrence.
        """
        from .source import node_query_stores
        from ..definition import Definition
        from ..node import _all_nodes

        query = self.roots
        if (self.fixed is not None or self.metadata_restrictions or self.max_depth_limit is not None
                or capture.max_verify_limit is not None
                or query.take_limit is not None or query.max_depth_limit is not None
                or any(r.kind not in {"sel", "kind", "object_id", "namespace"} for r in query.restrictions)
                or any(r.kind == "kind" and r.value == "local_state" for r in query.restrictions)
                or node_query_stores(query, capture) is None):
            return query
        for selector in ((self.selector,) if self.selector is not None else ()) + self.additional_selectors:
            prepared = _V3Restriction("sel", selector).prepared
            if (prepared is None or prepared.runtime_matchers or prepared.predicate.kind != "node"
                    or not (prepared.strict or prepared.class_match == "exact")):
                continue
            root = prepared.predicate.value
            if (not isinstance(root, Definition) or root.cls is None
                    or any(not isinstance(node, Definition) or node.object_id is not None or node.state is not None
                           for node in _all_nodes(root, quoted=False))):
                continue
            query = replace(query, restrictions=(*query.restrictions, _V3Restriction("nested_candidates", (prepared, self.edges))))
        return query

    def _target_matcher(self, roots, capture, *, node_preparation=None):
        """Admit targets and validate metadata under the existing terminal owner."""

        from .identity import IdentitySet, identity_key
        from .relationships import iter_relationship_targets

        if not self.metadata_restrictions:
            query = IdentityQuery.from_set(IdentitySet())
            for selector in ((self.selector,) if self.selector is not None else ()) + self.additional_selectors:
                query = query.sel(selector)

            ordinary = all(item.prepared is not None and not item.prepared.runtime_matchers
                           and item.prepared.predicate.kind == "node"
                           for item in query.restrictions)
            matched = {}
            from .source import _NodeOwnerCache
            admissions = _NodeOwnerCache(8 * 1024 * 1024, 8 * 1024 * 1024)

            def excludes_class(item, value):
                from ..node import Node

                prepared = item.prepared
                if (prepared is not None and prepared.predicate.kind == "node" and isinstance(value, Node)
                        and (prepared.strict or prepared.class_match == "exact")):
                    root = prepared.predicate.value
                    return root.cls is not None and not _query_match_class(
                        root.cls, value.cls, strict=prepared.strict, class_match=prepared.class_match)
                return False

            def matches(value):
                from ..node import Node

                marker = value._view if ordinary and isinstance(value, Node) else None
                if marker is not None and marker in matched:
                    return matched[marker]
                if (ordinary and node_preparation is not None and capture.max_verify_limit is None
                        and any(excludes_class(item, value) for item in query.restrictions)):
                    # A pure exact-class miss is not a target verification
                    # candidate. Explicit admission bounds retain the original
                    # per-target reservation before predicate evaluation.
                    if marker is not None:
                        matched[marker] = False
                    return False
                owner = node_preparation(value) if ordinary and node_preparation is not None else None
                if owner is None:
                    capture.reserve((value,))
                    kind = identity_key(value).kind if self.target_kind_filter is not None else None
                else:
                    from .identity import IdentityKey, _identity_kind
                    kind, digest = _identity_kind(value), owner.digest(value)
                    certificate = kind, digest, owner._flat(owner._slot(value))
                    key = admissions.get(certificate)
                    if key is None:
                        key = IdentityKey(kind, digest, value)
                        capture.reserve_keys((key,))
                        # The capture already owns every admitted value. This
                        # lookup retains only additional normalized evidence.
                        admissions.retain(certificate, key, 512 + 4 * len(certificate[2]))
                if self.target_kind_filter is not None and kind not in self.target_kind_filter:
                    return False
                def accepts(item):
                    prepared = item.prepared
                    if excludes_class(item, value):
                        return False
                    if owner is not None:
                        return prepared.matches(value, generator_budget=capture.witness_budget(), prepared=owner)
                    return query._matches(item, value, None, capture, capture.witness_budget())
                result = all(accepts(item) for item in query.restrictions)
                if marker is not None:
                    matched[marker] = result
                return result

            return matches

        if self.fixed is not None:
            candidates = (
                occ.target for occ in self._iter_fixed_occurrences(
                    ignore_limit=True, matches=lambda value: True,
                )
            )
        else:
            candidates = iter_relationship_targets(
                roots, lambda value: True, edges=self.edges,
                through=self.through_kinds, path=self.path_filter,
                max_depth=capture.max_depth_limit,
            )
        query = replace(self._metadata_query(), source=IdentitySet(candidates))
        for selector in ((self.selector,) if self.selector is not None else ()) + self.additional_selectors:
            query = query.sel(selector)
        qualified = {identity_key(value) for value in query._collect_with_capture(capture)}
        return lambda value: (
            identity_key(value) in qualified
            and (self.target_kind_filter is None or identity_key(value).kind in self.target_kind_filter)
        )

    def __bool__(self) -> bool:
        raise TypeError("OccurrenceQuery requires an explicit terminal.")
