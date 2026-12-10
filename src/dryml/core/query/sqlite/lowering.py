"""Lower query predicates to conservative SQLite candidate relations.

Source authority and exact residual matching establish accepted results. These
prefilters retain occurrence correlation and enforce the caller's scan policy.
"""

from __future__ import annotations


def _quoted_root_identity_paths(node):
    """Yield encoded ordered paths and required identity pins at quotation roots.

    The Node codec supplies the same typed value paths as existing edge/facet
    rows. Only the immediate quoted root is inspected; quotation does not become
    discovery traversal. Unordered positions are not portable correlation keys.
    These necessary constraints never replace exact quoted-graph matching.
    """
    from ...node_codec import _describe_node
    from ...node import Node
    from ...links import DefLink
    from ...quoted import QuotedDef
    from ...freeze import FrozenSet
    from ...template import _template_children

    def has_pin(value):
        if isinstance(value, QuotedDef):
            return getattr(value.value, "object_id", None) is not None
        if isinstance(value, (Node, set, frozenset, FrozenSet)):
            return False
        if isinstance(value, DefLink):
            return has_pin(value.target)
        return any(has_pin(child) for child in _template_children(value))

    # Most exact recipes contain no quoted identity constraints. Avoid encoding
    # their arrays and complete constructor metadata just to discover that fact.
    if not any(has_pin(value) for value in node.parameters.values()):
        return
    nodes = []

    def remember(value):
        nodes.append(value)
        return len(nodes) - 1

    def walk(value, path=()):
        if isinstance(value, dict):
            tag = value.get("tag")
            if tag in {"set", "frozenset", "leaf", "array", "numpy-scalar"}:
                return
            if tag == "quote":
                target = value["value"]
                if target.get("tag") == "node":
                    identity = getattr(nodes[target["slot"]], "object_id", None)
                    if identity is not None:
                        yield path + (("field", "value"),), identity
                return
            for key, child in value.items():
                yield from walk(child, path + (("field", key),))
        elif isinstance(value, list):
            for index, child in enumerate(value):
                yield from walk(child, path + (("index", index),))

    yield from walk(_describe_node(node, remember))


def _store_discovery_relation(query, *, scan_admission=None, class_seek=False):
    """Compile necessary format-4 predicates with occurrence correlation intact.

    Returns (family, where SQL, parameters, required seek index). Prefilters only;
    detached authority and exact Node residuals establish the answer. Identity,
    full-StateKey and scalar anchors seek local postings, propagating only through
    direct occurrence-correlated edges. Unsupported predicates call the terminal's
    scan admission before source inventory or index recovery.
    """
    from ...selector import QueryPredicate, Selector
    from ...definition import ConcreteDefinition
    from ...symbol import ImportRef, maybe_symbol_ref
    from ..._value_json import _value_to_json
    from ...node import Node
    from ..relationships import _local_discovery_tokens, _local_discovery_edges
    from ...store.records import _json_bytes
    kinds = [r.value for r in query.restrictions if r.kind == "kind"]
    local = "local_state" in kinds
    family, terms, params = ("manifest" if local else "discovery"), [], []
    payload = "CAST(p.payload AS TEXT)"
    if local:
        for item in query.restrictions:
            if item.kind == "origin":
                digest = item.value.creation_digest()
                prefix = "states/" + digest[:2] + "/" + digest + "/"
                terms.append("p.source >= ? AND p.source < ?")
                params.extend((prefix, prefix + "\uffff"))
            elif item.kind == "compatible":
                terms.append("json_extract(CAST(p.payload AS TEXT),'$.key.cdef_digest') IN "
                             "(SELECT json_extract(CAST(c.payload AS TEXT),'$.digest') FROM store_projection_rows c "
                             "WHERE c.family='creation' AND json_extract(CAST(c.payload AS TEXT),'$.compatibility_digest')=?)")
                params.append(item.value.compatibility_fingerprint())
        if any(r.kind == "compatible" for r in query.restrictions) and not any(r.kind in {"origin", "state_key"} for r in query.restrictions):
            if scan_admission is not None:
                scan_admission()
        if any(r.kind == "sel" for r in query.restrictions) and not any(r.kind in {"origin", "state_key"} for r in query.restrictions):
            if scan_admission is not None:
                scan_admission()
        return family, " AND ".join(terms) or "1", tuple(params), None
    for kind in kinds:
        terms.append(f"json_extract({payload}, '$.kind')=?")
        params.append(kind)
    if any(r.kind == "stored" and r.scope == query.source for r in query.restrictions):
        terms.append(f"json_extract({payload}, '$.stored')=1")
    from ..source import RetainedRepoLookupSource
    if isinstance(query.source, RetainedRepoLookupSource):
        terms.append(f"json_extract({payload}, '$.stored')=1")

    ctes, arguments, compiled, classes = [], [], {}, {}
    materialized = ""
    if class_seek:
        try:
            import sqlite3
            if sqlite3.sqlite_version_info >= (3, 35, 0):
                materialized = "MATERIALIZED "
        except ImportError:
            pass
    def field(alias, name):
        return f"json_extract(CAST({alias}.payload AS TEXT),'$.{name}')"

    def node_relation(value, exact_classes=False):
        marker = id(value), exact_classes
        if marker in compiled:
            return compiled[marker]
        tokens = list(_local_discovery_tokens(value))
        children = [(path, role, node_relation(child, exact_classes)) for path, role, child in _local_discovery_edges(value)]
        children = [(path, role, relation) for path, role, relation in children if relation is not None]
        symbol = maybe_symbol_ref(value.cls, functions=False) if class_seek and exact_classes else None
        class_relation = None
        if symbol is not None:
            from .schema import CLASS_FACET_SUFFIX
            encoded = _json_bytes({"tag": "leaf", "value": _value_to_json(symbol, grammar=3)}).decode("ascii")
            if encoded not in classes:
                name = "dn" + str(len(ctes))
                base = ("substr(f.source,-71,64) || ':' || substr(f.row_key,1,length(f.row_key)-" + str(len(CLASS_FACET_SUFFIX)) + ")")
                ctes.append(name + "(node) AS " + materialized + "(SELECT " + base + " || suffix FROM store_projection_rows f INDEXED BY store_facet_class "
                             "CROSS JOIN (SELECT '' AS suffix UNION ALL SELECT ':creation' UNION ALL SELECT ':object') "
                             "WHERE f.family='facet' AND substr(f.row_key,instr(f.row_key,':['))='" + CLASS_FACET_SUFFIX + "' AND " +
                             field("f", "value") + "=json(?))")
                arguments.append(encoded)
                classes[encoded] = name
            class_relation = classes[encoded]
        if not tokens and not children and class_relation is None:
            compiled[marker] = None
            return None
        name = "dn" + str(len(ctes))
        # Prefer exact facets; then an anchored child over broad local scalars.
        anchor = next((token for token in tokens if token[0] in {"identity", "state"}), None)
        if anchor is None and not children and class_relation is None:
            anchor = tokens[0]
        filters, values = [], []
        if anchor is not None:
            body = ("SELECT " + field("f", "node") + " AS node FROM store_projection_rows f INDEXED BY store_discovery_token "
                    "WHERE f.family='discovery_feature' AND " + field("f", "token") + "=?")
            values.append(_json_bytes(anchor).decode("ascii"))
        elif class_relation is not None:
            body = "SELECT node FROM " + class_relation
        elif children:
            path, role, relation = children[0]
            body = ("SELECT DISTINCT " + field("e", "parent") + " AS node FROM " + relation +
                    " a CROSS JOIN store_projection_rows e INDEXED BY store_discovery_child WHERE e.family='discovery_link' AND " +
                    field("e", "child") + "=a.node AND " + field("e", "role") + "=?")
            values.append(role)
            if not any(s["kind"] == "set_member" for s in path.to_data()["segments"]):
                body += " AND " + field("e", "path") + "=json(?)"
                values.append(_json_bytes(path.to_data()).decode("ascii"))
        else:
            body = "SELECT node FROM " + class_relation
        if class_relation is not None and anchor is not None:
            filters.append("base.node IN (SELECT node FROM " + class_relation + ")")
        for token in tokens:
            if token == anchor:
                continue
            filters.append("EXISTS (SELECT 1 FROM store_projection_rows t INDEXED BY store_discovery_token "
                           "WHERE t.family='discovery_feature' AND " + field("t", "token") + "=? AND " +
                           field("t", "node") + "=base.node)")
            values.append(_json_bytes(token).decode("ascii"))
        for path, role, relation in children:
            condition = ("EXISTS (SELECT 1 FROM store_projection_rows e INDEXED BY store_discovery_parent CROSS JOIN " + relation + " candidate WHERE "
                          "e.family='discovery_link' AND " + field("e", "parent") + "=base.node AND " +
                          field("e", "role") + "=? AND " + field("e", "child") + "=candidate.node")
            values.append(role)
            if not any(s["kind"] == "set_member" for s in path.to_data()["segments"]):
                condition += " AND " + field("e", "path") + "=json(?)"
                values.append(_json_bytes(path.to_data()).decode("ascii"))
            filters.append(condition + ")")
        ctes.append(name + "(node) AS " + materialized + "(SELECT node FROM (" + body + ") base" +
                    (" WHERE " + " AND ".join(filters) if filters else "") + ")")
        arguments.extend(values)
        compiled[marker] = name
        return name

    def pattern(value, exact_classes=False):
        if isinstance(value, Selector):
            exact_classes = value.strict or value.cls_policy == "exact"
            value = value.root
        if isinstance(value, QueryPredicate):
            if value.kind == "and":
                relations = [pattern(operand, exact_classes) for operand in value.operands]
                relations = [r for r in relations if r is not None]
                if relations:
                    name = "dn" + str(len(ctes))
                    ctes.append(name + "(node) AS (" + " INTERSECT ".join("SELECT node FROM " + r for r in relations) + ")")
                    return name
            elif value.kind == "or":
                relations = [pattern(operand, exact_classes) for operand in value.operands]
                if all(r is not None for r in relations):
                    name = "dn" + str(len(ctes))
                    ctes.append(name + "(node) AS (" + " UNION ".join("SELECT node FROM " + r for r in relations) + ")")
                    return name
            elif value.kind == "node":
                return pattern(value.value, exact_classes)
            return None
        if not isinstance(value, Node):
            return None
        return node_relation(value, exact_classes)

    relations = []
    for restriction in query.restrictions:
        if restriction.kind == "sel":
            prepared = restriction.prepared
            relation = pattern(prepared.predicate if prepared is not None else restriction.value,
                               prepared is not None and (prepared.strict or prepared.class_match == "exact"))
            if relation is not None:
                relations.append(relation)
            selected = restriction.value
            if isinstance(selected, Selector):
                selected = selected.root
            if isinstance(selected, QueryPredicate) and selected.kind == "node":
                selected = selected.value
            if (relation is None and isinstance(selected, ConcreteDefinition) and kinds
                    and all(kind in {"object_ref", "state_ref"} for kind in kinds)):
                block = field("p", "root.block_digest")
                source = "'definitions/blocks/' || substr(" + block + ",1,2) || '/' || " + block + " || '.record'"
                locator = field("p", "locator.table") + " || ':' || " + field("p", "locator.slot")
                symbol = maybe_symbol_ref(selected.cls, functions=False)
                if isinstance(symbol, ImportRef):
                    # Existing facet rows bind the exact class to this occurrence.
                    # Soft class selectors still admit subclasses, so cannot use
                    # this filter. It reduces decoding, not physical scan policy.
                    terms.append("EXISTS (SELECT 1 FROM store_projection_rows cls WHERE cls.family='facet' AND "
                        "cls.source=" + source + " AND "
                        "cls.row_key=" + locator + " || ':[[\"field\",\"cls\"]]' AND " + field("cls", "value") + "=json(?))")
                    params.append(_json_bytes({"tag": "leaf", "value": _value_to_json(symbol, grammar=3)}).decode("ascii"))
                for path, identity in _quoted_root_identity_paths(selected):
                    terms.append("EXISTS (SELECT 1 FROM store_projection_rows e JOIN store_projection_rows pin ON "
                        "pin.family='facet' AND pin.source=e.source AND pin.row_key=" + field("e", "table") +
                        " || ':' || " + field("e", "target") + " || ':[[\"field\",\"identity\"]]' "
                        "WHERE e.family='edge' AND e.source=" + source + " AND e.row_key=" + locator +
                        " || ':' || ? AND " + field("e", "role") + "='quote' AND " + field("pin", "value") + "=json(?))")
                    params.extend((_json_bytes(path).decode("ascii"),
                        _json_bytes({"tag": "leaf", "value": _value_to_json(identity, grammar=3)}).decode("ascii")))
        elif restriction.kind == "nested_candidates":
            prepared, policy = restriction.value
            relation = pattern(prepared.predicate, prepared.strict or prepared.class_match == "exact")
            if relation is not None:
                roles = tuple(role for role, kind in (("materialize", "materialize"), ("ref", "reference"))
                              if any(item.value == kind for item in policy.kinds))
                name = "dn" + str(len(ctes))
                body = "SELECT node FROM " + relation
                if roles:
                    body += (" UNION SELECT " + field("e", "parent") + " FROM " + name +
                             " a CROSS JOIN store_projection_rows e INDEXED BY store_discovery_child "
                             "WHERE e.family='discovery_link' AND " + field("e", "child") + "=a.node AND " +
                             field("e", "role") + " IN (" + ",".join("?" for _ in roles) + ")")
                    arguments.extend(roles)
                ctes.append(name + "(node) AS (" + body + ")")
                relations.append(name)
        elif restriction.kind == "object_id":
            from ...definition import Definition
            relations.append(node_relation(Definition().with_identity(restriction.value)))
        elif restriction.kind == "exact_object_projection":
            # Object projections already have a graph-exact digest in discovery.
            # Seek the existing kind/digest index, not the unindexed named-view
            # object_digest field, and retain exact authority residual validation.
            # The literal family predicate admits this partial physical index.
            terms.extend(("p.family='discovery'",
                          field("p", "key_kind") + "='object_ref'",
                          field("p", "digest") + "=?"))
            params.append(restriction.value.exact_digest())
    if relations:
        relation_sql = " INTERSECT ".join("SELECT node FROM " + relation for relation in relations)
        terms.append(field("p", "fact") + " IN (WITH RECURSIVE " + ",".join(ctes) + " " + relation_sql + ")")
        params.extend(arguments)
    elif any(r.kind in {"sel", "object_id", "namespace", "contains", "nested_candidates"} for r in query.restrictions):
        if scan_admission is not None:
            scan_admission()
    seek = ("store_discovery_fact" if relations else "store_discovery_order"
            if any(r.kind == "exact_object_projection" for r in query.restrictions) else None)
    return family, " AND ".join(terms) or "1", tuple(params), seek


def _store_discovery_page_sql(plan, *, after=None, page_size, object_hints=False):
    """Build a bounded keyset page, forcing the selective contribution seek.

    SQLite otherwise prefers its ordering index and scans every contribution,
    even when the independently evaluated posting relation is empty.
    ``object_hints=True`` adds the occurrence's derived identity facet as an
    optional fourth column. It is only a lookup address; the consumer must prove
    source membership, declaration contribution and canonical projection itself.
    """
    family, where, params, seek_index = plan
    order = ("p.source,p.row_key" if family == "manifest" else
              "json_extract(CAST(p.payload AS TEXT),'$.key_kind'),json_extract(CAST(p.payload AS TEXT),'$.digest'),p.source,p.row_key")
    clause, arguments = ("", ()) if after is None else (
        " AND (" + order + ") > (" + ",".join("?" for _ in after) + ")", after)
    table = "store_projection_rows p" + (" INDEXED BY " + seek_index if seek_index else "")
    hint = ""
    if object_hints:
        root = "json_extract(CAST(p.payload AS TEXT),'$.root.block_digest')"
        locator = ("json_extract(CAST(p.payload AS TEXT),'$.locator.table') || ':' || "
                   "json_extract(CAST(p.payload AS TEXT),'$.locator.slot')")
        hint = (",(SELECT json_extract(CAST(i.payload AS TEXT),'$.value') FROM store_projection_rows i "
                "WHERE i.family='facet' AND i.source='definitions/blocks/' || substr(" + root + ",1,2) || '/' || " + root +
                " || '.record' AND i.row_key=" + locator + " || ':[[\"field\",\"identity\"]]')")
    return ("SELECT p.source,p.row_key,p.payload" + hint + " FROM " + table + " WHERE p.family=? AND (" + where + ")" +
            clause + " ORDER BY " + order + " LIMIT ?", (family, *params, *arguments, page_size))

def _store_discovery_addresses_sql(plan):
    """Capture necessary addresses once for an unexposed full root capture.

    Payloads and authority are still read/validated in bounded pages. Ordering by
    block shares decoding without rerunning recursive SQL for each page. These
    addresses belong only to the captured index/authority token.
    """
    family, where, params, seek = plan
    table = "store_projection_rows p" + (" INDEXED BY " + seek if seek else "")
    return ("SELECT p.source,p.row_key FROM " + table + " WHERE p.family=? AND (" + where + ") ORDER BY "
            "json_extract(CAST(p.payload AS TEXT),'$.root.block_digest'),p.source,p.row_key", (family, *params))


import warnings
from dataclasses import dataclass
from typing import Any

from ..codecs import QueryIndexCodec, digest_blob
from ..domain import DefinitionDomain
from ..lowering import CandidateBatch, LoweredEdgeStep, LoweredGraphPlan, LoweredQueryPlan, LoweringDiagnostics, LogicalRelationPlan, PagedResultCursor, PhysicalRelationPlan, QueryTerminal, ScanPolicy
from ..model import QueryWouldScanError
from ..selector_graph import SelectorGraph, SelectorGraphEdge, SelectorGraphNode
from ..utils import feature_token_equal, stable_hash_to_blob


@dataclass(frozen=True, slots=True)
class SQLiteOptimizerPolicy:
    """Rule-based SQLite relation strategy thresholds.

    Args:
        materialize_if_reused: Materialize a relation that one operation will scan repeatedly.
        materialize_if_estimate_gt: Materialize relations whose estimated row count exceeds this threshold.
        materialize_if_sql_length_gt: Materialize relations whose SQL text exceeds this many characters.
        materialize_recursive_owner_inputs: Materialize recursive owner-projection inputs.
        materialize_page_relations: Materialize page-terminal relations. This is disabled by default because
            query-backed paging opens a fresh read view for each page, so temp relations cannot be reused.
    """

    materialize_if_reused: bool = True
    materialize_if_estimate_gt: int = 10_000
    materialize_if_sql_length_gt: int = 20_000
    materialize_recursive_owner_inputs: bool = True
    materialize_page_relations: bool = False


class SQLiteRelationCompiler:
    """Compile DRYML selector graphs into SQLite candidate relations.

    SQLite lowering is conservative: the generated SQL may return false
    positives, but Python verification remains authoritative before a result is
    exposed to callers.
    """

    def __init__(self, con, *, source_key: str, generation: int, codec: QueryIndexCodec, cdef_loader=None):
        self.con = con
        self.source_key = source_key
        self.generation = generation
        self.codec = codec
        self.cdef_loader = cdef_loader

    def lower_selector_graph(
            self,
            selector_graph: SelectorGraph | None,
            domain: DefinitionDomain,
            *,
            terminal: QueryTerminal,
            scan_policy: ScanPolicy,
            diagnostics: LoweringDiagnostics | None = None,
            within_relation: str | None = None) -> LoweredQueryPlan:
        if diagnostics is None:
            diagnostics = LoweringDiagnostics()
        diagnostics.strategy = "sqlite-lowered"
        diagnostics.relation_strategy = "cte"
        diagnostics.inline_relations = ("candidates",)
        diagnostics.scan_policy = scan_policy.mode
        diagnostics.verify_budget = scan_policy.max_verify

        params: list[Any] = []
        if selector_graph is None:
            body_sql = "SELECT d.def_id FROM definitions d"
            scan_reason = "selector has no indexable requirements"
            diagnostics.anchor_relation_kind = "scan"
            self._apply_scan_policy(scan_policy, diagnostics, scan_reason)
        else:
            if not _has_indexable_requirement(selector_graph):
                scan_reason = (
                    "selector graph has version-dependent nested paths"
                    if selector_graph.requires_scan
                    else "selector graph has no indexable requirements"
                )
                diagnostics.anchor_relation_kind = "scan"
                self._apply_scan_policy(scan_policy, diagnostics, scan_reason)
                body_sql = "SELECT d.def_id FROM definitions d"
            else:
                body_sql = self._compile_graph(selector_graph, params, diagnostics, scan_policy)

        domain_sql = self._apply_domain_sql(body_sql, domain.name)
        if within_relation is not None:
            domain_sql = f"""
            SELECT base.def_id
            FROM ({domain_sql}) base
            JOIN temp.{within_relation} within_ids ON within_ids.def_id = base.def_id
            """
            diagnostics.relation_strategy = "cte+temp"
        candidate_sql = f"""
        WITH candidates(def_id) AS (
            {domain_sql}
        )
        SELECT candidates.def_id
        FROM candidates
        JOIN definitions d ON d.def_id = candidates.def_id
        ORDER BY d.stable_hash, d.collision_ordinal, d.def_id
        """
        diagnostics.estimated_rows = self._estimate_rows(selector_graph, domain.name)
        diagnostics.logical_plan = self._logical_plan(selector_graph, diagnostics)
        diagnostics.physical_plan = PhysicalRelationPlan(
            strategy="inline-cte",
            root_relation_kind=diagnostics.anchor_relation_kind or "scan",
            inline_relations=diagnostics.inline_relations,
            materialized_relations=diagnostics.materialized_relations,
            fallback_reason=diagnostics.anchor_fallback_reason,
        )
        return LoweredQueryPlan(
            source_key=self.source_key,
            generation=self.generation,
            domain=domain.name,
            terminal=terminal,
            candidate_sql=candidate_sql,
            params=tuple(params),
            estimated_size=diagnostics.estimated_rows,
            scan_required=diagnostics.scan_required,
            scan_reason=diagnostics.scan_reason,
            diagnostics=diagnostics,
        )

    def iter_candidate_cdef_batches(
            self,
            plan: LoweredQueryPlan,
            *,
            after: PagedResultCursor | None = None,
            batch_size: int) -> Any:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        params = list(plan.params)
        keyset_sql = ""
        if after is not None:
            if after.source_key != plan.source_key or after.generation != plan.generation:
                raise ValueError("PagedResultCursor is not compatible with this lowered query plan.")
            keyset_sql = """
            WHERE d.stable_hash > ?
               OR (d.stable_hash = ? AND d.collision_ordinal > ?)
               OR (d.stable_hash = ? AND d.collision_ordinal = ? AND d.def_id > ?)
            """
            stable_hash = stable_hash_to_blob(after.stable_hash)
            params.extend((stable_hash, stable_hash, after.collision_ordinal, stable_hash, after.collision_ordinal, after.definition_id))
        sql = f"""
        SELECT q.def_id, d.stable_hash, d.collision_ordinal
        FROM ({plan.candidate_sql}) q
        JOIN definitions d ON d.def_id = q.def_id
        {keyset_sql}
        ORDER BY d.stable_hash, d.collision_ordinal, d.def_id
        LIMIT ?
        """
        params.append(batch_size)
        plan.diagnostics.sql_statements_executed += 1
        rows = self.con.execute(sql, tuple(params)).fetchall()
        if not rows:
            return
        ids = []
        cdefs = []
        cursor = None
        for did, stable_hash, ordinal in rows:
            ids.append(did)
            cursor = PagedResultCursor(
                source_key=plan.source_key,
                generation=plan.generation,
                stable_hash=stable_hash.hex(),
                collision_ordinal=ordinal,
                definition_id=did,
            )
        if self.cdef_loader is None:
            placeholders = ", ".join("?" for _ in ids)
            cdefs_by_id = {
                did: self.codec.decode_cdef(cdef_blob)
                for did, cdef_blob in self.con.execute(
                    f"SELECT def_id, cdef_blob FROM definitions WHERE def_id IN ({placeholders}) ORDER BY def_id",
                    tuple(ids),
                )
            }
        else:
            cdefs_by_id = self.cdef_loader(tuple(ids))
        cdefs = [cdefs_by_id[did] for did in ids]
        plan.diagnostics.candidate_rows_read += len(ids)
        plan.diagnostics.cdef_blobs_decoded += len(cdefs)
        plan.diagnostics.pages_fetched += 1
        yield CandidateBatch(tuple(ids), tuple(cdefs), cursor)

    def explain_query_plan(self, plan: LoweredQueryPlan) -> tuple[str, ...]:
        rows = self.con.execute(f"EXPLAIN QUERY PLAN {plan.candidate_sql}", plan.params).fetchall()
        plan.diagnostics.sql_statements_executed += 1
        plan.diagnostics.sqlite_plan = tuple(str(row[-1]) for row in rows)
        return plan.diagnostics.sqlite_plan

    def _compile_graph(
            self,
            selector_graph: SelectorGraph,
            params: list[Any],
            diagnostics: LoweringDiagnostics,
            scan_policy: ScanPolicy) -> str:
        anchor = self._choose_anchor(selector_graph)
        if anchor is None:
            return self._compile_root_oriented_graph(
                selector_graph,
                params,
                diagnostics,
                fallback_reason="selector graph has no indexable anchor",
            )

        path_to_root = self._path_to_root(selector_graph, anchor.node_id)
        if path_to_root is None:
            diagnostics.anchor = f"{self._anchor_reason(anchor)}:{anchor.source_path!s}"
            diagnostics.anchor_node = anchor.node_id
            diagnostics.anchor_reason = self._anchor_reason(anchor)
            diagnostics.anchor_relation_kind = self._anchor_relation_kind(anchor)
            diagnostics.anchor_estimate = self._node_estimate(anchor)
            return self._compile_root_oriented_graph(
                selector_graph,
                params,
                diagnostics,
                fallback_reason="anchor path to root is ambiguous",
            )

        ctes: list[str] = []
        compiled_subtrees: set[int] = set()
        anchor_name = f"anchor_{anchor.node_id}"

        self._compile_anchor_relation(selector_graph, anchor, anchor_name, ctes, params, compiled_subtrees)

        relation_name = anchor_name
        steps: list[LoweredEdgeStep] = []
        for edge in path_to_root:
            for sibling in selector_graph.outgoing(edge.parent):
                if sibling.child == edge.child:
                    continue
                self._compile_subtree_relation(selector_graph, sibling.child, ctes, params, compiled_subtrees)
            edge_filters = self._edge_filters(edge, "e", params)
            parent_predicates = self._node_predicates(selector_graph.node(edge.parent), params)
            parent_predicates.extend(
                self._child_exists_predicate(sibling, f"subtree_{sibling.child}", params)
                for sibling in selector_graph.outgoing(edge.parent)
                if sibling.child != edge.child
            )
            diagnostics.semijoin_steps = (*diagnostics.semijoin_steps, *(
                f"child-exists:{edge.parent}->{sibling.child}:{sibling.path!s}"
                for sibling in selector_graph.outgoing(edge.parent)
                if sibling.child != edge.child
            ))
            where_parts = [*edge_filters, *parent_predicates]
            where_sql = " AND ".join(f"({predicate})" for predicate in where_parts) if where_parts else "1 = 1"
            parent_name = f"node_{edge.parent}_from_{edge.child}"
            ctes.append(
                f"""
                {parent_name}(def_id) AS (
                    SELECT DISTINCT e.parent_def_id
                    FROM definition_edges e
                    JOIN {relation_name} child_relation ON child_relation.def_id = e.child_def_id
                    JOIN definitions d ON d.def_id = e.parent_def_id
                    WHERE {where_sql}
                )
                """
            )
            steps.append(LoweredEdgeStep(edge.child, edge.parent, edge.path, "parent", edge.unordered))
            relation_name = parent_name

        anchor_reason = self._anchor_reason(anchor)
        anchor_estimate = self._node_estimate(anchor)
        graph_plan = LoweredGraphPlan(
            anchor_node=anchor.node_id,
            anchor_reason=anchor_reason,
            anchor_estimate=anchor_estimate,
            propagation_steps=tuple(steps),
            root_node=selector_graph.root,
        )
        diagnostics.anchor = f"{graph_plan.anchor_reason}:{anchor.source_path!s}"
        diagnostics.anchor_node = graph_plan.anchor_node
        diagnostics.anchor_reason = graph_plan.anchor_reason
        diagnostics.anchor_relation_kind = self._anchor_relation_kind(anchor)
        diagnostics.anchor_estimate = graph_plan.anchor_estimate
        diagnostics.propagation_steps = tuple(
            f"{step.direction}:{step.from_node}->{step.to_node}:{step.path!s}"
            for step in graph_plan.propagation_steps
        )
        diagnostics.relation_strategy = "rare-anchor-cte"
        return f"WITH {', '.join(ctes)} SELECT def_id FROM {relation_name}"

    def _compile_root_oriented_graph(
            self,
            selector_graph: SelectorGraph,
            params: list[Any],
            diagnostics: LoweringDiagnostics,
            *,
            fallback_reason: str | None = None) -> str:
        diagnostics.relation_strategy = "root-oriented-cte"
        diagnostics.anchor_fallback_reason = fallback_reason
        ctes: list[str] = []
        for node in reversed(selector_graph.nodes):
            predicates = self._node_predicates(node, params)
            for edge in selector_graph.outgoing(node.node_id):
                predicates.append(self._child_exists_predicate(edge, f"node_{edge.child}", params))
            where_sql = " AND ".join(f"({predicate})" for predicate in predicates) if predicates else "1 = 1"
            ctes.append(f"node_{node.node_id}(def_id) AS (SELECT d.def_id FROM definitions d WHERE {where_sql})")
        diagnostics.anchor = self._anchor_description(selector_graph)
        return f"WITH {', '.join(ctes)} SELECT def_id FROM node_{selector_graph.root}"

    def _compile_anchor_relation(
            self,
            selector_graph: SelectorGraph,
            anchor: SelectorGraphNode,
            anchor_name: str,
            ctes: list[str],
            params: list[Any],
        compiled_subtrees: set[int]) -> None:
        for edge in selector_graph.outgoing(anchor.node_id):
            self._compile_subtree_relation(selector_graph, edge.child, ctes, params, compiled_subtrees)
        if anchor.exact_definition is not None:
            predicates = self._node_predicates(anchor, params)
            predicates.extend(
                self._child_exists_predicate(edge, f"subtree_{edge.child}", params)
                for edge in selector_graph.outgoing(anchor.node_id)
            )
            where_sql = " AND ".join(f"({predicate})" for predicate in predicates) if predicates else "1 = 1"
            ctes.append(f"{anchor_name}(def_id) AS (SELECT d.def_id FROM definitions d WHERE {where_sql})")
            return

        if anchor.alternate_local_requirements:
            selects = [
                self._compile_requirement_branch_select(
                    anchor,
                    branch,
                    params,
                    selector_graph.outgoing(anchor.node_id),
                )
                for branch in anchor.requirement_branches
            ]
            ctes.append(f"{anchor_name}(def_id) AS ({' UNION '.join(selects)})")
            return

        posting_req = self._posting_anchor_requirement(anchor)
        if posting_req is None:
            predicates = self._node_predicates(anchor, params)
            predicates.extend(
                self._child_exists_predicate(edge, f"subtree_{edge.child}", params)
                for edge in selector_graph.outgoing(anchor.node_id)
            )
            where_sql = " AND ".join(f"({predicate})" for predicate in predicates) if predicates else "1 = 1"
            ctes.append(f"{anchor_name}(def_id) AS (SELECT d.def_id FROM definitions d WHERE {where_sql})")
            return

        feature_id = self._feature_id(posting_req.token)
        if feature_id is None:
            predicates = ["0 = 1"]
        else:
            predicates = ["p.feature_id = ?", "p.multiplicity >= ?"]
            params.extend((feature_id, posting_req.count))
        predicates.extend(self._node_predicates(anchor, params, skip_requirement=posting_req))
        predicates.extend(
            self._child_exists_predicate(edge, f"subtree_{edge.child}", params)
            for edge in selector_graph.outgoing(anchor.node_id)
        )
        where_sql = " AND ".join(f"({predicate})" for predicate in predicates) if predicates else "1 = 1"
        ctes.append(
            f"""
            {anchor_name}(def_id) AS (
                SELECT DISTINCT p.def_id
                FROM postings p
                JOIN definitions d ON d.def_id = p.def_id
                WHERE {where_sql}
            )
            """
        )

    def _compile_requirement_branch_select(self, node, branch, params, outgoing) -> str:
        posting_req = self._posting_anchor_requirement_from(branch)
        if posting_req is None:
            predicates = self._requirements_predicates(branch, params)
            predicates.extend(
                self._child_exists_predicate(edge, f"subtree_{edge.child}", params)
                for edge in outgoing
            )
            where_sql = " AND ".join(f"({predicate})" for predicate in predicates) if predicates else "1 = 1"
            return f"SELECT d.def_id FROM definitions d WHERE {where_sql}"

        feature_id = self._feature_id(posting_req.token)
        if feature_id is None:
            predicates = ["0 = 1"]
        else:
            predicates = ["p.feature_id = ?", "p.multiplicity >= ?"]
            params.extend((feature_id, posting_req.count))
        predicates.extend(self._requirements_predicates(branch, params, skip_requirement=posting_req))
        predicates.extend(
            self._child_exists_predicate(edge, f"subtree_{edge.child}", params)
            for edge in outgoing
        )
        where_sql = " AND ".join(f"({predicate})" for predicate in predicates) if predicates else "1 = 1"
        return (
            "SELECT DISTINCT p.def_id FROM postings p "
            "JOIN definitions d ON d.def_id = p.def_id "
            f"WHERE {where_sql}"
        )

    def _compile_subtree_relation(
            self,
            selector_graph: SelectorGraph,
            node_id: int,
            ctes: list[str],
            params: list[Any],
            compiled: set[int]) -> None:
        if node_id in compiled:
            return
        node = selector_graph.node(node_id)
        for edge in selector_graph.outgoing(node_id):
            self._compile_subtree_relation(selector_graph, edge.child, ctes, params, compiled)
        predicates = self._node_predicates(node, params)
        predicates.extend(
            self._child_exists_predicate(edge, f"subtree_{edge.child}", params)
            for edge in selector_graph.outgoing(node_id)
        )
        where_sql = " AND ".join(f"({predicate})" for predicate in predicates) if predicates else "1 = 1"
        ctes.append(f"subtree_{node_id}(def_id) AS (SELECT d.def_id FROM definitions d WHERE {where_sql})")
        compiled.add(node_id)

    def _child_exists_predicate(self, edge: SelectorGraphEdge, child_relation_name: str, params: list[Any]) -> str:
        edge_filters = self._edge_filters(edge, "e", params)
        edge_sql = " AND ".join(f"({predicate})" for predicate in edge_filters) if edge_filters else "1 = 1"
        return f"""
        EXISTS (
            SELECT 1
            FROM definition_edges e
            JOIN {child_relation_name} child ON child.def_id = e.child_def_id
            WHERE e.parent_def_id = d.def_id
              AND {edge_sql}
        )
        """

    def _edge_filters(self, edge: SelectorGraphEdge, alias: str, params: list[Any]) -> list[str]:
        filters = [f"{alias}.edge_kind = ?"]
        params.append(edge.edge_kind.value)
        if edge.unordered:
            return filters
        path_filters = []
        for path in (edge.path, *edge.alternate_paths):
            path_blob = self.codec.encode_graph_path(path)
            params.extend((digest_blob(path_blob), path_blob))
            path_filters.append(f"({alias}.path_hash = ? AND {alias}.path_blob = ?)")
        filters.append("(" + " OR ".join(path_filters) + ")")
        return filters

    def _node_predicates(self, node: SelectorGraphNode, params: list[Any], *, skip_requirement=None) -> list[str]:
        predicates: list[str] = []
        if node.exact_definition is not None:
            predicates.append("d.stable_hash = ?")
            params.append(stable_hash_to_blob(node.exact_definition.stable_hash()))
        branch_predicates = []
        for branch in node.requirement_branches:
            requirements = self._requirements_predicates(
                branch,
                params,
                skip_requirement=skip_requirement,
            )
            branch_predicates.append(
                " AND ".join(f"({predicate})" for predicate in requirements)
                if requirements else "1 = 1"
            )
        if branch_predicates and any(node.requirement_branches):
            predicates.append(" OR ".join(f"({predicate})" for predicate in branch_predicates))
        return predicates

    def _requirements_predicates(self, requirements, params, *, skip_requirement=None):
        predicates = []
        for requirement in requirements:
            if skip_requirement is not None and requirement == skip_requirement:
                continue
            feature_id = self._feature_id(requirement.token)
            if feature_id is None:
                predicates.append("0 = 1")
                continue
            predicates.append(
                """
                EXISTS (
                    SELECT 1
                    FROM postings p
                    WHERE p.def_id = d.def_id
                      AND p.feature_id = ?
                      AND p.multiplicity >= ?
                )
                """
            )
            params.extend((feature_id, requirement.count))
        return predicates

    def _choose_anchor(self, selector_graph: SelectorGraph) -> SelectorGraphNode | None:
        anchors = []
        for node in selector_graph.nodes:
            if node.exact_definition is None and not node.local_requirements:
                continue
            estimate = self._node_estimate(node)
            reason_rank = 0 if node.exact_definition is not None else 1
            anchors.append((float("inf") if estimate is None else estimate, reason_rank, node.node_id, node))
        if not anchors:
            return None
        return min(anchors, key=lambda item: (item[0], item[1], item[2]))[3]

    def _path_to_root(self, selector_graph: SelectorGraph, node_id: int) -> tuple[SelectorGraphEdge, ...] | None:
        edges: list[SelectorGraphEdge] = []
        current = node_id
        while current != selector_graph.root:
            incoming = selector_graph.incoming(current)
            if len(incoming) != 1:
                return None
            edge = incoming[0]
            edges.append(edge)
            current = edge.parent
        return tuple(edges)

    def _anchor_reason(self, node: SelectorGraphNode) -> str:
        if node.exact_definition is not None:
            return "stable-hash"
        return "local-posting"

    def _anchor_relation_kind(self, node: SelectorGraphNode) -> str:
        if node.exact_definition is not None:
            return "stable-hash"
        if node.local_requirements:
            return "posting"
        return "scan"

    def _posting_anchor_requirement(self, node: SelectorGraphNode):
        return self._posting_anchor_requirement_from(node.local_requirements)

    def _posting_anchor_requirement_from(self, requirements):
        candidates = []
        for req in requirements:
            feature_id = self._feature_id(req.token)
            if feature_id is None:
                candidates.append((0, req))
                continue
            row = self.con.execute(
                "SELECT document_frequency FROM feature_tokens WHERE feature_id = ?",
                (feature_id,),
            ).fetchone()
            candidates.append((0 if row is None else row[0], req))
        if not candidates:
            return None
        return min(candidates, key=lambda item: item[0])[1]

    def _node_estimate(self, node: SelectorGraphNode) -> int | None:
        estimates = []
        if node.exact_definition is not None:
            estimates.append(self.con.execute(
                "SELECT COUNT(*) FROM definitions WHERE stable_hash = ?",
                (stable_hash_to_blob(node.exact_definition.stable_hash()),),
            ).fetchone()[0])
        branch_totals = []
        for branch in node.requirement_branches:
            branch_estimates = []
            for req in branch:
                feature_id = self._feature_id(req.token)
                if feature_id is None:
                    branch_estimates = [0]
                    break
                row = self.con.execute(
                    "SELECT document_frequency FROM feature_tokens WHERE feature_id = ?",
                    (feature_id,),
                ).fetchone()
                branch_estimates.append(0 if row is None else row[0])
            if branch_estimates:
                branch_totals.append(min(branch_estimates))
        if branch_totals:
            estimates.append(sum(branch_totals))
        return min(estimates) if estimates else None

    def _apply_domain_sql(self, body_sql: str, domain_name: str) -> str:
        if domain_name == "stored":
            return f"""
            SELECT base.def_id
            FROM ({body_sql}) base
            JOIN stored_roots ON stored_roots.def_id = base.def_id
            """
        if domain_name == "nested":
            return f"""
            WITH base(def_id) AS ({body_sql}),
                 ancestors(start_id, current_id) AS (
                    SELECT base.def_id, definition_edges.parent_def_id
                    FROM base
                    JOIN definition_edges
                      ON definition_edges.child_def_id = base.def_id
                     AND definition_edges.edge_kind = 'materialize'
                    UNION
                    SELECT ancestors.start_id, definition_edges.parent_def_id
                    FROM ancestors
                    JOIN definition_edges
                      ON definition_edges.child_def_id = ancestors.current_id
                     AND definition_edges.edge_kind = 'materialize'
                 )
            SELECT DISTINCT base.def_id
            FROM base
            JOIN ancestors ON ancestors.start_id = base.def_id
            JOIN stored_roots ON stored_roots.def_id = ancestors.current_id
            """
        return body_sql

    def _feature_id(self, token) -> int | None:
        token_blob = self.codec.encode_feature_token(token)
        token_hash = digest_blob(token_blob)
        for feature_id, row_blob in self.con.execute(
                "SELECT feature_id, token_blob FROM feature_tokens WHERE token_hash = ?",
                (token_hash,)):
            if feature_token_equal(self.codec.decode_feature_token(row_blob), token):
                return feature_id
        # Dill envelopes may encode equal canonical payloads with different memo
        # layouts. Equality remains authoritative when the blob hash misses.
        for feature_id, row_blob in self.con.execute(
                "SELECT feature_id, token_blob FROM feature_tokens"):
            if feature_token_equal(self.codec.decode_feature_token(row_blob), token):
                return feature_id
        return None

    def _estimate_rows(self, selector_graph: SelectorGraph | None, domain_name: str) -> int | None:
        if selector_graph is None:
            table = "stored_roots" if domain_name == "stored" else "definitions"
            return self.con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        estimates = []
        for node in selector_graph.nodes:
            if node.exact_definition is not None:
                estimates.append(self.con.execute(
                    "SELECT COUNT(*) FROM definitions WHERE stable_hash = ?",
                    (stable_hash_to_blob(node.exact_definition.stable_hash()),),
                ).fetchone()[0])
            estimate = self._node_estimate(node)
            if estimate is not None:
                estimates.append(estimate)
        if estimates:
            return min(estimates)
        table = "stored_roots" if domain_name == "stored" else "definitions"
        return self.con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]

    def _anchor_description(self, selector_graph: SelectorGraph) -> str | None:
        anchors = []
        for node in selector_graph.nodes:
            if node.exact_definition is not None:
                anchors.append((0, str(node.source_path), "exact"))
            elif any(node.requirement_branches):
                anchors.append((min(map(len, node.requirement_branches)), str(node.source_path), "local-posting"))
        if not anchors:
            return None
        _, path, mode = min(anchors)
        return f"{mode}:{path}"

    def _apply_scan_policy(self, scan_policy: ScanPolicy, diagnostics: LoweringDiagnostics, reason: str) -> None:
        diagnostics.scan_required = True
        diagnostics.scan_reason = reason
        if scan_policy.mode == "forbid":
            raise QueryWouldScanError(reason)
        if scan_policy.mode == "warn":
            warnings.warn(f"DRYML query requires scan fallback: {reason}", RuntimeWarning, stacklevel=3)

    def _logical_plan(self, selector_graph: SelectorGraph | None, diagnostics: LoweringDiagnostics) -> LogicalRelationPlan:
        if selector_graph is None:
            return LogicalRelationPlan(
                anchor_node=None,
                anchor_reason=diagnostics.anchor_reason,
                root_node=None,
                propagation_steps=diagnostics.propagation_steps,
                residual_constraints=("selector:none",),
            )
        return LogicalRelationPlan(
            anchor_node=diagnostics.anchor_node,
            anchor_reason=diagnostics.anchor_reason,
            root_node=selector_graph.root,
            propagation_steps=diagnostics.propagation_steps,
            residual_constraints=tuple(
                f"node:{node.node_id}:local={len(node.local_requirements)}:exact={node.exact_definition is not None}"
                for node in selector_graph.nodes
            ),
        )


def _has_indexable_requirement(selector_graph: SelectorGraph) -> bool:
    if selector_graph.requires_scan:
        return False
    for node in selector_graph.nodes:
        if node.exact_definition is not None or any(node.requirement_branches):
            return True
    return False
