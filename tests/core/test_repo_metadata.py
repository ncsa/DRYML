"""Focused U4 contracts for current and captured Repo metadata authority."""

from pathlib import Path

import pytest

pytestmark = pytest.mark.usefixtures("fixed_snapshot_environment")

from dryml.core import (
    MetadataConflictError, Object, Repo, SaveAnnotations, Serializable,
    save_object,
)
from dryml.core.store.dir import DirStore
from dryml.core.store.zip import ZipStore
from dryml.core.cdef_graph import EdgeKind
from dryml.core.links import DefLink
from dryml.core.utils.graph.path import GraphPath, Index, Parameter


class MetadataValue(Serializable):
    """Small stateful fixture whose payload access is observable in tests."""

    saves = 0

    def __init__(self, value):
        self.value = value

    def save_state_to_dir_imp(self, directory, *, codec):
        type(self).saves += 1
        Path(directory, "value").write_text(str(self.value), encoding="ascii")


class MetadataContainer(Object):
    """Stateless fixture with shared materializing and Ref-only children."""

    def __init__(self, children, reference):
        self.children = children
        self.reference = reference


class MetadataWrapper(Object):
    """Stateless wrapper used to put unrelated deep graphs in a metadata scope."""

    def __init__(self, child):
        self.child = child


@pytest.mark.timeout(60)
def test_shallow_array_metadata_query_ignores_unrelated_graph_depth(tmp_path):
    from dryml.core import Definition, field
    from dryml.numpy import NumpyArray

    store = DirStore(tmp_path / "store", query_index="sqlite")
    repo = Repo(store)
    try:
        selected = repo.save_object(
            NumpyArray((2, 3), "float32", repo=repo),
            annotations=SaveAnnotations(object={
                "name": "sdf_probe_points_v1", "role": "sdf_probe_points",
                "scale": 1.5, "method": "uniform",
            }),
        )
        unrelated = Definition(MetadataWrapper, "leaf").concretize()
        for _ in range(12):
            unrelated = Definition(MetadataWrapper, unrelated).concretize()
        store.publish_node(unrelated, kind="saved")
        assert unrelated.object_id is None

        result = (
            repo.query().saved().stored()
            .sel(Definition(NumpyArray, shape=(2, 3), dtype="float32"))
            .where(field("object", "name").eq("sdf_probe_points_v1"))
            .where(field("object", "role").eq("sdf_probe_points"))
            .where(field("object", "scale").eq(1.5))
            .where(field("object", "method").eq("uniform"))
            .one_or_none()
        )
        assert result is not None
        assert result.graph_equal(selected)
    finally:
        repo.close(flush=False)


@pytest.mark.parametrize("query_index", ("sqlite", "none"))
def test_unidentified_metadata_holder_requires_exact_projection(tmp_path, query_index):
    from dryml.core import Definition, ObjectId

    store = DirStore(tmp_path / "store", query_index=query_index)
    repo = Repo(store)
    try:
        child = Definition(MetadataValue, 1).concretize().with_identity(ObjectId())
        member = Definition(MetadataWrapper, child).concretize()
        store.publish_node(member)
        assert member.object_id is None
        assert store._holds_node_metadata(member, "current_object")
        assert store._holds_node_metadata(member, "lineage")
        unpinned = Definition(MetadataWrapper, Definition(MetadataValue, 1)).concretize()
        assert not member.object_projection_equal(unpinned)
        assert not store._holds_node_metadata(unpinned, "current_object")
        with pytest.raises(KeyError):
            repo.get_metadata(unpinned)
    finally:
        repo.close(flush=False)


@pytest.mark.parametrize("query_index", ("sqlite", "none"))
def test_stateless_metadata_holders_include_materializing_and_ref_closure(tmp_path, query_index):
    from dryml.core import Definition

    store = DirStore(tmp_path / "store", query_index=query_index)
    repo = Repo(store)
    try:
        owned = Definition(MetadataWrapper, "owned").concretize()
        referenced = Definition(MetadataWrapper, "reference").concretize()
        root = Definition(
            MetadataContainer, [owned, owned], DefLink.finalized(EdgeKind.REF, referenced),
        ).concretize()
        store.publish_node(root, kind="saved")
        for target in (root, owned, referenced):
            repo.set_metadata(target, {"member": True})
            assert repo.get_metadata(target) == {"member": True}
            assert repo.get_lineage_metadata(target).creation_status == "unknown"
        absent = Definition(MetadataWrapper, "absent").concretize()
        assert not store._holds_node_metadata(absent)
    finally:
        repo.close(flush=False)


def test_metadata_membership_seeks_only_exact_projection_bucket(tmp_path, monkeypatch):
    from dryml.core import Definition
    from dryml.core.query import authority, source
    from dryml.core.query.sqlite import lowering

    store = DirStore(tmp_path / "store", query_index="sqlite")
    try:
        target = Definition(MetadataWrapper, "selected").concretize()
        selected = store.publish_node(target, kind="saved")
        for index in range(8):
            store.publish_node(Definition(MetadataWrapper, index).concretize(), kind="saved")
        plans, blocks = [], []
        original_sql, original_root = lowering._store_discovery_page_sql, source._NodePage.root

        def sql(plan, **kwargs):
            result = original_sql(plan, **kwargs)
            plans.append(result)
            return result

        def root(page, selected_store, record):
            blocks.append(record.block_digest)
            return original_root(page, selected_store, record)

        monkeypatch.setattr(lowering, "_store_discovery_page_sql", sql)
        monkeypatch.setattr(source._NodePage, "root", root)
        monkeypatch.setattr(authority, "capture_store_projection",
                            lambda *a, **k: pytest.fail("ready membership inventoried the Store"))
        assert store._holds_node_metadata(target)
        assert blocks == [selected.block_digest]
        con = store.open_query_index()._connections.connection(readonly=True)
        assert plans
        for statement, parameters in plans:
            details = [row[3] for row in con.execute("EXPLAIN QUERY PLAN " + statement, parameters)]
            assert any("SEARCH p USING INDEX store_discovery_order" in detail
                       and "<expr>=? AND <expr>=?" in detail for detail in details)
            assert "WITH RECURSIVE" not in statement
    finally:
        store.close()


def test_metadata_membership_digest_collisions_do_not_prove_projection_equality(tmp_path, monkeypatch):
    from dryml.core import Definition
    from dryml.core.node_prepare import NodePreparation

    original = NodePreparation.digest

    def collision(prepared, node, *, domain="dryml-node-graph/v1"):
        return "0" * 64 if domain == "dryml-node-graph/v1" else original(prepared, node, domain=domain)

    monkeypatch.setattr(NodePreparation, "digest", collision)
    store = DirStore(tmp_path / "store", query_index="sqlite")
    try:
        leaf = Definition(MetadataWrapper, "leaf").concretize()
        shared = Definition(MetadataWrapper, [leaf, leaf]).concretize()
        separate = Definition(MetadataWrapper, [
            Definition(MetadataWrapper, "leaf"), Definition(MetadataWrapper, "leaf"),
        ]).concretize()
        different_role = Definition(MetadataWrapper, [
            leaf, DefLink.finalized(EdgeKind.REF, leaf),
        ]).concretize()
        store.publish_node(shared, kind="saved")
        assert store._holds_node_metadata(shared)
        assert not store._holds_node_metadata(separate)
        assert not store._holds_node_metadata(different_role)
        assert not store._holds_node_metadata(Definition(MetadataWrapper, "absent").concretize())
    finally:
        store.close()


@pytest.mark.parametrize("damage", ("dirty", "missing"))
def test_metadata_membership_preserves_index_recovery_and_source_cut_policy(tmp_path, monkeypatch, damage):
    from dryml.core import Definition
    from dryml.core.query import source
    from dryml.core.query.model import QueryIndexDirty, QueryIndexUnavailable

    store = DirStore(tmp_path / "store", query_index="sqlite")
    try:
        target = Definition(MetadataWrapper, "selected").concretize()
        record = store.publish_node(target, kind="saved")
        index = store.open_query_index()
        if damage == "dirty":
            index._mark_dirty()
        else:
            index._connections.close_all_current_process()
            index.path.unlink()
        query = store.query()._exact_object_projection(target)
        with pytest.raises((QueryIndexDirty, QueryIndexUnavailable)):
            query.refresh(False).exists()
        assert index.status().state == damage
        assert store._holds_node_metadata(target)
        assert index.status().state == "ready"

        original = source._NodePage.discovery_value
        withdrawn = []

        def withdraw_after_decode(page, selected_store, header, item):
            result = original(page, selected_store, header, item)
            if not withdrawn:
                withdrawn.append(True)
                store.withdraw_node(record.digest, kind="saved")
            return result

        monkeypatch.setattr(source._NodePage, "discovery_value", withdraw_after_decode)
        assert not store._holds_node_metadata(target)
        assert withdrawn == [True]
    finally:
        store.close()


def test_unidentified_metadata_multistore_holders_keep_scope_and_conflicts(tmp_path):
    from dryml.core import Definition

    first, second, absent = (DirStore(tmp_path / name) for name in ("first", "second", "absent"))
    repo = Repo([first, second, absent])
    try:
        absent.open_query_index()
        target = Definition(MetadataWrapper, "selected").concretize()
        first.publish_node(target, kind="saved")
        second.publish_node(target, kind="saved")
        repo.set_metadata(target, {"scope": "first"}, store=first)
        repo.set_metadata(target, {"scope": "second"}, store=second)
        with pytest.raises(KeyError):
            repo.get_metadata(target, store=absent)
        with pytest.raises(MetadataConflictError):
            repo.get_metadata(target)
        assert repo.get_metadata(target, store=first) == {"scope": "first"}
        assert repo.get_metadata(target, store=second) == {"scope": "second"}
        assert first.query().object_refs().stored(scope=second).one().graph_equal(target)
        assert first.query().object_refs().stored(scope=absent).count() == 0
    finally:
        repo.close(flush=False)


def test_current_metadata_crud_is_scope_local_and_nonmaterializing(tmp_path, monkeypatch):
    store = DirStore(tmp_path / "store")
    repo = Repo(store)
    state = repo.save_object(MetadataValue(1, repo=repo))

    monkeypatch.setattr(repo, "_materialize_cdef", lambda *_args, **_kwargs: pytest.fail("metadata materialized an Object"))
    repo.set_metadata(state.object_view(), {"project": "one", "null": None})
    repo.set_metadata(state, {"score": 1.0})

    assert repo.get_metadata(state.object_view()) == {"project": "one", "null": None}
    assert repo.get_metadata(state) == {"score": 1.0}
    assert repo.delete_metadata(state) is True
    assert repo.delete_metadata(state) is False
    assert repo.get_metadata(state) is None
    assert repo.get_snapshot_metadata(state).captured_object_annotations is None
    assert repo.get_snapshot_metadata(state).captured_state_annotations is None


def test_absent_empty_and_null_round_trip_and_capture_once(tmp_path):
    store = DirStore(tmp_path / "store")
    repo = Repo(store)
    value = MetadataValue(1, repo=repo)
    state = repo.save_object(
        value,
        annotations=SaveAnnotations(object={}, state={"value": None}),
    )

    assert repo.get_metadata(state.object_view()) == {}
    assert repo.get_metadata(state) == {"value": None}
    captured = repo.get_snapshot_metadata(state)
    captured_bytes = store._read_node_metadata(state, "capture").to_bytes()
    assert captured.captured_object_annotations == {}
    assert captured.captured_state_annotations == {"value": None}

    repo.save_object(value, annotations=SaveAnnotations(object={"later": True}))
    assert repo.get_metadata(state.object_view()) == {"later": True}
    assert store._read_node_metadata(state, "capture").to_bytes() == captured_bytes
    assert repo.get_snapshot_metadata(state).saved_at == captured.saved_at

    reopened = Repo(DirStore.open_existing(tmp_path / "store"))
    assert reopened.get_metadata(state.object_view()) == {"later": True}
    assert reopened.get_metadata(state) == {"value": None}


def test_repeated_explicit_annotations_update_current_lww_not_capture(tmp_path):
    store = DirStore(tmp_path / "store")
    repo = Repo(store)
    value = MetadataValue(1, repo=repo)
    state = repo.save_object(value, annotations=SaveAnnotations(object={"version": 1}))

    repo.save_object(value, annotations=SaveAnnotations(object={"version": 2}))
    repo.save_object(value, annotations=SaveAnnotations(object={"version": 3}))

    assert repo.get_metadata(state.object_view()) == {"version": 3}
    assert repo.get_snapshot_metadata(state).captured_object_annotations == {"version": 1}


def test_metadata_multi_store_conflicts_are_order_independent(tmp_path):
    first = DirStore(tmp_path / "first")
    second = DirStore(tmp_path / "second")
    writer = Repo([first, second])
    root = MetadataValue(1, repo=writer)
    state = writer.save_object(root, store=first)
    writer.save_object(root, store=second, source_store=first)

    first_repo = Repo([first, second])
    first_repo.set_metadata(state.object_view(), {"same": []}, store=first)
    first_repo.set_metadata(state.object_view(), {"same": []}, store=second)
    assert first_repo.get_metadata(state.object_view()) == {"same": []}

    first_repo.set_metadata(state.object_view(), {"different": True}, store=second)
    with pytest.raises(MetadataConflictError):
        first_repo.get_metadata(state.object_view())
    with pytest.raises(MetadataConflictError):
        Repo([second, first]).get_metadata(state.object_view())
    assert first_repo.get_metadata(state.object_view(), store=first) == {"same": []}
    with pytest.raises(Exception, match="explicit Store"):
        first_repo.set_metadata(state.object_view(), {"ambiguous": True})


def test_save_rejects_conflicting_completed_destination_evidence(tmp_path):
    first = DirStore(tmp_path / "first")
    second = DirStore(tmp_path / "second")
    first_repo = Repo(first)
    value = MetadataValue(1, repo=first_repo)
    state = first_repo.save_object(
        value, annotations=SaveAnnotations(object={"captured": "first"}),
    )
    second_repo = Repo(second)
    assert second_repo.save_object(
        value, annotations=SaveAnnotations(object={"captured": "second"}),
    ).graph_equal(state)

    joined = Repo([first, second])
    with pytest.raises(MetadataConflictError):
        joined.load(state)


def test_save_rejects_source_store_entries_outside_its_closure(tmp_path):
    source = DirStore(tmp_path / "source")
    target = DirStore(tmp_path / "target")
    repo = Repo([source, target])
    value = MetadataValue(1, repo=repo)
    unrelated = repo.save_object(MetadataValue(2, repo=repo), store=source)
    repo.save_object(value, store=source)

    with pytest.raises(ValueError, match="outside the explicit state selection"):
        repo.save_object(value, store=target, source_stores={unrelated.state.key: source})


def test_metadata_rejects_unknown_and_disconnected_targets_before_mutation(tmp_path):
    store = DirStore(tmp_path / "store")
    other = DirStore(tmp_path / "other")
    repo = Repo(store)
    other_repo = Repo(other)
    state = other_repo.save_object(MetadataValue(1, repo=other_repo))

    with pytest.raises(KeyError):
        repo.get_metadata(state)
    with pytest.raises(KeyError):
        repo.set_metadata(state, {})
    with pytest.raises(ValueError, match="connected"):
        repo.get_metadata(state, store=other)


def test_nested_materializing_object_ref_is_a_metadata_holder_in_closure(tmp_path):
    store = DirStore(tmp_path / "store")
    repo = Repo(store)
    child = MetadataValue(1, repo=repo)
    reference_only = MetadataValue(2, repo=repo)
    root = MetadataContainer(
        [child, child],
        DefLink.finalized(EdgeKind.REF, repo.describe(reference_only).object_view()),
        repo=repo,
    )
    state = repo.save_object(root, store=store)
    child_path = GraphPath((Parameter("children"), Index(0)))
    alias_path = GraphPath((Parameter("children"), Index(1)))
    projected = state.object_view()
    target = projected.at(child_path)

    assert projected.at(alias_path) is target
    assert store.read_node(state.at(child_path).exact_digest(), kind="saved") is None
    repo.set_metadata(state, {"mixed": True}, scope="object")
    assert repo.get_metadata(projected) == {"mixed": True}
    assert repo.get_lineage_metadata(projected).creation_status == "unknown"
    repo.set_metadata(target, {"nested": ["shared"]})
    assert repo.get_metadata(target) == {"nested": ["shared"]}
    assert repo.get_lineage_metadata(target).object_ref.graph_equal(target)
    assert repo.get_metadata(repo.describe(reference_only)) is None
    assert reference_only.last_state_ref is None
    assert all(state.at(path).object_id != reference_only.object_id for path in state.state_spec())


def test_directory_lookup_and_all_save_wrappers_preserve_return_shapes(tmp_path):
    first = DirStore(tmp_path / "first")
    second = DirStore(tmp_path / "second")
    repo = Repo([first, second])

    root = MetadataValue(1, repo=repo)
    state = repo.save_object(root, store=first, annotations=SaveAnnotations(object={"repo": 1}))
    with first.read_state(state.state.key) as borrowed:
        assert Path(borrowed.data_directory, "value").read_text() == "1"
    assert repo.get_snapshot_metadata(state, store=first).captured_object_annotations == {"repo": 1}

    state_from_repo_save = repo.save(root, store=first, annotations=SaveAnnotations(state={}))
    assert state_from_repo_save.graph_equal(state)
    assert repo.get_metadata(state, store=first) == {}
    state_from_object = root.save(repo=repo, store=first, annotations=SaveAnnotations(object={"object": 2}))
    assert state_from_object.graph_equal(state)
    state_from_global = save_object(root, repo=repo, store=first, annotations=SaveAnnotations(state={"global": 3}))
    assert state_from_global.graph_equal(state)
    assert repo.get_metadata(state, store=first) == {"global": 3}

    replica = repo.save_object(root, store=second, source_store=first)
    assert replica.graph_equal(state)


def test_forks_copy_selected_current_annotations_by_value(tmp_path):
    source = DirStore(tmp_path / "source")
    target = DirStore(tmp_path / "target")
    repo = Repo([source, target])
    state = repo.save_object(MetadataValue(1, repo=repo), store=source)
    repo.set_metadata(state.object_view(), {"object": ["source"]}, store=source)
    repo.set_metadata(state, {"state": {"score": 1}}, store=source)

    from dryml.core import ObjectId
    object_annotations = repo.get_metadata(state.object_view(), store=source)
    state_annotations = repo.get_metadata(state, store=source)
    fork = state.replace_bindings(identities={"$": ObjectId()}).build(repo=repo, cache="none")
    state_fork = repo.save(fork, store=target, states=state.state_spec(), source_store=source,
                          annotations=SaveAnnotations(object=object_annotations, state=state_annotations))
    default_fork = state.replace_bindings(identities={"$": ObjectId()}).build(repo=repo, cache="none")
    default_state_fork = repo.save(default_fork, store=target, states=state.state_spec(), source_store=source)

    assert repo.get_metadata(state_fork.object_view(), store=target) == {"object": ["source"]}
    assert repo.get_metadata(state_fork, store=target) == {"state": {"score": 1}}
    assert repo.get_snapshot_metadata(state_fork, store=target).captured_state_annotations == {
        "state": {"score": 1}
    }
    copied = repo.get_metadata(state_fork.object_view(), store=target)
    copied["object"].append("changed")
    assert repo.get_metadata(state.object_view(), store=source) == {"object": ["source"]}
    assert repo.get_metadata(default_state_fork.object_view(), store=target) is None
    assert repo.get_metadata(default_state_fork, store=target) is None
    assert repo.get_snapshot_metadata(
        default_state_fork, store=target,
    ).captured_object_annotations is None


def test_zip_metadata_mutations_remain_buffered_until_normal_flush(tmp_path):
    archive = tmp_path / "metadata.zip"
    store = ZipStore(archive)
    repo = Repo(store)
    from dryml.core import Definition, ObjectId
    state = Definition(MetadataValue, 1).concretize().with_identity(ObjectId())
    store.publish_node(state)
    repo.set_metadata(state, {"first": 1}, store=store)
    repo.flush()
    committed = archive.read_bytes()
    repo.set_metadata(state, {"after": 2}, store=store)
    assert archive.read_bytes() == committed
    assert repo.get_metadata(state, store=store) == {"after": 2}
    repo.close()

    reopened = Repo(ZipStore.open_existing(archive))
    assert reopened.get_metadata(state) == {"after": 2}
