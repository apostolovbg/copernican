"""Migrate one reviewed native-history checkpoint without relabeling data.

The migration is deliberately limited to the recorded WCDM checkpoint and
the reviewed validation, writer and blocked-history changes. Original
artifacts remain immutable; each new manifest links to its verified
producer and migration evidence.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import shutil
import uuid
from pathlib import Path

import numpy

from . import evidence_assets

_CASE = "model_wcdm.yml:w_minus_09"
_OLD_IDENTITY = {
    "physical": (
        "b0c259031a20f463cc57da90ab0ad6e9" "82aaba0b35eb6d24325684387def1bc4"
    ),
    "numerical": (
        "731d4705d146abc55e94ce80b07aa545" "904556d5d844c7a6f5ec085ad1ccd094"
    ),
}
_OLD_SOURCE_SHA = (
    "81791caa87dfc04d7f25bb38658a6f6e6bb389eaa4d18f5d698833e4381c7bcf"
)
_OLD_PREFLIGHT = {
    "path": "preflight/20261125T181637218925Z.json",
    "sha256": (
        "8201505136f28238abd3a2dc5b2ea5cc" "ca7c704f5a001568d30fea3320b425ac"
    ),
}
_OLD_REPORT = {
    "path": (
        "cases/"
        "0f023572d4128e984a6ae973344c311e40d600ad5670f8470209b857a1a2fff9/"
        "20261126T040142466172Z/report.json"
    ),
    "sha256": (
        "d02e817e163c5e960e6de182bfeae226" "1afe937f879035a59763cce726da62e1"
    ),
}
_OLD_INDEX_SHA = (
    "adebc8b1f07ce74d2db1747f545b6a086791c8bfef12b7db5c63f4c5411dd7c1"
)
_HISTORY_SOURCE = "copernican/lib/likelihoods/cmb/runtime/history_store.py"
_DURABLE_SOURCE = "copernican/lib/likelihoods/cmb/durable_history.py"
_EVOLUTION_SOURCE = "copernican/lib/likelihoods/cmb/runtime/evolution.py"
_MODE_SOURCE = "copernican/lib/likelihoods/cmb/runtime/mode_evolution.py"
_MIGRATION_SOURCE = "copernican/lib/likelihoods/cmb/verified_migration.py"
_REVIEWED_OLD = {
    _HISTORY_SOURCE: (
        "bf5d72dbda1ed267e711b18832b6e93c" "a82115c7c63cde3d25061e1fc6067acf"
    ),
    _DURABLE_SOURCE: (
        "ceef8d107f26413c5607ec3dc6fc2c46" "f50fd0edc2af88ead90d99dc05a3fb56"
    ),
    _EVOLUTION_SOURCE: (
        "babcfa9a4b5d8be8e73a13122ec7ba36" "91996d2500970a1f976a90b0fe98a846"
    ),
    _MODE_SOURCE: (
        "1595fbfcd063e34948f5dda4afc948e1" "afee9f862926bc00193de764f69c7e4f"
    ),
}
_REVIEWED_NEW = {
    _HISTORY_SOURCE: (
        "d288369d02bbacc20a2bff904ee3a212" "4720b8753bfc24958a2503d5505ab7f6"
    ),
    _DURABLE_SOURCE: (
        "c2d83eb0685b9dd2651e179f4c707dc0" "4233b6dd844dd86d5f16d95df134a2a7"
    ),
    _EVOLUTION_SOURCE: (
        "17f42ab8be126b998a58178e0962b162" "8d298b3cefc2f9f8611f58a861851606"
    ),
    _MODE_SOURCE: (
        "2f906496b007550fb00f0d1976804101" "515abadcad3b2e34b802d1d4bb62b922"
    ),
}
_MIGRATION_KIND = "reviewed_native_block_mirror_20261128"
_SELF_AST_SHA = (
    "cd46966a4d4fb54dced780b837ec3df3d1e421f70f7b881af9f5efc21b3740ca"
)


def _scope(identity):
    """Resolve the durable scope using its existing identity convention."""

    return hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode()
    ).hexdigest()


def _normalized_verifier_digest(path):
    """Hash this verifier's AST without making its own pin recursive."""

    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    matches = [
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "_SELF_AST_SHA"
    ]
    if len(matches) != 1:
        raise ValueError("migration verifier pin is malformed")
    matches[0].value = ast.Constant(value="normalized")
    return hashlib.sha256(
        ast.dump(tree, include_attributes=False).encode("utf-8")
    ).hexdigest()


def _validate_source_delta(old_files, new_files, old_review, new_review):
    """Reject every recorded change outside the exact reviewed sources."""

    old = dict(old_files)
    new = dict(new_files)
    if any(old.get(name) != digest for name, digest in old_review.items()):
        raise ValueError(
            "migration source does not match the reviewed baseline"
        )
    if any(new.get(name) != digest for name, digest in new_review.items()):
        raise ValueError("migration target does not match the reviewed change")
    if _MIGRATION_SOURCE in old or _MIGRATION_SOURCE not in new:
        raise ValueError("migration verifier source inventory differs")
    allowed = set(old_review) | {_MIGRATION_SOURCE}
    changed = {
        name
        for name in old.keys() | new.keys()
        if old.get(name) != new.get(name)
    }
    if changed != allowed:
        raise ValueError("unreviewed source changes prevent migration")


def _preflight(root, entry):
    """Read an immutable successful preflight and its frozen contract."""

    from . import diagnostics

    report = evidence_assets.read_json_artifact(root, entry)
    if (
        not report.get("preflight_ready")
        or report.get("case_count") != 23
        or report.get("scientific_acceptance") is not False
    ):
        raise ValueError(
            "migration requires a successful completion preflight"
        )
    source = report["source_identity"]
    if source.get("sha256") != diagnostics._canonical_sha256(
        source.get("files")
    ):
        raise ValueError("migration preflight source identity differs")
    contract = evidence_assets.read_json_artifact(
        root, report["contract_artifact"]
    )
    if contract.get("source_identity") != source:
        raise ValueError("migration contract and preflight sources differ")
    return report, contract


def _reviewed_context(root, target_preflight):
    """Prove this checkout has precisely the reviewed history changes."""

    from . import diagnostics

    if _normalized_verifier_digest(__file__) != _SELF_AST_SHA:
        raise ValueError("migration verifier differs from the reviewed source")
    old, old_contract = _preflight(root, _OLD_PREFLIGHT)
    new, new_contract = _preflight(root, target_preflight)
    if old["source_identity"]["sha256"] != _OLD_SOURCE_SHA:
        raise ValueError("migration baseline source identity differs")
    if new["source_identity"] != diagnostics.cmb_completion_source_identity():
        raise ValueError("migration target preflight is stale")
    _validate_source_delta(
        old["source_identity"]["files"],
        new["source_identity"]["files"],
        _REVIEWED_OLD,
        _REVIEWED_NEW,
    )
    old_case, new_case = (
        old_contract["cases"][_CASE],
        new_contract["cases"][_CASE],
    )
    old_binding = old_contract["bindings"][_CASE]
    binding = new_contract["bindings"][_CASE]
    if old_case != new_case or any(
        old_binding[name] != binding[name]
        for name in (
            "physical_inputs",
            "declaration_sha256",
            "request",
            "numerical_plan",
            "reference_artifact",
        )
    ):
        raise ValueError(
            "migration physical, numerical or reference inputs differ"
        )
    report_path = evidence_assets.contained_path(root, _OLD_REPORT["path"])
    if evidence_assets._file_sha256(report_path) != _OLD_REPORT["sha256"]:
        raise ValueError("migration producer report digest differs")
    report = diagnostics.read_cmb_parity_matrix_report(report_path)
    if (
        report.get("case_id") != _CASE
        or report.get("source_identity") != old["source_identity"]
        or any(
            report["dependency_identity"][name] != value
            for name, value in _OLD_IDENTITY.items()
        )
    ):
        raise ValueError("migration producer identity differs")
    dependency = diagnostics.cmb_completion_dependency_identity(
        {
            "runtime": binding["physical_inputs"],
            "declaration_sha256": binding["declaration_sha256"],
        },
        binding["request"],
        binding["numerical_plan"],
        {
            "reference_identity": new_case["reference_identity"],
            "reference_sha256": new_case["reference_sha256"],
        },
        new_case,
        repository_root=Path(__file__).resolve().parents[4],
    )
    target = {name: dependency[name] for name in ("physical", "numerical")}
    if (
        target["numerical"] != _OLD_IDENTITY["numerical"]
        or target["physical"] == _OLD_IDENTITY["physical"]
    ):
        raise ValueError("migration target dependency identity differs")
    return target


def _scalar(node):
    """Decode only simple identity and provenance metadata from a manifest."""

    if not isinstance(node, dict):
        raise ValueError("migration metadata node is malformed")
    if node.get("kind") == "scalar" and set(node) == {"kind", "value"}:
        return node["value"]
    if node.get("kind") == "mapping" and set(node) == {"kind", "items"}:
        return {key: _scalar(value) for key, value in node["items"].items()}
    raise ValueError("migration metadata node has an invalid kind")


def _source_manifest(root, entry, kind, key_sha, producer=None, *, full=False):
    """Validate a linked old manifest, and optionally every binary array."""

    source_dir = evidence_assets.contained_path(
        root, f"resume/{_scope(_OLD_IDENTITY)}"
    )
    if (
        evidence_assets.contained_path(root, entry.get("path", "")).parent
        != source_dir
    ):
        raise ValueError("migration source manifest is outside its scope")
    manifest = evidence_assets.read_json_artifact(root, entry)
    items = manifest["products"]["items"]
    identity = _scalar(items["identity"])
    key = _scalar(items["key_sha256"])
    actual_producer = _scalar(items["producer"])
    if (
        identity != _OLD_IDENTITY
        or key != key_sha
        or not isinstance(actual_producer, str)
        or (producer is not None and actual_producer != producer)
        or "migration" in manifest
    ):
        raise ValueError(
            "migration source artifact identity or producer differs"
        )
    binary = evidence_assets.contained_path(root, manifest["binary"]["path"])
    if binary.parent != source_dir or not binary.is_file():
        raise ValueError("migration source binary is missing")
    payload = None
    if full:
        history_tree = items.get("histories", {})
        history_items = history_tree.get("items", {})
        native = (
            kind == "history"
            and "eta" in history_items
            and any(name.startswith("state:") for name in history_items)
        )
        payload = evidence_assets.read_array_products(
            root,
            entry,
            array_paths=(("histories", "eta"),) if native else (),
        )
        if (
            payload.get("identity") != _OLD_IDENTITY
            or payload.get("key_sha256") != key_sha
            or payload.get("producer") != actual_producer
        ):
            raise ValueError("migration source payload differs")
        if kind == "history":
            histories = payload.get("histories")
            if (
                not isinstance(histories, dict)
                or not histories
                or any(
                    not isinstance(name, str)
                    or not isinstance(
                        value,
                        (evidence_assets.RetainedArrayInfo, numpy.ndarray),
                    )
                    or len(value.shape) != 1
                    or not value.shape[0]
                    for name, value in histories.items()
                )
                or len({value.shape for value in histories.values()}) != 1
            ):
                raise ValueError("migration source history dimensions differ")
            if native and (
                any(
                    name != "eta" and not name.startswith("state:")
                    for name in histories
                )
                or not numpy.all(numpy.diff(histories["eta"]) > 0)
            ):
                raise ValueError("migration source native history differs")
        elif kind == "product" and "product" not in payload:
            raise ValueError("migration source product is missing")
    return manifest, actual_producer, payload


def _inventory(root, *, full=False):
    """Bind retained checkpoints and products to their original producers."""

    root = Path(root)
    source = evidence_assets.contained_path(
        root, f"resume/{_scope(_OLD_IDENTITY)}"
    )
    indexes = list(source.glob("*.rk-index.json"))
    if (
        len(indexes) != 1
        or evidence_assets._file_sha256(indexes[0]) != _OLD_INDEX_SHA
    ):
        raise ValueError(
            "migration checkpoint index differs from the reviewed one"
        )
    checkpoint = json.loads(indexes[0].read_text(encoding="utf-8"))
    if (
        checkpoint.get("schema_version") != 1
        or checkpoint.get("identity") != _OLD_IDENTITY
        or len(checkpoint.get("chunks", [])) != 53
        or checkpoint["chunks"][-1].get("stop") != 118483
    ):
        raise ValueError("migration checkpoint prefix differs")
    pointers = sorted(source.glob("*.index.json"))
    products = sorted(source.glob("*.product-index.json"))
    if len(pointers) != 36 or len(products) != 8:
        raise ValueError("migration durable inventory differs")
    links, pointer_digests, producers = {}, {}, {}

    def _add_source(
        entry, kind, key_sha, producer=None, start=None, stop=None
    ):
        """Record an immutable source link and its original producer."""

        manifest, actual_producer, payload = _source_manifest(
            root, entry, kind, key_sha, producer, full=full
        )
        items = manifest["products"]["items"]
        if kind == "rk" and (
            _scalar(items["start"]) != start or _scalar(items["stop"]) != stop
        ):
            raise ValueError("migration checkpoint chunk bounds differ")
        if kind == "rk" and full:
            histories = payload.get("histories")
            if (
                not isinstance(histories, evidence_assets.RetainedArrayInfo)
                or histories.shape != (1, stop - start, 3507)
                or not isinstance(payload.get("stats"), dict)
                or set(payload["stats"])
                != {
                    "rk_stage_count",
                    "total_substep_count",
                    "maximum_substeps",
                    "split_interval_count",
                    "split_group_count",
                    "completed_work",
                }
                or any(
                    not isinstance(value, int)
                    or isinstance(value, bool)
                    or value < 0
                    for value in payload["stats"].values()
                )
            ):
                raise ValueError("migration checkpoint chunk shape differs")
        info = {
            "sha256": entry["sha256"],
            "kind": kind,
            "key_sha256": key_sha,
            "producer": actual_producer,
        }
        if entry["path"] in links and links[entry["path"]] != info:
            raise ValueError("migration source artifact link conflicts")
        links[entry["path"]] = info
        if actual_producer not in producers:
            relative = f"{actual_producer}/producer.json"
            path = evidence_assets.contained_path(root, relative)
            producer_entry = {
                "path": relative,
                "sha256": evidence_assets._file_sha256(path),
            }
            original = evidence_assets.read_json_artifact(root, producer_entry)
            dependency = original.get("dependency_identity", {})
            if original.get("case_id") != _CASE or any(
                dependency.get(name) != value
                for name, value in _OLD_IDENTITY.items()
            ):
                raise ValueError(
                    "migration original producer identity differs"
                )
            producers[actual_producer] = producer_entry

    next_node = 0
    for chunk in checkpoint["chunks"]:
        if (
            chunk.get("start") != next_node
            or chunk.get("stop", 0) <= next_node
        ):
            raise ValueError("migration checkpoint chunks are not contiguous")
        _add_source(
            chunk["artifact"],
            "rk",
            checkpoint["key_sha256"],
            start=chunk["start"],
            stop=chunk["stop"],
        )
        next_node = chunk["stop"]
    for path, kind, suffix in [
        *((path, "history", ".index.json") for path in pointers),
        *((path, "product", ".product-index.json") for path in products),
    ]:
        pointer = json.loads(path.read_text(encoding="utf-8"))
        key_sha = path.name[: -len(suffix)]
        if (
            pointer.get("schema_version") != 1
            or pointer.get("identity") != _OLD_IDENTITY
            or pointer.get("key_sha256") != key_sha
        ):
            raise ValueError("migration durable index identity differs")
        pointer_digests[path.relative_to(root).as_posix()] = (
            evidence_assets._file_sha256(path)
        )
        _add_source(
            pointer["artifact"], kind, key_sha, pointer.get("producer")
        )
    return {
        "checkpoint": {
            "path": indexes[0].relative_to(root).as_posix(),
            "sha256": _OLD_INDEX_SHA,
        },
        "pointers": pointer_digests,
        "artifacts": links,
        "producers": producers,
    }


def _checked_proof(root, entry, identity, proof_cache):
    """Verify the reviewed source transition and immutable source inventory."""

    cache_key = (entry.get("path"), entry.get("sha256"))
    if proof_cache is not None and cache_key in proof_cache:
        proof_path = evidence_assets.contained_path(
            root, entry.get("path", "")
        )
        if evidence_assets._file_sha256(proof_path) != entry.get("sha256"):
            raise ValueError("migration proof digest differs")
        proof = proof_cache[cache_key]
    else:
        proof = evidence_assets.read_json_artifact(root, entry)
        if (
            proof.get("schema_version") != 1
            or proof.get("kind") != _MIGRATION_KIND
        ):
            raise ValueError("migration proof kind differs")
        target = _reviewed_context(root, proof["target_preflight"])
        if (
            proof.get("source_identity") != _OLD_IDENTITY
            or proof.get("target_identity") != target
        ):
            raise ValueError("migration proof dependency identities differ")
        if proof.get("inventory") != _inventory(root):
            raise ValueError("migration proof source inventory differs")
        if proof_cache is not None:
            proof_cache[cache_key] = proof
    if proof.get("target_identity") != identity:
        raise ValueError("migration proof does not bind this durable scope")
    return proof


def verify_migrated_artifact(
    root, entry, identity, *, manifest=None, proof_cache=None
):
    """Verify a migrated artifact's proof and unchanged original contents."""

    manifest = manifest or evidence_assets.read_json_artifact(root, entry)
    annotation = manifest.get("migration")
    if not isinstance(annotation, dict) or annotation != entry.get(
        "migration"
    ):
        raise ValueError("migration provenance is missing or differs")
    proof = _checked_proof(root, annotation["proof"], identity, proof_cache)
    original = annotation["source"]
    details = proof["inventory"]["artifacts"].get(original.get("path"))
    if not details or details.get("sha256") != original.get("sha256"):
        raise ValueError("migration source artifact is not in the proof")
    producer_entry = proof["inventory"]["producers"].get(details["producer"])
    if producer_entry is None:
        raise ValueError("migration source producer is not in the proof")
    evidence_assets.read_json_artifact(root, producer_entry)
    old = evidence_assets.read_json_artifact(root, original)
    expected = copy.deepcopy(old)
    identity_items = expected["products"]["items"]["identity"]["items"]
    if _scalar(identity_items["physical"]) != _OLD_IDENTITY["physical"]:
        raise ValueError("migration original physical identity differs")
    identity_items["physical"]["value"] = identity["physical"]
    expected["migration"] = annotation
    if expected != manifest:
        raise ValueError(
            "migrated artifact changed original product or provenance"
        )


def _verify_migration_scope(
    root, identity, marker, entry, manifest, proof_cache
):
    """Require the proof even if a migrated entry loses its annotation."""

    if isinstance(marker, dict) and marker.get("kind") == (
        "reviewed_scale_retention_20261201"
    ):
        from .scale_retention_migration import verify_migration_scope

        return verify_migration_scope(
            root, identity, marker, entry, manifest, proof_cache
        )
    if (
        not isinstance(marker, dict)
        or marker.get("schema_version") != 1
        or marker.get("kind") != _MIGRATION_KIND
        or marker.get("target_identity") != identity
        or not isinstance(marker.get("proof"), dict)
    ):
        raise ValueError("migration scope marker differs")
    proof = _checked_proof(root, marker["proof"], identity, proof_cache)
    target_prefix = f"resume/{_scope(identity)}/"
    target_path = evidence_assets.contained_path(root, entry.get("path", ""))
    target_relative = target_path.relative_to(Path(root).resolve()).as_posix()
    matches = [
        {"path": source, "sha256": details["sha256"]}
        for source, details in proof["inventory"]["artifacts"].items()
        if target_relative == target_prefix + Path(source).name
    ]
    if len(matches) > 1:
        raise ValueError("migration scope has ambiguous source artifacts")
    if matches:
        expected = {"proof": marker["proof"], "source": matches[0]}
        if (
            entry.get("migration") != expected
            or manifest.get("migration") != expected
        ):
            raise ValueError("migration provenance is missing or differs")
        verify_migrated_artifact(
            root, entry, identity, manifest=manifest, proof_cache=proof_cache
        )
    elif "migration" in entry or "migration" in manifest:
        raise ValueError(
            "migration artifact is outside the reviewed inventory"
        )
    else:
        producer = _scalar(manifest["products"]["items"]["producer"])
        if not isinstance(producer, str):
            raise ValueError("current producer identity is missing")
        path = evidence_assets.contained_path(
            root, f"{producer}/producer.json"
        )
        producer_record = evidence_assets.read_json_artifact(
            root,
            {
                "path": path.relative_to(Path(root).resolve()).as_posix(),
                "sha256": evidence_assets._file_sha256(path),
            },
        )
        target_preflight, _ = _preflight(root, proof["target_preflight"])
        dependency = producer_record.get("dependency_identity", {})
        if (
            producer_record.get("case_id") != _CASE
            or producer_record.get("source_identity")
            != target_preflight["source_identity"]
            or any(
                dependency.get(name) != value
                for name, value in identity.items()
            )
        ):
            raise ValueError("current producer identity differs")


def migrate_reviewed_checkpoint(root, target_preflight):
    """Publish the one reviewed checkpoint migration under its new identity."""

    root = Path(root).resolve()
    identity = _reviewed_context(root, target_preflight)
    target_scope = _scope(identity)
    target_dir = evidence_assets.contained_path(root, f"resume/{target_scope}")
    if target_dir.exists():
        raise FileExistsError("migration target scope already exists")
    inventory = _inventory(root, full=True)
    proof = evidence_assets.write_json_artifact(
        root,
        f"migrations/{_MIGRATION_KIND}-{uuid.uuid4().hex}.json",
        {
            "schema_version": 1,
            "kind": _MIGRATION_KIND,
            "source_identity": _OLD_IDENTITY,
            "target_identity": identity,
            "target_preflight": target_preflight,
            "inventory": inventory,
        },
    )
    stage_name = f".migration-{uuid.uuid4().hex}"
    stage = evidence_assets.contained_path(root, f"resume/{stage_name}")
    stage.mkdir(parents=True)
    mapped = {}
    try:
        proof_cache = {}
        evidence_assets.write_json_artifact(
            root,
            f"resume/{stage_name}/migration.json",
            {
                "schema_version": 1,
                "kind": _MIGRATION_KIND,
                "target_identity": identity,
                "proof": proof,
            },
        )
        for source_path, details in inventory["artifacts"].items():
            original = {"path": source_path, "sha256": details["sha256"]}
            manifest = evidence_assets.read_json_artifact(root, original)
            updated = copy.deepcopy(manifest)
            updated["products"]["items"]["identity"]["items"]["physical"][
                "value"
            ] = identity["physical"]
            annotation = {"proof": proof, "source": original}
            updated["migration"] = annotation
            name = Path(source_path).name
            stage_entry = evidence_assets.write_json_artifact(
                root, f"resume/{stage_name}/{name}", updated
            )
            stage_entry["migration"] = annotation
            verify_migrated_artifact(
                root, stage_entry, identity, proof_cache=proof_cache
            )
            mapped[source_path] = {
                "path": f"resume/{target_scope}/{name}",
                "sha256": stage_entry["sha256"],
                "migration": annotation,
            }
        source_index = evidence_assets.read_json_artifact(
            root, inventory["checkpoint"]
        )
        source_index["identity"] = identity
        for chunk in source_index["chunks"]:
            chunk["artifact"] = mapped[chunk["artifact"]["path"]]
        index_name = Path(inventory["checkpoint"]["path"]).name
        evidence_assets.write_json_artifact(
            root, f"resume/{stage_name}/{index_name}", source_index
        )
        for pointer_path in inventory["pointers"]:
            path = evidence_assets.contained_path(root, pointer_path)
            pointer = json.loads(path.read_text(encoding="utf-8"))
            pointer["identity"] = identity
            pointer["artifact"] = mapped[pointer["artifact"]["path"]]
            evidence_assets.write_json_artifact(
                root, f"resume/{stage_name}/{path.name}", pointer
            )
        if target_dir.exists():
            raise FileExistsError(
                "migration target scope appeared during publication"
            )
        os.rename(stage, target_dir)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return {
        "identity": identity,
        "scope": target_scope,
        "proof": proof,
        "checkpoint_chunks": len(source_index["chunks"]),
        "durable_indexes": len(inventory["pointers"]),
        "artifacts": len(mapped),
    }
