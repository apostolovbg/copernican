"""Chain the reviewed WCDM checkpoint across one storage-only change.

The original and intermediate archives stay immutable. This narrowly pinned
operation validates both provenance transitions and publishes only manifests
and indexes; it does not certify numerical or scientific acceptance.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import uuid
from pathlib import Path

import numpy

from . import evidence_assets, verified_migration

_KIND = "reviewed_scale_retention_20261201"
_OLD_IDENTITY = {
    "physical": (
        "e2f58539f76d635ea477ad4190685d38" "5b411b89cf78ad46215f16552b0d761c"
    ),
    "numerical": (
        "731d4705d146abc55e94ce80b07aa545" "904556d5d844c7a6f5ec085ad1ccd094"
    ),
}
_OLD_PREFLIGHT = {
    "path": "preflight/20261128T084742823766Z.json",
    "sha256": (
        "1de361d4f19b9a7a12d909914598ace1" "d18d13426b9af44aeccd86d9ccd1fd3f"
    ),
}
_OLD_PROOF = {
    "path": (
        "migrations/reviewed_native_block_mirror_20261128-"
        "b062dbf3016246bbb513aebeca1a787a.json"
    ),
    "sha256": (
        "774f5eb79a17f3acc874f1e11d4d3a6b" "ee538545f8f952e7adbc0c6fa211d786"
    ),
}
_SNAPSHOT = {
    "path": "blocked-history-integration-20261128/continuation-19-before.json",
    "sha256": (
        "326125c0a23cb8c02a043edb4e03511d" "eab67ff55b5a226d3f639d48eca067c7"
    ),
}
_TARGET_INDEX = {
    "path": (
        "resume/32bc24a2ed597ef6c46085ac1c6246a8"
        "b80fbd4dafb13f7edb73d0123f61f744/"
        "c79f3372c8c1f31202f61310cf7ce688"
        "475c0847aa98dda20cb05b48f1b2fda6.rk-index.json"
    ),
    "sha256": (
        "e22fc6ade9f0c857c5a18e1ae570365b" "126bac057354cdd51797e7697a27d77c"
    ),
}
_ADAPTIVE = "copernican/lib/likelihoods/cmb/runtime/adaptive.py"
_SELF = "copernican/lib/likelihoods/cmb/scale_retention_migration.py"
_SOURCE_REFRESH_TEST = "tests/project/lib/scientific_acceptance.py"
_SOURCE_REFRESH_KIND = "completion_source_provenance_refresh"
_SOURCE_REFRESH_FILES = frozenset({_SELF, _SOURCE_REFRESH_TEST})
_SOURCE_REFRESH_BINDINGS = (
    "physical_inputs",
    "declaration_sha256",
    "request",
    "numerical_plan",
    "reference_artifact",
)
_OLD_ADAPTIVE = (
    "0ecb564e09aa31bd3d37360755b04c0a79112e89fe7857dd56902468efb7eed9"
)
_NEW_ADAPTIVE = (
    "1ee5b0c97616a2421cf5e8680cbd8269b6417a7aae9c5ee7b296c57effbd8080"
)
_ANCHOR_ADAPTIVE = (
    "150a0ca84d83de8945766497cc5011dc0f5807c6d2f8aa19df408b6d668618ae"
)
_ANCHOR_VALIDATION = {
    "path": "scale-retention-20261202/anchor-optimization-differential.json",
    "sha256": (
        "50fd636cd20385882370ae573f831f81" "3d9cee538ed27acbe99f8097c2b7e09b"
    ),
}
_EXECUTION = "copernican/lib/likelihoods/cmb/runtime/execution.py"
_STORAGE_SOURCE_CHANGES = {
    verified_migration._DURABLE_SOURCE: {
        "before": (
            "c2d83eb0685b9dd2651e179f4c707dc0"
            "4233b6dd844dd86d5f16d95df134a2a7"
        ),
        "after": (
            "80efa0298e03f3d1fd68277933d770d1"
            "4c8197d550d5d5d30ab80800d859eff9"
        ),
    },
    verified_migration._MODE_SOURCE: {
        "before": (
            "2f906496b007550fb00f0d1976804101"
            "515abadcad3b2e34b802d1d4bb62b922"
        ),
        "after": (
            "5638c0e34a403bcba107025ed976d7f2"
            "6f63cde89f1773cf6abcdb1a15a814fc"
        ),
    },
    _EXECUTION: {
        "before": (
            "36c7ca6e0a45e6324d58649695daf6dd"
            "45afd5482a31535bb7ce5d5cc265708e"
        ),
        "after": (
            "77fb25e50e7a865a736be2c33ad6bbdc"
            "31568c08959ed65ee09baa1eb9391131"
        ),
    },
}
_STORAGE_VALIDATIONS = {
    "writer": {
        "path": "scale-retention-20261202/production-writer-full-probe.json",
        "sha256": (
            "961d1e9a9a1998e9344e838037901fc5"
            "238b2c7c76e04a15bbf0c2917c5a7972"
        ),
    },
    "callback": {
        "path": (
            "scale-retention-20261202/"
            "production-ownership-callback-final.json"
        ),
        "sha256": (
            "722ad1b7441be53b046ac9bb993423a7"
            "700fceb31aea1212ddd3e2b6277e10a6"
        ),
    },
    "execution": {
        "path": (
            "scale-retention-20261202/"
            "production-ownership-execution-final.json"
        ),
        "sha256": (
            "5fe7ed8e4856239eeb917c5615a08ef9"
            "210af3eb4b67b253aad1cb68d999a5ae"
        ),
    },
}
_SHARING_NEW_WRITER = (
    "a060639807c01462baa674177417c0ff" "c6dbc8a9ad3d0c8313f5ac4bee96a0ab"
)
_SHARING_PREDECESSOR = {
    "path": (
        "scale-retention-20261202/"
        "completion-source-provenance-refresh-storage.json"
    ),
    "sha256": (
        "17c51f70c7c9d1df2888cd6a4e85cd37" "a02381a9703a0b0d8fb871074236f089"
    ),
}
_SHARING_BEFORE = {
    "path": "scale-retention-20261202/storage-continuity-before.json",
    "sha256": (
        "f02d69b85c35a7bf6dc512f68f7813e8" "09107c611d928dc9e00277591a713e6b"
    ),
}
_SHARING_VALIDATIONS = {
    "full": {
        "path": (
            "scale-retention-20261202/production-hardlink-retention-probe.json"
        ),
        "sha256": (
            "5de3f99344f220403aeec6f916ec029e"
            "b400b8fe5ea0f571161a18ccd124ab98"
        ),
    },
    "execution": {
        "path": (
            "scale-retention-20261202/production-shared-history-execution.json"
        ),
        "sha256": (
            "83bb88b99d5509d261e04373482e2861"
            "1e6baece008c74e882f21bb3b84fd553"
        ),
    },
    "provenance": {
        "path": (
            "scale-retention-20261202/"
            "production-shared-history-provenance.json"
        ),
        "sha256": (
            "aa18ffe3b81145ed3d33cdbc26613d2b"
            "0daa750f23e12d3538298e3b8672bf3d"
        ),
    },
}
_COMPARISON_NEW_WRITER = (
    "820f7dfd9c071c15331b6ef41adb478f" "aceb7d2c1e1810fd0849c72654d5ef86"
)
_COMPARISON_PREDECESSOR = {
    "path": (
        "scale-retention-20261202/"
        "completion-source-provenance-refresh-sharing.json"
    ),
    "sha256": (
        "e6c3313f504d9de6b781c09486033aed" "6671f10efdfdd063518de5300c460beb"
    ),
}
_COMPARISON_ORIGIN = {
    "path": "scale-retention-20261202/sharing-continuity-before.json",
    "sha256": (
        "443291525db94c1fe3d7499de99d2f0" "1689e3e4662d921a595d56e25f5c43953"
    ),
}
_COMPARISON_BEFORE = {
    "path": "scale-retention-20261202/shared-retry21-before.json",
    "sha256": (
        "bb964b46433e2c701b48c6bb749adcc8" "9424b63ef74ced96ab790aaedb6547dc"
    ),
}
_COMPARISON_FIRST = {
    "path": "scale-retention-20261202/shared-retry20-verification.json",
    "sha256": (
        "a4cd17ee0ac5e6a3b86794e42bb89101" "5bb6f8003a903bf010748a9b92417716"
    ),
}
_COMPARISON_LAST = {
    "path": "scale-retention-20261202/shared-retry21-verification.json",
    "sha256": (
        "d981a454c21cff533d8c206b3d61e14c" "d6b5c25436c445e98e2c5fceab9f75a5"
    ),
}
_COMPARISON_VALIDATION = {
    "path": (
        "scale-retention-20261202/production-streaming-comparison-probe.json"
    ),
    "sha256": (
        "2d494e8897a50df853592785bde772bc" "580866f749420b55125e8266ec4e479f"
    ),
}
_OLD_VERIFIER = (
    "0b8ee661a3d9b4d762ad1dee0aa7213ed912e8b62e0cf783c3d682549bdca4f3"
)
_OLD_SOURCE = (
    "9c0cbc1b7ff9a2445cae0fa948ffb0bb0b8a8e50d7cd5376d720f9af7eb6335b"
)
_SELF_AST_SHA = (
    "83af8e88b95bc149d85786ed9705e39a" "5044a580491072f85fd07a80ad4723ed"
)
_STATS = frozenset(
    {
        "rk_stage_count",
        "total_substep_count",
        "maximum_substeps",
        "split_interval_count",
        "split_group_count",
        "completed_work",
    }
)


def _previous_proof(root):
    """Revalidate the immutable earlier proof and its original inventory."""

    migration = verified_migration
    marker_path = evidence_assets.contained_path(
        root, f"resume/{migration._scope(_OLD_IDENTITY)}/migration.json"
    )
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if marker != {
        "schema_version": 1,
        "kind": migration._MIGRATION_KIND,
        "target_identity": _OLD_IDENTITY,
        "proof": _OLD_PROOF,
    }:
        raise ValueError("previous migration scope marker differs")
    proof = evidence_assets.read_json_artifact(root, _OLD_PROOF)
    if (
        proof.get("schema_version") != 1
        or proof.get("kind") != migration._MIGRATION_KIND
        or proof.get("source_identity") != migration._OLD_IDENTITY
        or proof.get("target_identity") != _OLD_IDENTITY
        or proof.get("target_preflight") != _OLD_PREFLIGHT
        or proof.get("inventory") != migration._inventory(root)
    ):
        raise ValueError("previous migration proof or inventory differs")
    original, original_contract = migration._preflight(
        root, migration._OLD_PREFLIGHT
    )
    previous, previous_contract = migration._preflight(root, _OLD_PREFLIGHT)
    if (
        original["source_identity"]["sha256"] != migration._OLD_SOURCE_SHA
        or previous["source_identity"]["sha256"] != _OLD_SOURCE
    ):
        raise ValueError("previous migration source identity differs")
    migration._validate_source_delta(
        original["source_identity"]["files"],
        previous["source_identity"]["files"],
        migration._REVIEWED_OLD,
        migration._REVIEWED_NEW,
    )
    case = migration._CASE
    if original_contract["cases"][case] != previous_contract["cases"][case]:
        raise ValueError("previous migration case differs")
    for name in (
        "physical_inputs",
        "declaration_sha256",
        "request",
        "numerical_plan",
        "reference_artifact",
    ):
        if (
            original_contract["bindings"][case][name]
            != previous_contract["bindings"][case][name]
        ):
            raise ValueError("previous migration frozen binding differs")
    report = evidence_assets.read_json_artifact(root, migration._OLD_REPORT)
    if (
        report.get("case_id") != case
        or report.get("source_identity") != original["source_identity"]
        or any(
            report.get("dependency_identity", {}).get(name) != value
            for name, value in migration._OLD_IDENTITY.items()
        )
    ):
        raise ValueError("previous migration producer report differs")
    return proof, previous, previous_contract


def _context(root, target_preflight, *, require_current_source=True):
    """Validate the reviewed source transition and frozen WCDM inputs."""

    from . import diagnostics

    migration = verified_migration
    if (
        migration._normalized_verifier_digest(migration.__file__)
        != migration._SELF_AST_SHA
        or migration._normalized_verifier_digest(__file__) != _SELF_AST_SHA
    ):
        raise ValueError("chained migration verifier differs from review")
    proof, old, old_contract = _previous_proof(root)
    new, new_contract = migration._preflight(root, target_preflight)
    if (
        require_current_source
        and new["source_identity"]
        != diagnostics.cmb_completion_source_identity()
    ):
        raise ValueError("chained migration target preflight is stale")
    old_files, new_files = (
        old["source_identity"]["files"],
        new["source_identity"]["files"],
    )
    changed = {
        name
        for name in old_files.keys() | new_files.keys()
        if old_files.get(name) != new_files.get(name)
    }
    if (
        changed != {_ADAPTIVE, migration._MIGRATION_SOURCE, _SELF}
        or old_files.get(_ADAPTIVE) != _OLD_ADAPTIVE
        or new_files.get(_ADAPTIVE) != _NEW_ADAPTIVE
        or old_files.get(migration._MIGRATION_SOURCE) != _OLD_VERIFIER
        or _SELF in old_files
    ):
        raise ValueError("unreviewed chained migration source delta")
    if old_contract["cases"] != new_contract["cases"] or set(
        old_contract["bindings"]
    ) != set(new_contract["bindings"]):
        raise ValueError("chained migration frozen cases differ")
    for case in old_contract["bindings"]:
        old_binding = old_contract["bindings"][case]
        new_binding = new_contract["bindings"][case]
        for name in (
            "physical_inputs",
            "declaration_sha256",
            "request",
            "numerical_plan",
            "reference_artifact",
        ):
            if (name in old_binding) != (
                name in new_binding
            ) or old_binding.get(name) != new_binding.get(name):
                raise ValueError("chained migration frozen binding differs")
    case = new_contract["cases"][migration._CASE]
    binding = new_contract["bindings"][migration._CASE]
    dependency = diagnostics.cmb_completion_dependency_identity(
        {
            "runtime": binding["physical_inputs"],
            "declaration_sha256": binding["declaration_sha256"],
        },
        binding["request"],
        binding["numerical_plan"],
        {
            "reference_identity": case["reference_identity"],
            "reference_sha256": case["reference_sha256"],
        },
        case,
        repository_root=Path(__file__).resolve().parents[4],
    )
    identity = {name: dependency[name] for name in ("physical", "numerical")}
    if (
        identity["numerical"] != _OLD_IDENTITY["numerical"]
        or identity["physical"] == _OLD_IDENTITY["physical"]
    ):
        raise ValueError("chained migration dependency identity differs")
    return identity, proof, old


def _source_manifest(root, entry, kind, key, proof, previous, *, full):
    """Validate intermediate content and its original or current producer."""

    migration = verified_migration
    root = Path(root).resolve()
    source = evidence_assets.contained_path(
        root, f"resume/{migration._scope(_OLD_IDENTITY)}"
    )
    path = evidence_assets.contained_path(root, entry.get("path", ""))
    if path.parent != source or path.relative_to(root).as_posix() != entry.get(
        "path"
    ):
        raise ValueError("chained migration source path differs")
    manifest = evidence_assets.read_json_artifact(root, entry)
    items = manifest["products"]["items"]
    producer = migration._scalar(items["producer"])
    if (
        migration._scalar(items["identity"]) != _OLD_IDENTITY
        or migration._scalar(items["key_sha256"]) != key
        or not isinstance(producer, str)
    ):
        raise ValueError("chained migration source identity differs")
    annotation = manifest.get("migration")
    if annotation is not None or "migration" in entry:
        if (
            annotation != entry.get("migration")
            or not isinstance(annotation, dict)
            or annotation.get("proof") != _OLD_PROOF
        ):
            raise ValueError("previous migration provenance differs")
        original = annotation.get("source", {})
        details = proof["inventory"]["artifacts"].get(original.get("path"))
        if (
            not details
            or details.get("sha256") != original.get("sha256")
            or details.get("kind") != kind
            or details.get("key_sha256") != key
            or details.get("producer") != producer
        ):
            raise ValueError("previous migration source is outside proof")
        producer_entry = proof["inventory"]["producers"][producer]
        evidence_assets.read_json_artifact(root, producer_entry)
        original_manifest = evidence_assets.read_json_artifact(root, original)
        expected = copy.deepcopy(original_manifest)
        expected["products"]["items"]["identity"]["items"]["physical"][
            "value"
        ] = _OLD_IDENTITY["physical"]
        expected["migration"] = annotation
        if expected != manifest:
            raise ValueError("previous migration changed original content")
    else:
        binary = evidence_assets.contained_path(
            root, manifest["binary"]["path"]
        )
        if binary.parent != source:
            raise ValueError("chained migration binary source differs")
        producer_path = evidence_assets.contained_path(
            root, f"{producer}/producer.json"
        )
        producer_entry = {
            "path": producer_path.relative_to(root).as_posix(),
            "sha256": evidence_assets._file_sha256(producer_path),
        }
        record = evidence_assets.read_json_artifact(root, producer_entry)
        if (
            record.get("case_id") != migration._CASE
            or record.get("source_identity") != previous["source_identity"]
            or any(
                record.get("dependency_identity", {}).get(name) != value
                for name, value in _OLD_IDENTITY.items()
            )
        ):
            raise ValueError("chained migration producer identity differs")
    payload = None
    if full:
        history_items = items.get("histories", {}).get("items", {})
        native = (
            kind == "history"
            and "eta" in history_items
            and any(name.startswith("state:") for name in history_items)
        )
        payload = evidence_assets.read_array_products(
            root, entry, array_paths=(("histories", "eta"),) if native else ()
        )
        if (
            payload.get("identity") != _OLD_IDENTITY
            or payload.get("key_sha256") != key
            or payload.get("producer") != producer
        ):
            raise ValueError("chained migration source payload differs")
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
                or (
                    native
                    and (
                        any(
                            name != "eta" and not name.startswith("state:")
                            for name in histories
                        )
                        or not numpy.all(numpy.diff(histories["eta"]) > 0)
                    )
                )
            ):
                raise ValueError("chained migration history dimensions differ")
        elif kind == "product" and "product" not in payload:
            raise ValueError("chained migration product is missing")
    return manifest, producer, producer_entry, payload


def _inventory(root, proof, previous, *, full=False):
    """Bind every saved checkpoint and pointer to the recorded snapshot."""

    root = Path(root).resolve()
    source = evidence_assets.contained_path(
        root, f"resume/{verified_migration._scope(_OLD_IDENTITY)}"
    )
    snapshot = evidence_assets.read_json_artifact(root, _SNAPSHOT)
    expected_pointers = snapshot["pointer_hashes"]
    expected_indexes = {
        path: digest
        for path, digest in snapshot["checkpoint_indexes"].items()
        if evidence_assets.contained_path(root, path).parent == source
    }
    expected_indexes[_TARGET_INDEX["path"]] = _TARGET_INDEX["sha256"]
    indexes = sorted(source.glob("*.rk-index.json"))
    pointers = sorted(source.glob("*.index.json"))
    products = sorted(source.glob("*.product-index.json"))
    if (
        len(indexes) != 5
        or len(pointers) != 63
        or len(products) != 12
        or {path.relative_to(root).as_posix() for path in indexes}
        != set(expected_indexes)
        or {path.relative_to(root).as_posix() for path in pointers + products}
        != set(expected_pointers)
    ):
        raise ValueError("chained migration snapshot inventory differs")
    for path, digest in {
        **expected_indexes,
        **expected_pointers,
        **snapshot["shared_native_manifests"],
    }.items():
        if (
            evidence_assets._file_sha256(
                evidence_assets.contained_path(root, path)
            )
            != digest
        ):
            raise ValueError("chained migration snapshot digest differs")
    links, producers = {}, {}

    def record_source(entry, kind, key, producer=None, start=None, stop=None):
        """Record each exact intermediate artifact and its producer."""

        manifest, actual, producer_entry, payload = _source_manifest(
            root, entry, kind, key, proof, previous, full=full
        )
        items = manifest["products"]["items"]
        if producer is not None and actual != producer:
            raise ValueError("chained migration pointer producer differs")
        if kind == "rk":
            if (
                verified_migration._scalar(items["start"]) != start
                or verified_migration._scalar(items["stop"]) != stop
            ):
                raise ValueError("chained migration chunk bounds differ")
            if full and (
                not isinstance(
                    payload.get("histories"), evidence_assets.RetainedArrayInfo
                )
                or payload["histories"].shape != (1, stop - start, 3507)
                or not isinstance(payload.get("stats"), dict)
                or set(payload["stats"]) != _STATS
                or any(
                    not isinstance(value, int)
                    or isinstance(value, bool)
                    or value < 0
                    for value in payload["stats"].values()
                )
            ):
                raise ValueError("chained migration chunk contents differ")
        details = {
            "entry": entry,
            "kind": kind,
            "key_sha256": key,
            "producer": actual,
        }
        if entry["path"] in links and links[entry["path"]] != details:
            raise ValueError("chained migration artifact link conflicts")
        if actual in producers and producers[actual] != producer_entry:
            raise ValueError("chained migration producer link conflicts")
        links[entry["path"]] = details
        producers[actual] = producer_entry

    for path in indexes:
        index = json.loads(path.read_text(encoding="utf-8"))
        if (
            index.get("schema_version") != 1
            or index.get("identity") != _OLD_IDENTITY
            or not isinstance(index.get("key_sha256"), str)
            or not isinstance(index.get("chunks"), list)
            or not index["chunks"]
        ):
            raise ValueError("chained migration checkpoint identity differs")
        next_node = 0
        for chunk in index["chunks"]:
            start, stop = chunk.get("start"), chunk.get("stop")
            if (
                not isinstance(start, int)
                or isinstance(start, bool)
                or not isinstance(stop, int)
                or isinstance(stop, bool)
                or start != next_node
                or stop <= start
            ):
                raise ValueError("chained migration chunks are not contiguous")
            record_source(
                chunk["artifact"],
                "rk",
                index["key_sha256"],
                start=start,
                stop=stop,
            )
            next_node = stop
    for path, kind, suffix in [
        *((path, "history", ".index.json") for path in pointers),
        *((path, "product", ".product-index.json") for path in products),
    ]:
        pointer = json.loads(path.read_text(encoding="utf-8"))
        key = path.name[: -len(suffix)]
        if (
            pointer.get("schema_version") != 1
            or pointer.get("identity") != _OLD_IDENTITY
            or pointer.get("key_sha256") != key
        ):
            raise ValueError("chained migration pointer identity differs")
        record_source(pointer["artifact"], kind, key, pointer.get("producer"))
    return {
        "indexes": expected_indexes,
        "pointers": expected_pointers,
        "artifacts": links,
        "producers": producers,
        "shared_native_manifests": snapshot["shared_native_manifests"],
    }


def _checked_proof(root, entry, identity, cache):
    """Verify the complete chain and guard cached proof bytes on every read."""

    key = (entry.get("path"), entry.get("sha256"))
    if cache is not None and key in cache:
        path = evidence_assets.contained_path(root, entry.get("path", ""))
        if evidence_assets._file_sha256(path) != entry.get("sha256"):
            raise ValueError("chained migration proof digest differs")
        proof = cache[key]
    else:
        proof = evidence_assets.read_json_artifact(root, entry)
        if proof.get("schema_version") != 1 or proof.get("kind") != _KIND:
            raise ValueError("chained migration proof kind differs")
        target, prior, previous = _context(
            root, proof["target_preflight"], require_current_source=False
        )
        if (
            proof.get("source_identity") != _OLD_IDENTITY
            or proof.get("target_identity") != target
            or proof.get("previous_proof") != _OLD_PROOF
            or proof.get("inventory") != _inventory(root, prior, previous)
        ):
            raise ValueError("chained migration proof inventory differs")
        if cache is not None:
            cache[key] = proof
    if proof.get("target_identity") != identity:
        raise ValueError("chained migration durable scope differs")
    return proof


def _validate_sharing_refresh(
    root, receipt, prior, current_files, verification_entry, checkpoint
):
    """Bind the sharing transition to reviewed source and probe evidence."""

    previous_receipt, previous_files = prior
    old_writer = previous_files[verified_migration._DURABLE_SOURCE]
    delta = {
        name
        for name in previous_files.keys() | current_files.keys()
        if previous_files.get(name) != current_files.get(name)
    }
    if (
        receipt.get("previous_storage_receipt") != _SHARING_PREDECESSOR
        or delta != {_SELF, verified_migration._DURABLE_SOURCE}
        or old_writer
        != _STORAGE_SOURCE_CHANGES[verified_migration._DURABLE_SOURCE]["after"]
        or current_files[verified_migration._DURABLE_SOURCE]
        != _SHARING_NEW_WRITER
        or receipt.get("previous_verification")
        != previous_receipt.get("previous_verification")
        or receipt.get("checkpoint") != previous_receipt.get("checkpoint")
    ):
        raise ValueError("chained migration sharing predecessor differs")

    historical = receipt.get("sharing_previous_writer", {})
    if (
        not isinstance(historical, dict)
        or set(historical)
        != {"source_path", "source_sha256", "snapshot_path", "snapshot_sha256"}
        or historical.get("source_path") != verified_migration._DURABLE_SOURCE
        or historical.get("source_sha256") != old_writer
        or historical.get("snapshot_sha256") != old_writer
        or not isinstance(historical.get("snapshot_path"), str)
        or not historical["snapshot_path"]
        or evidence_assets._file_sha256(
            evidence_assets.contained_path(root, historical["snapshot_path"])
        )
        != old_writer
    ):
        raise ValueError("chained migration sharing source snapshot differs")
    if receipt.get("sharing_change_validation") != _SHARING_VALIDATIONS:
        raise ValueError("chained migration sharing validation differs")
    before = evidence_assets.read_json_artifact(root, _SHARING_BEFORE)
    reports = {
        name: evidence_assets.read_json_artifact(root, link)
        for name, link in _SHARING_VALIDATIONS.items()
    }
    full, execution, provenance = (
        reports["full"],
        reports["execution"],
        reports["provenance"],
    )
    try:
        result = full["result"]
        shape = result["shape"]
        first = result["archive_readback"]
        second = result["second_archive_readback"]
        run = execution["result"]
        proof = provenance["result"]
        error = run["maximum_peak_scaled_source_error"]
        valid = (
            before.get("preflight") == previous_receipt["current_preflight"]
            and full.get("kind") == "production_hardlink_retention_probe"
            and full.get("before") == _SHARING_BEFORE
            and full.get("verification") == verification_entry
            and full.get("failure") is None
            and full["guard"]["reason"] is None
            and full["guard"]["min_free"] >= 12 * 1024**3
            and result["checkpoint_work"] == checkpoint["completed_work"]
            and result["real_rows"] == checkpoint["saved_nodes"]
            and result["synthetic_tail_rows"] > 0
            and len(shape) == 3
            and shape[0] == 1
            and shape[1] == result["real_rows"] + result["synthetic_tail_rows"]
            and first["archive_bytes"] > 0
            and first["verified_arrays"] == shape[2] + 1
            and first["bitwise_equal_to_verified_mirror"] is True
            and second["archive_bytes"] == first["archive_bytes"]
            and second["archive_sha256"] == first["archive_sha256"]
            and second["identical_to_verified_archive"] is True
            and second["independent_paths_same_inode"] is True
            and result["owned_copy_bytes"] > 0
            and result["owned_copy_sampled_rows_bitwise_equal"] is True
            and execution.get("kind")
            == "production_shared_history_real_execution_control"
            and all(
                run[name] is True
                for name in (
                    "both_full_readbacks_equal",
                    "different_key_identities",
                    "independent_binary_paths_same_inode",
                    "separate_manifests",
                )
            )
            and run["compression_calls"] == 1
            and run["source_regression_tolerance"] == 2e-5
            and isinstance(error, (int, float))
            and numpy.isfinite(error)
            and 0 <= error <= 2e-5
            and provenance.get("kind")
            == "production_shared_history_real_migration_control"
            and provenance.get("before") == _SHARING_BEFORE
            and provenance.get("original_checkpoint_and_marker_unchanged")
            is True
            and all(
                proof[name] is True
                for name in (
                    "actual_migration_proof_and_receipts_validated",
                    "both_full_readbacks_equal",
                    "distinct_manifests",
                    "forged_producer_rejected_by_both",
                    "independent_binary_paths_same_inode",
                    "second_key_survives_first_index_manifest_and_"
                    "binary_link_removal",
                    "tampered_binary_rejected_by_both",
                )
            )
            and proof["keys"] == 2
            and proof["compression_calls"] == 1
            and all(
                report.get("previous_writer_sha256") == old_writer
                and report.get("production_writer_sha256")
                == _SHARING_NEW_WRITER
                and report.get("scientific_acceptance") is False
                for report in reports.values()
            )
        )
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError(
            "chained migration sharing validation differs"
        ) from error
    if not valid:
        raise ValueError("chained migration sharing validation differs")
    return [
        (historical["snapshot_path"], old_writer),
        (_SHARING_BEFORE["path"], _SHARING_BEFORE["sha256"]),
        *(
            (entry["path"], entry["sha256"])
            for entry in _SHARING_VALIDATIONS.values()
        ),
    ]


def _comparison_checkpoint_matches(snapshot, saved):
    """Compare a recorded checkpoint to its frozen before snapshot."""

    return all(
        snapshot[name] == saved[name]
        for name in ("path", "sha256", "key_sha256", "chunks")
    ) and (
        snapshot["readback"]["saved_nodes"] == saved["saved_nodes"]
        and snapshot["readback"]["stats"]["completed_work"]
        == saved["completed_work"]
    )


def _comparison_checkpoint_follows(old, new):
    """Require the independently verified one-node checkpoint append."""

    return (
        new["path"] == old["path"]
        and new["key_sha256"] == old["key_sha256"]
        and new["chunks"] == old["chunks"] + 1
        and new["saved_nodes"] == old["saved_nodes"] + 1
        and new["completed_work"] == old["completed_work"] + 1
        and new["appended_chunk"]["start"] == old["saved_nodes"]
        and new["appended_chunk"]["stop"] == new["saved_nodes"]
        and new["previous_prefix_unchanged"] is True
        and new["production_reader_verified"] is True
    )


def _validate_comparison_refresh(
    root, receipt, prior, current_files, verification_entry, checkpoint
):
    """Bind the comparison change to verified history and checkpoint work."""

    previous_receipt, previous_files = prior
    writer_path = verified_migration._DURABLE_SOURCE
    delta = {
        name
        for name in previous_files.keys() | current_files.keys()
        if previous_files.get(name) != current_files.get(name)
    }
    if (
        receipt.get("previous_sharing_receipt") != _COMPARISON_PREDECESSOR
        or delta != {_SELF, writer_path}
        or previous_files.get(writer_path) != _SHARING_NEW_WRITER
        or current_files.get(writer_path) != _COMPARISON_NEW_WRITER
        or verification_entry != _COMPARISON_LAST
        or receipt.get("comparison_change_validation")
        != _COMPARISON_VALIDATION
        or any(
            receipt.get(name) != previous_receipt.get(name)
            for name in (
                "adaptive_change_validation",
                "storage_change_validation",
                "previous_storage_receipt",
                "sharing_previous_writer",
                "sharing_change_validation",
            )
        )
    ):
        raise ValueError("chained migration comparison predecessor differs")
    historical = receipt.get("comparison_previous_writer", {})
    if (
        not isinstance(historical, dict)
        or set(historical)
        != {"source_path", "source_sha256", "snapshot_path", "snapshot_sha256"}
        or historical.get("source_path") != writer_path
        or historical.get("source_sha256") != _SHARING_NEW_WRITER
        or historical.get("snapshot_sha256") != _SHARING_NEW_WRITER
        or not isinstance(historical.get("snapshot_path"), str)
        or not historical["snapshot_path"]
        or evidence_assets._file_sha256(
            evidence_assets.contained_path(root, historical["snapshot_path"])
        )
        != _SHARING_NEW_WRITER
    ):
        raise ValueError(
            "chained migration comparison source snapshot differs"
        )

    origin = evidence_assets.read_json_artifact(root, _COMPARISON_ORIGIN)
    before = evidence_assets.read_json_artifact(root, _COMPARISON_BEFORE)
    first = evidence_assets.read_json_artifact(root, _COMPARISON_FIRST)
    last = evidence_assets.read_json_artifact(root, _COMPARISON_LAST)
    benchmark = evidence_assets.read_json_artifact(
        root, _COMPARISON_VALIDATION
    )
    prior_preflight, _ = verified_migration._preflight(
        root, previous_receipt["current_preflight"]
    )
    first_report = evidence_assets.read_json_artifact(
        root, first["point_report"]
    )
    last_report = evidence_assets.read_json_artifact(
        root, last["point_report"]
    )
    first_history = first["history"]
    last_history = last["history"]
    manifest = evidence_assets.read_json_artifact(
        root, first_history["artifact"]
    )

    try:
        old_checkpoint = previous_receipt["checkpoint"]
        first_checkpoint = first["checkpoint"]
        last_checkpoint = last["checkpoint"]
        result = benchmark["result"]
        manifest_items = manifest["products"]["items"]
        expected_identity = {
            "kind": "mapping",
            "items": {
                name: {"kind": "scalar", "value": value}
                for name, value in receipt["dependency_identity"].items()
            },
        }
        valid = (
            origin.get("preflight") == previous_receipt["current_preflight"]
            and origin.get("migration_proof") == _COMPARISON_PREDECESSOR
            and _comparison_checkpoint_matches(
                origin["target_checkpoint"], old_checkpoint
            )
            and before.get("prior_continuity") == _COMPARISON_ORIGIN
            and before.get("continuation_verification") == _COMPARISON_FIRST
            and before.get("migration_proof") == _COMPARISON_PREDECESSOR
            and before.get("preflight")
            == previous_receipt["current_preflight"]
            and _comparison_checkpoint_matches(
                before["target_checkpoint"], first_checkpoint
            )
            and first.get("completed") is True
            and last.get("completed") is True
            and first.get("scientific_acceptance") is False
            and last.get("scientific_acceptance") is False
            and first.get("before") == _COMPARISON_ORIGIN
            and first.get("source_provenance_receipt")
            == _COMPARISON_PREDECESSOR
            and last.get("before") == _COMPARISON_BEFORE
            and _comparison_checkpoint_follows(
                old_checkpoint, first_checkpoint
            )
            and _comparison_checkpoint_follows(
                first_checkpoint, last_checkpoint
            )
            and all(
                checkpoint[name] == last_checkpoint[name]
                for name in checkpoint
            )
            and all(
                report.get("case_id") == "model_wcdm.yml:w_minus_09"
                and report.get("source_identity")
                == prior_preflight["source_identity"]
                and all(
                    report["dependency_identity"].get(name) == value
                    for name, value in receipt["dependency_identity"].items()
                )
                and report.get("cancelled") is True
                and all(
                    report.get(name) is False
                    for name in (
                        "production_solve_completed",
                        "numerical_accepted",
                        "parity_accepted",
                        "completion_accepted",
                    )
                )
                for report in (first_report, last_report)
            )
            and all(
                first_history[name] == last_history[name]
                for name in ("artifact", "pointer", "pointer_sha256", "arrays")
            )
            and first_history["arrays"] == 3508
            and first_history["production_reader_verified"] is True
            and last_history["archive_digest_verified"] is True
            and last_history["verified_read_observed"] is True
            and last_history["comparison_completed"] is False
            and last_history["new_archive_published"] is False
            and manifest_items["identity"] == expected_identity
            and manifest_items["producer"]
            == {
                "kind": "scalar",
                "value": first["point_report"]["path"].removesuffix(
                    "/report.json"
                ),
            }
            and benchmark.get("kind")
            == "production_streaming_comparison_probe"
            and benchmark.get("verification") == _COMPARISON_FIRST
            and benchmark.get("baseline") == _COMPARISON_LAST
            and benchmark.get("previous_writer_sha256") == _SHARING_NEW_WRITER
            and benchmark.get("production_writer_sha256")
            == _COMPARISON_NEW_WRITER
            and benchmark.get("scientific_acceptance") is False
            and benchmark.get("failure") is None
            and benchmark["guard"]["reason"] is None
            and benchmark["guard"]["min_free"] >= 12 * 1024**3
            and result["nodes"] == 237451
            and result["states"] == 3507
            and result["arrays"] == 3508
            and result["original_archive_sha256"]
            == manifest["binary"]["sha256"]
            and all(
                result[name] is True
                for name in (
                    "all_input_arrays_verified",
                    "archive_unchanged",
                    "pointer_unchanged",
                    "old_producer_preserved",
                    "matching_history_reused",
                )
            )
            and result["materialized_fallback"] is False
        )
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError(
            "chained migration comparison validation differs"
        ) from error
    if not valid:
        raise ValueError("chained migration comparison validation differs")
    return [
        (historical["snapshot_path"], _SHARING_NEW_WRITER),
        *(
            (entry["path"], entry["sha256"])
            for entry in (
                _COMPARISON_ORIGIN,
                _COMPARISON_BEFORE,
                _COMPARISON_FIRST,
                _COMPARISON_LAST,
                _COMPARISON_VALIDATION,
                first["point_report"],
                last["point_report"],
                first_history["artifact"],
            )
        ),
    ]


def _source_refresh_identities(root, marker, proof, identity, cache):
    """Validate receipt-bound source identities for later producers."""

    entries = marker.get("source_provenance_refreshes", [])
    if not isinstance(entries, list):
        raise ValueError("chained migration source refresh list differs")
    if not entries:
        return []
    if any(
        not isinstance(entry, dict) or set(entry) != {"path", "sha256"}
        for entry in entries
    ):
        raise ValueError("chained migration source refresh link differs")
    cache_key = (
        "source_provenance_refreshes",
        tuple((entry["path"], entry["sha256"]) for entry in entries),
    )
    if cache is not None and cache_key in cache:
        cached = cache[cache_key]
        for relative, digest in cached["files"]:
            path = evidence_assets.contained_path(root, relative)
            if evidence_assets._file_sha256(path) != digest:
                raise ValueError(
                    "chained migration source receipt digest differs"
                )
        return copy.deepcopy(cached["identities"])

    identities = []
    verified_files = []
    seen_sources = set()
    validated_receipts = {}
    for entry in entries:
        receipt = evidence_assets.read_json_artifact(root, entry)
        verified_files.append((entry["path"], entry["sha256"]))
        previous_entry = proof.get("target_preflight")
        if (
            receipt.get("schema_version") != 1
            or receipt.get("kind") != _SOURCE_REFRESH_KIND
            or receipt.get("previous_migration_proof") != marker["proof"]
            or receipt.get("previous_preflight") != previous_entry
            or receipt.get("dependency_identity") != identity
            or receipt.get("frozen_cases_unchanged") is not True
            or receipt.get("scientific_acceptance") is not False
        ):
            raise ValueError("chained migration source receipt differs")
        previous, previous_contract = verified_migration._preflight(
            root, previous_entry
        )
        current, current_contract = verified_migration._preflight(
            root, receipt.get("current_preflight", {})
        )
        for link in (
            previous_entry,
            previous["contract_artifact"],
            receipt["current_preflight"],
            current["contract_artifact"],
        ):
            verified_files.append((link["path"], link["sha256"]))
        old_files = previous["source_identity"]["files"]
        new_files = current["source_identity"]["files"]
        changed = {
            name
            for name in old_files.keys() | new_files.keys()
            if old_files.get(name) != new_files.get(name)
        }
        storage_refresh = changed == (
            _SOURCE_REFRESH_FILES | {_ADAPTIVE} | set(_STORAGE_SOURCE_CHANGES)
        )
        sharing_refresh = storage_refresh and (
            new_files.get(verified_migration._DURABLE_SOURCE)
            == _SHARING_NEW_WRITER
        )
        comparison_refresh = storage_refresh and (
            new_files.get(verified_migration._DURABLE_SOURCE)
            == _COMPARISON_NEW_WRITER
        )
        predecessor = None
        if sharing_refresh or comparison_refresh:
            expected_predecessor = (
                _COMPARISON_PREDECESSOR
                if comparison_refresh
                else _SHARING_PREDECESSOR
            )
            predecessor = validated_receipts.get(
                (expected_predecessor["path"], expected_predecessor["sha256"])
            )
            if predecessor is None:
                raise ValueError(
                    "chained migration sharing predecessor missing"
                )
        anchor_refresh = (
            changed == _SOURCE_REFRESH_FILES | {_ADAPTIVE} or storage_refresh
        )
        if changed != _SOURCE_REFRESH_FILES and not anchor_refresh:
            raise ValueError("chained migration source receipt delta differs")
        if anchor_refresh and (
            old_files.get(_ADAPTIVE) != _NEW_ADAPTIVE
            or new_files.get(_ADAPTIVE) != _ANCHOR_ADAPTIVE
        ):
            raise ValueError("chained migration anchor source differs")
        if storage_refresh and any(
            old_files.get(name) != values["before"]
            or new_files.get(name)
            != (
                (
                    _COMPARISON_NEW_WRITER
                    if comparison_refresh
                    else _SHARING_NEW_WRITER
                )
                if (sharing_refresh or comparison_refresh)
                and name == verified_migration._DURABLE_SOURCE
                else values["after"]
            )
            for name, values in _STORAGE_SOURCE_CHANGES.items()
        ):
            raise ValueError("chained migration storage source differs")
        expected_delta = {
            name: {"before": old_files[name], "after": new_files[name]}
            for name in sorted(changed)
        }
        if receipt.get("source_delta") != expected_delta:
            raise ValueError("chained migration source receipt delta differs")
        if previous_contract["cases"] != current_contract["cases"] or set(
            previous_contract["bindings"]
        ) != set(current_contract["bindings"]):
            raise ValueError("chained migration refreshed cases differ")
        for case in previous_contract["bindings"]:
            old_binding = previous_contract["bindings"][case]
            new_binding = current_contract["bindings"][case]
            if any(
                old_binding.get(name) != new_binding.get(name)
                for name in _SOURCE_REFRESH_BINDINGS
            ):
                raise ValueError("chained migration refreshed binding differs")

        overlay = receipt.get("historical_forward_source_overlay", {})
        snapshot = evidence_assets.contained_path(
            root, overlay.get("snapshot_path", "")
        )
        expected_overlay = {
            "source_path": _SELF,
            "source_sha256": old_files[_SELF],
            "snapshot_path": overlay.get("snapshot_path"),
            "snapshot_sha256": old_files[_SELF],
            "physical_identity": identity["physical"],
        }
        if anchor_refresh:
            additional = overlay.get("additional_sources")
            expected_count = 1 + (
                len(_STORAGE_SOURCE_CHANGES) if storage_refresh else 0
            )
            if (
                not isinstance(additional, list)
                or len(additional) != expected_count
            ):
                raise ValueError(
                    "chained migration anchor source overlay differs"
                )
            historical_adaptive = additional[0]
            if (
                not isinstance(historical_adaptive, dict)
                or set(historical_adaptive)
                != {
                    "source_path",
                    "source_sha256",
                    "snapshot_path",
                    "snapshot_sha256",
                }
                or not isinstance(historical_adaptive["snapshot_path"], str)
                or not historical_adaptive["snapshot_path"]
            ):
                raise ValueError(
                    "chained migration anchor source overlay differs"
                )
            adaptive_snapshot = evidence_assets.contained_path(
                root, historical_adaptive.get("snapshot_path", "")
            )
            expected_overlay["additional_sources"] = [
                {
                    "source_path": _ADAPTIVE,
                    "source_sha256": _NEW_ADAPTIVE,
                    "snapshot_path": historical_adaptive.get("snapshot_path"),
                    "snapshot_sha256": _NEW_ADAPTIVE,
                }
            ]
            if (
                historical_adaptive
                != expected_overlay["additional_sources"][0]
                or evidence_assets._file_sha256(adaptive_snapshot)
                != _NEW_ADAPTIVE
            ):
                raise ValueError(
                    "chained migration anchor source overlay differs"
                )
            if receipt.get("adaptive_change_validation") != _ANCHOR_VALIDATION:
                raise ValueError("chained migration anchor validation differs")
            validation = evidence_assets.read_json_artifact(
                root, _ANCHOR_VALIDATION
            )
            if (
                validation.get("kind")
                != "wcdm_anchor_optimization_differential"
                or validation.get("previous_source")
                != {
                    "path": historical_adaptive["snapshot_path"],
                    "sha256": _NEW_ADAPTIVE,
                }
                or validation.get("current_source_sha256") != _ANCHOR_ADAPTIVE
                or validation.get("all_diagnostics_equal") is not True
                or validation.get("scientific_acceptance") is not False
                or len(validation.get("selected_states", [])) != 64
                or len(validation.get("comparisons", [])) != 4
            ):
                raise ValueError("chained migration anchor validation differs")
            verified_files.append(
                (
                    historical_adaptive["snapshot_path"],
                    historical_adaptive["snapshot_sha256"],
                )
            )
            verified_files.append(
                (_ANCHOR_VALIDATION["path"], _ANCHOR_VALIDATION["sha256"])
            )
            if storage_refresh:
                for name, historical in zip(
                    _STORAGE_SOURCE_CHANGES, additional[1:]
                ):
                    if (
                        not isinstance(historical, dict)
                        or set(historical)
                        != {
                            "source_path",
                            "source_sha256",
                            "snapshot_path",
                            "snapshot_sha256",
                        }
                        or not isinstance(historical["snapshot_path"], str)
                        or not historical["snapshot_path"]
                    ):
                        raise ValueError(
                            "chained migration storage source overlay differs"
                        )
                    old_digest = _STORAGE_SOURCE_CHANGES[name]["before"]
                    expected = {
                        "source_path": name,
                        "source_sha256": old_digest,
                        "snapshot_path": historical["snapshot_path"],
                        "snapshot_sha256": old_digest,
                    }
                    historical_path = evidence_assets.contained_path(
                        root, historical["snapshot_path"]
                    )
                    if historical != expected or (
                        evidence_assets._file_sha256(historical_path)
                        != old_digest
                    ):
                        raise ValueError(
                            "chained migration storage source overlay differs"
                        )
                    expected_overlay["additional_sources"].append(expected)
                    verified_files.append(
                        (historical["snapshot_path"], old_digest)
                    )
        if (
            overlay != expected_overlay
            or evidence_assets._file_sha256(snapshot) != old_files[_SELF]
        ):
            raise ValueError(
                "chained migration historical source overlay differs"
            )
        verified_files.append(
            (overlay["snapshot_path"], overlay["snapshot_sha256"])
        )

        verification_entry = receipt.get("previous_verification", {})
        verification = evidence_assets.read_json_artifact(
            root, verification_entry
        )
        verified_files.append(
            (verification_entry["path"], verification_entry["sha256"])
        )
        try:
            checkpoint = verification["checkpoint"]
            checkpoint_record = {
                name: checkpoint[name]
                for name in (
                    "path",
                    "sha256",
                    "key_sha256",
                    "chunks",
                    "saved_nodes",
                    "completed_work",
                )
            }
        except (KeyError, TypeError) as error:
            raise ValueError(
                "chained migration previous checkpoint record differs"
            ) from error
        if (
            not verification.get("completed")
            or verification.get("scientific_acceptance") is not False
            or receipt.get("checkpoint") != checkpoint_record
            or receipt.get("previous_product_inventory_count")
            != len(proof.get("inventory", {}).get("artifacts", {}))
        ):
            raise ValueError("chained migration previous checkpoint differs")

        if storage_refresh and not comparison_refresh:
            if (
                receipt.get("storage_change_validation")
                != _STORAGE_VALIDATIONS
            ):
                raise ValueError(
                    "chained migration storage validation differs"
                )
            reports = {
                name: evidence_assets.read_json_artifact(root, entry)
                for name, entry in _STORAGE_VALIDATIONS.items()
            }
            verified_files.extend(
                (entry["path"], entry["sha256"])
                for entry in _STORAGE_VALIDATIONS.values()
            )
            writer = reports["writer"]
            callback = reports["callback"]
            execution = reports["execution"]
            try:
                result = writer["result"]
                shape = result["shape"]
                readback = result["archive_readback"]
                writer_valid = (
                    writer.get("kind") == "production_single_archive_probe"
                    and writer.get("production_writer_sha256")
                    == (
                        predecessor[1][verified_migration._DURABLE_SOURCE]
                        if sharing_refresh
                        else new_files[verified_migration._DURABLE_SOURCE]
                    )
                    and writer.get("scientific_acceptance") is False
                    and writer.get("failure") is None
                    and writer.get("verification") == verification_entry
                    and writer["guard"]["min_free"] >= 12 * 1024**3
                    and result["checkpoint_work"]
                    == checkpoint["completed_work"]
                    and result["real_rows"] == checkpoint["saved_nodes"]
                    and result["synthetic_tail_rows"] > 0
                    and len(shape) == 3
                    and shape[0] == 1
                    and shape[1]
                    == result["real_rows"] + result["synthetic_tail_rows"]
                    and readback["archive_bytes"] > 0
                    and readback["verified_arrays"] == shape[2] + 1
                    and readback["bitwise_equal_to_verified_mirror"] is True
                )
            except (KeyError, TypeError, IndexError) as error:
                raise ValueError(
                    "chained migration writer validation differs"
                ) from error
            old_mode = old_files[verified_migration._MODE_SOURCE]
            new_mode = new_files[verified_migration._MODE_SOURCE]
            error = execution.get("maximum_peak_scaled_source_error")
            if (
                not writer_valid
                or callback.get("kind")
                != "production_ownership_controlled_real_callback_validation"
                or callback.get("source_sha256") != old_mode
                or callback.get("prototype_sha256") != new_mode
                or callback.get("normal_products_equal") is not True
                or callback.get("callback_semantics_equal") is not True
                or callback.get("interrupted_sink_equal") is not True
                or callback.get("scientific_acceptance") is not False
                or execution.get("kind")
                != "production_ownership_real_execution_validation"
                or execution.get("mode_source_sha256") != old_mode
                or execution.get("mode_prototype_sha256") != new_mode
                or execution.get("execution_source_sha256")
                != old_files[_EXECUTION]
                or execution.get("execution_prototype_sha256")
                != new_files[_EXECUTION]
                or execution.get("source_regression_tolerance") != 2e-5
                or not isinstance(error, (int, float))
                or not numpy.isfinite(error)
                or not 0 <= error <= 2e-5
                or execution.get("within_run_durable_matches_callbacks")
                is not True
                or execution.get("scientific_acceptance") is not False
            ):
                raise ValueError(
                    "chained migration storage validation differs"
                )

        if sharing_refresh:
            verified_files.extend(
                _validate_sharing_refresh(
                    root,
                    receipt,
                    predecessor,
                    new_files,
                    verification_entry,
                    checkpoint,
                )
            )

        if comparison_refresh:
            verified_files.extend(
                _validate_comparison_refresh(
                    root,
                    receipt,
                    predecessor,
                    new_files,
                    verification_entry,
                    checkpoint,
                )
            )

        source = current["source_identity"]
        if source["sha256"] in seen_sources:
            raise ValueError("chained migration source receipt is duplicated")
        seen_sources.add(source["sha256"])
        identities.append(source)
        validated_receipts[(entry["path"], entry["sha256"])] = (
            receipt,
            new_files,
        )

    if cache is not None:
        cache[cache_key] = {
            "identities": copy.deepcopy(identities),
            "files": tuple(verified_files),
        }
    return identities


def _verify_artifact(root, entry, identity, manifest, proof, proof_entry):
    """Require exact content and both links for a migrated artifact."""

    annotation = manifest.get("migration")
    if not isinstance(annotation, dict) or annotation != entry.get(
        "migration"
    ):
        raise ValueError("chained migration provenance differs")
    original = annotation.get("source", {})
    details = proof["inventory"]["artifacts"].get(original.get("path"))
    if (
        annotation.get("proof") != proof_entry
        or not details
        or details.get("entry") != original
    ):
        raise ValueError("chained migration source is outside proof")
    producer_entry = proof["inventory"]["producers"][details["producer"]]
    evidence_assets.read_json_artifact(root, producer_entry)
    prior = evidence_assets.read_json_artifact(root, _OLD_PROOF)
    previous, _ = verified_migration._preflight(root, _OLD_PREFLIGHT)
    original_manifest, _, _, _ = _source_manifest(
        root,
        original,
        details["kind"],
        details["key_sha256"],
        prior,
        previous,
        full=False,
    )
    expected = copy.deepcopy(original_manifest)
    physical = expected["products"]["items"]["identity"]["items"]["physical"]
    if verified_migration._scalar(physical) != _OLD_IDENTITY["physical"]:
        raise ValueError("chained migration original identity differs")
    physical["value"] = identity["physical"]
    expected["migration"] = annotation
    if expected != manifest:
        raise ValueError("chained migration changed original content")


def verify_migration_scope(root, identity, marker, entry, manifest, cache):
    """Enforce the chained proof for both migrated and later artifacts."""

    if (
        marker.get("schema_version") != 1
        or marker.get("kind") != _KIND
        or marker.get("target_identity") != identity
        or not isinstance(marker.get("proof"), dict)
    ):
        raise ValueError("chained migration scope marker differs")
    proof = _checked_proof(root, marker["proof"], identity, cache)
    root = Path(root).resolve()
    refreshed_sources = _source_refresh_identities(
        root, marker, proof, identity, cache
    )
    path = evidence_assets.contained_path(root, entry.get("path", ""))
    relative = path.relative_to(root).as_posix()
    target_prefix = f"resume/{verified_migration._scope(identity)}/"
    if relative != entry.get("path") or not relative.startswith(target_prefix):
        raise ValueError("chained migration target path differs")
    matches = [
        details["entry"]
        for source, details in proof["inventory"]["artifacts"].items()
        if relative == target_prefix + Path(source).name
    ]
    if len(matches) > 1:
        raise ValueError("chained migration source path is ambiguous")
    if matches:
        expected = {"proof": marker["proof"], "source": matches[0]}
        if (
            entry.get("migration") != expected
            or manifest.get("migration") != expected
        ):
            raise ValueError("chained migration provenance differs")
        _verify_artifact(
            root, entry, identity, manifest, proof, marker["proof"]
        )
    elif "migration" in entry or "migration" in manifest:
        raise ValueError("chained artifact is outside the reviewed inventory")
    else:
        producer = verified_migration._scalar(
            manifest["products"]["items"]["producer"]
        )
        if not isinstance(producer, str):
            raise ValueError("current producer identity is missing")
        path = evidence_assets.contained_path(
            root, f"{producer}/producer.json"
        )
        record = evidence_assets.read_json_artifact(
            root,
            {
                "path": path.relative_to(root).as_posix(),
                "sha256": evidence_assets._file_sha256(path),
            },
        )
        target, _ = verified_migration._preflight(
            root, proof["target_preflight"]
        )
        if (
            record.get("case_id") != verified_migration._CASE
            or record.get("source_identity")
            not in [target["source_identity"], *refreshed_sources]
            or any(
                record.get("dependency_identity", {}).get(name) != value
                for name, value in identity.items()
            )
        ):
            raise ValueError("current producer identity differs")


def migrate_reviewed_checkpoint(root, target_preflight):
    """Publish the pinned WCDM chain without changing existing archives."""

    root = Path(root).resolve()
    identity, prior, previous = _context(root, target_preflight)
    scope = verified_migration._scope(identity)
    target = evidence_assets.contained_path(root, f"resume/{scope}")
    if target.exists():
        raise FileExistsError("chained migration target already exists")
    inventory = _inventory(root, prior, previous, full=True)
    proof = evidence_assets.write_json_artifact(
        root,
        f"migrations/{_KIND}-{uuid.uuid4().hex}.json",
        {
            "schema_version": 1,
            "kind": _KIND,
            "source_identity": _OLD_IDENTITY,
            "target_identity": identity,
            "target_preflight": target_preflight,
            "previous_proof": _OLD_PROOF,
            "inventory": inventory,
        },
    )
    stage_name = f".migration-{uuid.uuid4().hex}"
    stage = evidence_assets.contained_path(root, f"resume/{stage_name}")
    stage.mkdir(parents=True)
    mapped = {}
    try:
        evidence_assets.write_json_artifact(
            root,
            f"resume/{stage_name}/migration.json",
            {
                "schema_version": 1,
                "kind": _KIND,
                "target_identity": identity,
                "proof": proof,
            },
        )
        proof_data = evidence_assets.read_json_artifact(root, proof)
        for source_path, details in inventory["artifacts"].items():
            original = details["entry"]
            manifest = evidence_assets.read_json_artifact(root, original)
            updated = copy.deepcopy(manifest)
            updated["products"]["items"]["identity"]["items"]["physical"][
                "value"
            ] = identity["physical"]
            annotation = {"proof": proof, "source": original}
            updated["migration"] = annotation
            name = Path(source_path).name
            if name in {Path(value).name for value in mapped}:
                raise ValueError("chained migration source names collide")
            entry = evidence_assets.write_json_artifact(
                root, f"resume/{stage_name}/{name}", updated
            )
            entry["migration"] = annotation
            _verify_artifact(root, entry, identity, updated, proof_data, proof)
            mapped[source_path] = {
                "path": f"resume/{scope}/{name}",
                "sha256": entry["sha256"],
                "migration": annotation,
            }
        for index_path in inventory["indexes"]:
            path = evidence_assets.contained_path(root, index_path)
            index = json.loads(path.read_text(encoding="utf-8"))
            index["identity"] = identity
            for chunk in index["chunks"]:
                chunk["artifact"] = mapped[chunk["artifact"]["path"]]
            evidence_assets.write_json_artifact(
                root, f"resume/{stage_name}/{path.name}", index
            )
        for pointer_path in inventory["pointers"]:
            path = evidence_assets.contained_path(root, pointer_path)
            pointer = json.loads(path.read_text(encoding="utf-8"))
            pointer["identity"] = identity
            pointer["artifact"] = mapped[pointer["artifact"]["path"]]
            evidence_assets.write_json_artifact(
                root, f"resume/{stage_name}/{path.name}", pointer
            )
        if target.exists():
            raise FileExistsError("chained migration target appeared")
        os.rename(stage, target)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return {
        "identity": identity,
        "scope": scope,
        "proof": proof,
        "checkpoint_indexes": len(inventory["indexes"]),
        "durable_indexes": len(inventory["pointers"]),
        "artifacts": len(mapped),
    }
