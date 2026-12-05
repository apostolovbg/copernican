"""Tests for the reviewed, provenance-bound checkpoint migration."""

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy

from copernican.lib.likelihoods.cmb import evidence_assets, verified_migration
from copernican.lib.likelihoods.cmb.durable_history import (
    DurableHistories,
    RKCheckpoint,
)


class VerifiedMigrationTestCase(unittest.TestCase):
    """Preserve source artifacts and reject unsupported identity changes."""

    def test_source_delta_rejects_unrelated_changes(self):
        migration = verified_migration
        history = migration._HISTORY_SOURCE
        durable = migration._DURABLE_SOURCE
        old = {history: "old-history", durable: "old-durable", "model": "same"}
        new = {
            history: "new-history",
            durable: "new-durable",
            migration._MIGRATION_SOURCE: "verifier",
            "model": "same",
        }
        old_review = {history: "old-history", durable: "old-durable"}
        new_review = {history: "new-history", durable: "new-durable"}
        migration._validate_source_delta(old, new, old_review, new_review)
        for changed in (
            {**new, "model": "changed"},
            {**new, history: "different"},
            {**new, "new-source": "unreviewed"},
        ):
            with self.subTest(changed=changed):
                with self.assertRaises(ValueError):
                    migration._validate_source_delta(
                        old, changed, old_review, new_review
                    )
        with self.assertRaises(ValueError):
            migration._validate_source_delta(
                old,
                {
                    key: value
                    for key, value in new.items()
                    if key != migration._MIGRATION_SOURCE
                },
                old_review,
                new_review,
            )

    def test_reviewed_delta_binds_every_blocked_history_source(self):
        """Each reviewed integration and storage change is mandatory."""

        migration = verified_migration
        expected = {
            migration._HISTORY_SOURCE,
            migration._DURABLE_SOURCE,
            migration._EVOLUTION_SOURCE,
            migration._MODE_SOURCE,
        }
        self.assertEqual(set(migration._REVIEWED_OLD), expected)
        self.assertEqual(set(migration._REVIEWED_NEW), expected)
        old = {**migration._REVIEWED_OLD, "unchanged": "same"}
        new = {
            **migration._REVIEWED_NEW,
            migration._MIGRATION_SOURCE: "verifier",
            "unchanged": "same",
        }
        migration._validate_source_delta(
            old, new, migration._REVIEWED_OLD, migration._REVIEWED_NEW
        )
        for name in expected:
            with self.subTest(name=name), self.assertRaises(ValueError):
                migration._validate_source_delta(
                    old,
                    {**new, name: old[name]},
                    migration._REVIEWED_OLD,
                    migration._REVIEWED_NEW,
                )

    def test_normalized_verifier_digest_binds_all_but_its_pin(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "verifier.py"
            source.write_text('_SELF_AST_SHA = "first"\nvalue = 1\n')
            digest = verified_migration._normalized_verifier_digest(source)
            source.write_text('_SELF_AST_SHA = "second"\nvalue = 1\n')
            self.assertEqual(
                digest, verified_migration._normalized_verifier_digest(source)
            )
            source.write_text('_SELF_AST_SHA = "second"\nvalue = 2\n')
            self.assertNotEqual(
                digest, verified_migration._normalized_verifier_digest(source)
            )

    def test_historical_review_rejects_new_execution_sources(self):
        """Later execution changes cannot inherit the old source review."""

        verifier = Path(verified_migration.__file__).resolve()
        self.assertEqual(
            verified_migration._normalized_verifier_digest(verifier),
            verified_migration._SELF_AST_SHA,
        )
        repository = verifier.parents[4]
        current = {}
        for name, expected in verified_migration._REVIEWED_NEW.items():
            with self.subTest(source=name):
                actual = hashlib.sha256((repository / name).read_bytes())
                current[name] = actual.hexdigest()
                if name in {
                    verified_migration._DURABLE_SOURCE,
                    verified_migration._MODE_SOURCE,
                }:
                    self.assertNotEqual(current[name], expected)
                else:
                    self.assertEqual(current[name], expected)
        current[verified_migration._MIGRATION_SOURCE] = "verifier"
        with self.assertRaisesRegex(ValueError, "target does not match"):
            verified_migration._validate_source_delta(
                verified_migration._REVIEWED_OLD,
                current,
                verified_migration._REVIEWED_OLD,
                verified_migration._REVIEWED_NEW,
            )

    def test_migrate_reviewed_checkpoint_preserves_and_verifies_products(self):
        """New scope reads old bytes only through the recorded proof."""

        migration = verified_migration
        old_identity = dict(migration._OLD_IDENTITY)
        new_identity = {**old_identity, "physical": "c" * 64}
        key = ("batched_native_rk4", "fixture")
        history_key = ("native", "fixture")
        product_key = ("product", "fixture")
        stats = {
            "rk_stage_count": 20,
            "total_substep_count": 5,
            "maximum_substeps": 1,
            "split_interval_count": 0,
            "split_group_count": 0,
            "completed_work": 5,
        }
        history = numpy.arange(36.0).reshape(1, 6, 6)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = DurableHistories(root, old_identity, "cases/original")
            checkpoint = RKCheckpoint(original, key, interval_seconds=0)
            checkpoint.record(history, 2, stats)
            checkpoint.record(history, 5, stats)
            original.set(history_key, {"state": numpy.arange(6.0)})
            original.set_product(product_key, {"spectrum": numpy.arange(4.0)})
            index_path = root / (checkpoint.stem + ".rk-index.json")
            index_bytes = index_path.read_bytes()
            index = json.loads(index_bytes)
            checkpoint_entry = {
                "path": index_path.relative_to(root).as_posix(),
                "sha256": hashlib.sha256(index_bytes).hexdigest(),
            }
            pointer_paths = [
                root / (original._stem(history_key) + ".index.json"),
                root / (original._stem(product_key) + ".product-index.json"),
            ]
            producer = evidence_assets.write_json_artifact(
                root,
                "cases/original/producer.json",
                {
                    "case_id": migration._CASE,
                    "dependency_identity": old_identity,
                },
            )
            inventory = {
                "checkpoint": checkpoint_entry,
                "pointers": {
                    path.relative_to(
                        root
                    ).as_posix(): evidence_assets._file_sha256(path)
                    for path in pointer_paths
                },
                "artifacts": {},
                "producers": {"cases/original": producer},
            }
            links = [
                (chunk["artifact"], "rk", index["key_sha256"])
                for chunk in index["chunks"]
            ]
            for path, kind in zip(pointer_paths, ("history", "product")):
                pointer = json.loads(path.read_text())
                links.append(
                    (pointer["artifact"], kind, pointer["key_sha256"])
                )
            for entry, kind, key_sha in links:
                evidence_assets.read_array_products(root, entry)
                inventory["artifacts"][entry["path"]] = {
                    "sha256": entry["sha256"],
                    "kind": kind,
                    "key_sha256": key_sha,
                    "producer": "cases/original",
                }

            with (
                mock.patch.object(
                    migration, "_reviewed_context", return_value=new_identity
                ),
                mock.patch.object(
                    migration, "_inventory", return_value=inventory
                ),
                mock.patch.object(
                    migration,
                    "_preflight",
                    return_value=({"source_identity": {"sha256": "new"}}, {}),
                ),
            ):
                target_preflight = {"path": "preflight", "sha256": "f" * 64}
                operation = migration.migrate_reviewed_checkpoint
                result = operation(root, target_preflight)
                self.assertEqual(result["checkpoint_chunks"], 2)
                self.assertEqual(result["durable_indexes"], 2)
                self.assertEqual(index_path.read_bytes(), index_bytes)
                migrated = DurableHistories(root, new_identity, "cases/new")
                restored = numpy.zeros_like(history)
                interval, counters = RKCheckpoint(migrated, key).restore(
                    restored
                )
                self.assertEqual(interval, 5)
                self.assertEqual(counters, stats)
                numpy.testing.assert_array_equal(restored, history)
                numpy.testing.assert_array_equal(
                    migrated.get(history_key)["state"], numpy.arange(6.0)
                )
                numpy.testing.assert_array_equal(
                    migrated.get_product(product_key)["spectrum"],
                    numpy.arange(4.0),
                )
                evidence_assets.write_json_artifact(
                    root,
                    "cases/new/producer.json",
                    {
                        "case_id": migration._CASE,
                        "dependency_identity": new_identity,
                        "source_identity": {"sha256": "new"},
                    },
                )
                migrated.set_product(("new",), {"spectrum": numpy.ones(2)})
                numpy.testing.assert_array_equal(
                    migrated.get_product(("new",))["spectrum"], numpy.ones(2)
                )
                target_index = root / (
                    RKCheckpoint(migrated, key).stem + ".rk-index.json"
                )
                target = json.loads(target_index.read_text())
                annotation = target["chunks"][0]["artifact"]["migration"]
                self.assertEqual(
                    annotation["source"], index["chunks"][0]["artifact"]
                )
                proof = evidence_assets.read_json_artifact(
                    root, result["proof"]
                )
                self.assertEqual(proof["source_identity"], old_identity)
                self.assertEqual(proof["target_identity"], new_identity)
                producer_path = root / producer["path"]
                producer_bytes = producer_path.read_bytes()
                producer_path.write_bytes(producer_bytes + b" ")
                with self.assertRaisesRegex(ValueError, "digest"):
                    migrated.get(history_key)
                producer_path.write_bytes(producer_bytes)
                migrated_entry = target["chunks"][0]["artifact"]
                migrated_manifest = evidence_assets.read_json_artifact(
                    root, migrated_entry
                )
                self.assertEqual(
                    migrated_manifest["products"]["items"]["producer"][
                        "value"
                    ],
                    "cases/original",
                )
                with self.assertRaisesRegex(ValueError, "durable scope"):
                    migration.verify_migrated_artifact(
                        root,
                        migrated_entry,
                        {**new_identity, "numerical": "e" * 64},
                    )
                with mock.patch.object(
                    migration, "_inventory", return_value={}
                ):
                    with self.assertRaisesRegex(
                        ValueError, "source inventory"
                    ):
                        migration.verify_migrated_artifact(
                            root, migrated_entry, new_identity
                        )

                forged_manifest = copy.deepcopy(migrated_manifest)
                producer_node = forged_manifest["products"]["items"][
                    "producer"
                ]
                producer_node["value"] = "cases/forged"
                forged_entry = evidence_assets.write_json_artifact(
                    root, migrated_entry["path"], forged_manifest
                )
                forged_entry["migration"] = migrated_entry["migration"]
                with self.assertRaisesRegex(ValueError, "changed original"):
                    migration.verify_migrated_artifact(
                        root, forged_entry, new_identity
                    )
                evidence_assets.write_json_artifact(
                    root, migrated_entry["path"], migrated_manifest
                )

                proof_path = root / result["proof"]["path"]
                proof_bytes = proof_path.read_bytes()
                proof_path.write_bytes(proof_bytes + b" ")
                with self.assertRaisesRegex(ValueError, "digest"):
                    migration.verify_migrated_artifact(
                        root, migrated_entry, new_identity
                    )
                with self.assertRaisesRegex(ValueError, "digest"):
                    migrated.get(history_key)
                proof_path.write_bytes(proof_bytes)

                missing = copy.deepcopy(target)
                missing["chunks"][0]["artifact"].pop("migration")
                evidence_assets.write_json_artifact(
                    root, target_index.relative_to(root), missing
                )
                with self.assertRaisesRegex(ValueError, "provenance"):
                    RKCheckpoint(
                        DurableHistories(root, new_identity, "cases/retry"),
                        key,
                    ).restore(numpy.zeros_like(history))
                evidence_assets.write_json_artifact(
                    root, target_index.relative_to(root), target
                )

                unmarked_manifest = copy.deepcopy(migrated_manifest)
                unmarked_manifest.pop("migration")
                renamed = evidence_assets.write_json_artifact(
                    root,
                    f"resume/{migrated.scope}/renamed.json",
                    unmarked_manifest,
                )
                with self.assertRaisesRegex(ValueError, "current producer"):
                    migrated._read_array_products(renamed)
                unmarked_entry = evidence_assets.write_json_artifact(
                    root, migrated_entry["path"], unmarked_manifest
                )
                unmarked_index = copy.deepcopy(target)
                unmarked_index["chunks"][0]["artifact"] = unmarked_entry
                evidence_assets.write_json_artifact(
                    root, target_index.relative_to(root), unmarked_index
                )
                with self.assertRaisesRegex(ValueError, "provenance"):
                    RKCheckpoint(
                        DurableHistories(root, new_identity, "cases/retry"),
                        key,
                    ).restore(numpy.zeros_like(history))
                alias = copy.deepcopy(unmarked_index)
                artifact = alias["chunks"][0]["artifact"]
                artifact["path"] = artifact["path"].replace(
                    f"resume/{migrated.scope}/",
                    f"resume/{migrated.scope}/./",
                )
                evidence_assets.write_json_artifact(
                    root, target_index.relative_to(root), alias
                )
                with self.assertRaisesRegex(ValueError, "provenance"):
                    RKCheckpoint(
                        DurableHistories(root, new_identity, "cases/retry"),
                        key,
                    ).restore(numpy.zeros_like(history))
                evidence_assets.write_json_artifact(
                    root, migrated_entry["path"], migrated_manifest
                )
                evidence_assets.write_json_artifact(
                    root, target_index.relative_to(root), target
                )

                source_manifest = evidence_assets.read_json_artifact(
                    root, index["chunks"][0]["artifact"]
                )
                binary = root / source_manifest["binary"]["path"]
                binary.write_bytes(b"corrupted")
                with self.assertRaisesRegex(ValueError, "binary digest"):
                    RKCheckpoint(
                        DurableHistories(root, new_identity, "cases/retry"),
                        key,
                    ).restore(numpy.zeros_like(history))


if __name__ == "__main__":
    unittest.main()
