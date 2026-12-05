"""Exercise the pinned chained migration and fail-closed checkpoint reads."""

from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy

from copernican.lib.likelihoods.cmb import (
    diagnostics,
    durable_history,
    evidence_assets,
)
from copernican.lib.likelihoods.cmb import (
    scale_retention_migration as migration,
)
from copernican.lib.likelihoods.cmb import verified_migration


class ScaleRetentionMigrationTestCase(unittest.TestCase):
    """Keep provenance, source pinning and restored values verifiable."""

    def test_comparison_checkpoint_helpers_bind_exact_append(self):
        """Only the saved snapshot and a verified contiguous node match."""

        old = {
            "path": "resume/index.json",
            "sha256": "a" * 64,
            "key_sha256": "b" * 64,
            "chunks": 4,
            "saved_nodes": 5,
            "completed_work": 6,
        }
        snapshot = {
            **old,
            "readback": {
                "saved_nodes": 5,
                "stats": {"completed_work": 6},
            },
        }
        self.assertTrue(
            migration._comparison_checkpoint_matches(snapshot, old)
        )
        bad_snapshot = copy.deepcopy(snapshot)
        bad_snapshot["readback"]["stats"]["completed_work"] += 1
        self.assertFalse(
            migration._comparison_checkpoint_matches(bad_snapshot, old)
        )
        new = {
            **old,
            "sha256": "c" * 64,
            "chunks": 5,
            "saved_nodes": 6,
            "completed_work": 7,
            "appended_chunk": {"start": 5, "stop": 6},
            "previous_prefix_unchanged": True,
            "production_reader_verified": True,
        }
        self.assertTrue(migration._comparison_checkpoint_follows(old, new))
        for field in (
            "path",
            "key_sha256",
            "chunks",
            "saved_nodes",
            "completed_work",
        ):
            changed = copy.deepcopy(new)
            changed[field] = None
            self.assertFalse(
                migration._comparison_checkpoint_follows(old, changed)
            )
        for field in ("start", "stop"):
            changed = copy.deepcopy(new)
            changed["appended_chunk"][field] += 1
            self.assertFalse(
                migration._comparison_checkpoint_follows(old, changed)
            )
        for field in (
            "previous_prefix_unchanged",
            "production_reader_verified",
        ):
            changed = dict(new, **{field: False})
            self.assertFalse(
                migration._comparison_checkpoint_follows(old, changed)
            )

    def test_reviewed_storage_change_and_verifier_pins(self):
        """Recover the pinned predecessor from the three storage edits."""

        path = (
            Path(migration.__file__).resolve().parents[4] / migration._ADAPTIVE
        )
        current = path.read_text(encoding="utf-8")
        self.assertEqual(
            hashlib.sha256(current.encode()).hexdigest(),
            migration._ANCHOR_ADAPTIVE,
        )
        # Recover the historical verifier input before the reviewed anchor
        # optimization; the chained proof remains pinned to its old source.
        anchor_changes = (
            (
                "    # Scalar interpolation needs only its two neighboring "
                "nodes. Restricting\n"
                "    # those views avoids copying a whole strided native "
                "history per anchor.\n"
                "    anchor_slices = {}\n"
                "    for anchor_name, coordinate in "
                "anchor_coordinates.items():\n"
                "        slices = []\n"
                "        for grid in (coarse_grid, fine_grid):\n"
                "            right = min(\n"
                "                max(\n"
                "                    int(numpy.searchsorted(grid, coordinate, "
                'side="right")), 1\n'
                "                ),\n"
                "                grid.size - 1,\n"
                "            )\n"
                "            slices.append(slice(right - 1, right + 1))\n"
                "        anchor_slices[anchor_name] = tuple(slices)\n",
                "",
            ),
            (
                "        coarse_slice, fine_slice = "
                "anchor_slices[anchor_name]\n",
                "",
            ),
            (
                "numpy.interp(\n"
                "                    coordinate,\n"
                "                    coarse_grid[coarse_slice],\n"
                "                    coarse_values[coarse_slice],\n"
                "                )",
                "numpy.interp(coordinate, coarse_grid, coarse_values)",
            ),
            (
                "numpy.interp(\n"
                "                    coordinate,\n"
                "                    fine_grid[fine_slice],\n"
                "                    fine_values[fine_slice],\n"
                "                )",
                "numpy.interp(coordinate, fine_grid, fine_values)",
            ),
        )
        for updated, original in anchor_changes:
            self.assertEqual(current.count(updated), 1)
            current = current.replace(updated, original)
        self.assertEqual(
            hashlib.sha256(current.encode()).hexdigest(),
            migration._NEW_ADAPTIVE,
        )
        changes = (
            (
                "history_scales: dict[str, float] = {}",
                "history_samples: dict[str, "
                "tuple[numpy.ndarray, numpy.ndarray, float]] = {}",
            ),
            (
                "history_scales[str(name)] = scale",
                "history_samples[str(name)] = "
                "(coarse_sample, fine_sample, scale)",
            ),
            (
                "history_scale = history_scales[str(name)]",
                "history_scale = history_samples[str(name)][2]",
            ),
        )
        for updated, original in changes:
            self.assertEqual(current.count(updated), 1)
            current = current.replace(updated, original)
        self.assertEqual(
            hashlib.sha256(current.encode()).hexdigest(),
            migration._OLD_ADAPTIVE,
        )
        self.assertEqual(
            verified_migration._normalized_verifier_digest(migration.__file__),
            migration._SELF_AST_SHA,
        )

    def test_context_rejects_unreviewed_sources_and_frozen_bindings(self):
        """Only the pinned source delta and unchanged cases may migrate."""

        case_id = verified_migration._CASE
        binding = {
            "physical_inputs": {"hubble": 0.7},
            "declaration_sha256": "declaration",
            "request": {"ells": [2, 3]},
            "numerical_plan": {"depth": 4},
            "reference_artifact": {"sha256": "reference"},
        }
        contract = {
            "cases": {
                case_id: {"reference_identity": "r", "reference_sha256": "s"},
                "auxiliary": {},
            },
            "bindings": {case_id: binding, "auxiliary": {}},
        }
        old = {
            "source_identity": {
                "files": {
                    migration._ADAPTIVE: migration._OLD_ADAPTIVE,
                    verified_migration._MIGRATION_SOURCE: (
                        migration._OLD_VERIFIER
                    ),
                    "unchanged": "same",
                }
            }
        }
        new = {
            "source_identity": {
                "files": {
                    migration._ADAPTIVE: migration._NEW_ADAPTIVE,
                    verified_migration._MIGRATION_SOURCE: "updated verifier",
                    migration._SELF: "new verifier",
                    "unchanged": "same",
                }
            }
        }
        identity = {**migration._OLD_IDENTITY, "physical": "c" * 64}
        from copernican.lib.likelihoods.cmb import diagnostics

        with (
            mock.patch.object(
                migration, "_previous_proof", return_value=({}, old, contract)
            ),
            mock.patch.object(
                verified_migration,
                "_normalized_verifier_digest",
                side_effect=lambda path: (
                    migration._SELF_AST_SHA
                    if Path(path).name == Path(migration.__file__).name
                    else verified_migration._SELF_AST_SHA
                ),
            ),
            mock.patch.object(
                verified_migration, "_preflight", return_value=(new, contract)
            ) as preflight,
            mock.patch.object(
                diagnostics,
                "cmb_completion_source_identity",
                return_value=new["source_identity"],
            ),
            mock.patch.object(
                diagnostics,
                "cmb_completion_dependency_identity",
                return_value=identity,
            ),
        ):
            self.assertEqual(migration._context(Path("."), {})[0], identity)
            with mock.patch.object(
                diagnostics,
                "cmb_completion_source_identity",
                return_value={"sha256": "later-provenance"},
            ):
                with self.assertRaisesRegex(ValueError, "preflight is stale"):
                    migration._context(Path("."), {})
                self.assertEqual(
                    migration._context(
                        Path("."), {}, require_current_source=False
                    )[0],
                    identity,
                )
            new["source_identity"]["files"]["unreviewed"] = "changed"
            with self.assertRaisesRegex(ValueError, "source delta"):
                migration._context(Path("."), {})
            del new["source_identity"]["files"]["unreviewed"]
            altered = copy.deepcopy(contract)
            altered["bindings"][case_id]["request"]["ells"].append(4)
            preflight.return_value = (new, altered)
            with self.assertRaisesRegex(ValueError, "frozen binding"):
                migration._context(Path("."), {})

    def test_source_refresh_receipt_binds_unchanged_checkpoint_inputs(self):
        """Only a pinned refresh with unchanged inputs authorizes producers."""

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_bytes = Path(migration.__file__).read_bytes()
            source_hash = hashlib.sha256(source_bytes).hexdigest()
            snapshot_path = "history/scale-retention-source.py"
            snapshot = root / snapshot_path
            snapshot.parent.mkdir(parents=True)
            snapshot.write_bytes(source_bytes)
            unchanged = {
                "physical_inputs": {"hubble": 0.7},
                "declaration_sha256": "declaration",
                "request": {"ells": [2, 3]},
                "numerical_plan": {"depth": 4},
                "reference_artifact": {"sha256": "reference"},
            }
            cases = {"case": {"reference_identity": "reference"}}

            def save_preflight(name, files):
                """Write one source-identity and frozen-contract fixture."""

                source = {
                    "files": files,
                    "sha256": diagnostics._canonical_sha256(files),
                }
                contract = {
                    "source_identity": source,
                    "cases": cases,
                    "bindings": {"case": unchanged},
                }
                contract_entry = evidence_assets.write_json_artifact(
                    root, f"contracts/{name}.json", contract
                )
                return evidence_assets.write_json_artifact(
                    root,
                    f"preflight/{name}.json",
                    {
                        "preflight_ready": True,
                        "case_count": 23,
                        "scientific_acceptance": False,
                        "source_identity": source,
                        "contract_artifact": contract_entry,
                    },
                )

            old_files = {
                migration._SELF: source_hash,
                migration._SOURCE_REFRESH_TEST: "b" * 64,
                "unchanged.py": "a" * 64,
            }
            new_files = {
                migration._SELF: "c" * 64,
                migration._SOURCE_REFRESH_TEST: "d" * 64,
                "unchanged.py": "a" * 64,
            }
            previous_entry = save_preflight("previous", old_files)
            current_entry = save_preflight("current", new_files)
            proof_entry = {
                "path": "migrations/proof.json",
                "sha256": "e" * 64,
            }
            identity = {"physical": "f" * 64, "numerical": "1" * 64}
            proof = {
                "target_preflight": previous_entry,
                "inventory": {"artifacts": {"one": {}}},
            }
            checkpoint = {
                "path": "resume/index.json",
                "sha256": "2" * 64,
                "key_sha256": "3" * 64,
                "chunks": 4,
                "saved_nodes": 5,
                "completed_work": 6,
            }
            verification_entry = evidence_assets.write_json_artifact(
                root,
                "verification.json",
                {
                    "completed": True,
                    "scientific_acceptance": False,
                    "checkpoint": checkpoint,
                },
            )
            changed = sorted(migration._SOURCE_REFRESH_FILES)
            receipt = {
                "schema_version": 1,
                "kind": migration._SOURCE_REFRESH_KIND,
                "previous_migration_proof": proof_entry,
                "previous_preflight": previous_entry,
                "current_preflight": current_entry,
                "previous_verification": verification_entry,
                "dependency_identity": identity,
                "frozen_cases_unchanged": True,
                "scientific_acceptance": False,
                "source_delta": {
                    name: {
                        "before": old_files[name],
                        "after": new_files[name],
                    }
                    for name in changed
                },
                "historical_forward_source_overlay": {
                    "source_path": migration._SELF,
                    "source_sha256": source_hash,
                    "snapshot_path": snapshot_path,
                    "snapshot_sha256": source_hash,
                    "physical_identity": identity["physical"],
                },
                "checkpoint": checkpoint,
                "previous_product_inventory_count": 1,
            }
            receipt_entry = evidence_assets.write_json_artifact(
                root, "receipts/source-refresh.json", receipt
            )
            marker = {
                "proof": proof_entry,
                "source_provenance_refreshes": [receipt_entry],
            }

            self.assertEqual(
                migration._source_refresh_identities(
                    root, marker, proof, identity, {}
                ),
                [
                    verified_migration._preflight(root, current_entry)[0][
                        "source_identity"
                    ]
                ],
            )

            adaptive_snapshot = root / "history/adaptive-source.py"
            adaptive_snapshot.write_bytes(
                b"reviewed historical adaptive source"
            )
            adaptive_hash = hashlib.sha256(
                adaptive_snapshot.read_bytes()
            ).hexdigest()
            anchor_old = {**old_files, migration._ADAPTIVE: adaptive_hash}
            anchor_new = {**new_files, migration._ADAPTIVE: "4" * 64}
            anchor_previous = save_preflight("anchor-previous", anchor_old)
            anchor_current = save_preflight("anchor-current", anchor_new)
            anchor_proof = {**proof, "target_preflight": anchor_previous}
            anchor_receipt = copy.deepcopy(receipt)
            anchor_receipt.update(
                previous_preflight=anchor_previous,
                current_preflight=anchor_current,
            )
            anchor_receipt["source_delta"][migration._ADAPTIVE] = {
                "before": adaptive_hash,
                "after": "4" * 64,
            }
            anchor_receipt["historical_forward_source_overlay"][
                "additional_sources"
            ] = [
                {
                    "source_path": migration._ADAPTIVE,
                    "source_sha256": adaptive_hash,
                    "snapshot_path": "history/adaptive-source.py",
                    "snapshot_sha256": adaptive_hash,
                }
            ]
            validation_entry = evidence_assets.write_json_artifact(
                root,
                "evidence/anchor-differential.json",
                {
                    "kind": "wcdm_anchor_optimization_differential",
                    "previous_source": {
                        "path": "history/adaptive-source.py",
                        "sha256": adaptive_hash,
                    },
                    "current_source_sha256": "4" * 64,
                    "all_diagnostics_equal": True,
                    "scientific_acceptance": False,
                    "selected_states": [str(index) for index in range(64)],
                    "comparisons": [{}, {}, {}, {}],
                },
            )
            anchor_receipt["adaptive_change_validation"] = validation_entry
            anchor_entry = evidence_assets.write_json_artifact(
                root, "receipts/anchor-refresh.json", anchor_receipt
            )
            anchor_marker = {
                "proof": proof_entry,
                "source_provenance_refreshes": [anchor_entry],
            }
            with (
                mock.patch.object(migration, "_NEW_ADAPTIVE", adaptive_hash),
                mock.patch.object(migration, "_ANCHOR_ADAPTIVE", "4" * 64),
                mock.patch.object(
                    migration, "_ANCHOR_VALIDATION", validation_entry
                ),
            ):
                cache = {}
                self.assertEqual(
                    migration._source_refresh_identities(
                        root, anchor_marker, anchor_proof, identity, cache
                    ),
                    [
                        verified_migration._preflight(root, anchor_current)[0][
                            "source_identity"
                        ]
                    ],
                )
                adaptive_snapshot.write_bytes(b"changed historical source")
                with self.assertRaisesRegex(ValueError, "receipt digest"):
                    migration._source_refresh_identities(
                        root, anchor_marker, anchor_proof, identity, cache
                    )
                adaptive_snapshot.write_bytes(
                    b"reviewed historical adaptive source"
                )
                with mock.patch.object(
                    migration, "_ANCHOR_ADAPTIVE", "5" * 64
                ):
                    with self.assertRaisesRegex(
                        ValueError, "anchor source differs"
                    ):
                        migration._source_refresh_identities(
                            root, anchor_marker, anchor_proof, identity, {}
                        )

            source_paths = (
                verified_migration._DURABLE_SOURCE,
                verified_migration._MODE_SOURCE,
                "copernican/lib/likelihoods/cmb/runtime/execution.py",
            )
            storage_old, storage_new = dict(anchor_old), dict(anchor_new)
            intermediate = root / "history/intermediate-writer.py"
            intermediate.write_bytes(b"reviewed intermediate writer")
            intermediate_hash = hashlib.sha256(
                intermediate.read_bytes()
            ).hexdigest()
            source_changes, historical_sources = {}, []
            for index, name in enumerate(source_paths):
                path = root / f"history/storage-{index}.py"
                path.write_bytes(f"historical storage {index}".encode())
                before_hash = hashlib.sha256(path.read_bytes()).hexdigest()
                after_hash = (
                    intermediate_hash if index == 0 else str(index + 6) * 64
                )
                storage_old[name] = before_hash
                storage_new[name] = after_hash
                source_changes[name] = {
                    "before": before_hash,
                    "after": after_hash,
                }
                historical_sources.append(
                    {
                        "source_path": name,
                        "source_sha256": before_hash,
                        "snapshot_path": path.relative_to(root).as_posix(),
                        "snapshot_sha256": before_hash,
                    }
                )
            storage_previous = save_preflight("storage-previous", storage_old)
            storage_current = save_preflight("storage-current", storage_new)
            storage_proof = {**proof, "target_preflight": storage_previous}
            storage_receipt = copy.deepcopy(anchor_receipt)
            storage_receipt.update(
                previous_preflight=storage_previous,
                current_preflight=storage_current,
            )
            storage_receipt["source_delta"].update(source_changes)
            storage_receipt["historical_forward_source_overlay"][
                "additional_sources"
            ].extend(historical_sources)
            writer_validation = evidence_assets.write_json_artifact(
                root,
                "evidence/writer.json",
                {
                    "kind": "production_single_archive_probe",
                    "production_writer_sha256": storage_new[source_paths[0]],
                    "scientific_acceptance": False,
                    "failure": None,
                    "verification": verification_entry,
                    "guard": {"min_free": 13 * 1024**3},
                    "result": {
                        "checkpoint_work": checkpoint["completed_work"],
                        "real_rows": checkpoint["saved_nodes"],
                        "synthetic_tail_rows": 1,
                        "shape": [1, 6, 6],
                        "archive_readback": {
                            "archive_bytes": 100,
                            "verified_arrays": 7,
                            "bitwise_equal_to_verified_mirror": True,
                        },
                    },
                },
            )
            callback_validation = evidence_assets.write_json_artifact(
                root,
                "evidence/callback.json",
                {
                    "kind": (
                        "production_ownership_controlled_real_callback_"
                        "validation"
                    ),
                    "source_sha256": storage_old[source_paths[1]],
                    "prototype_sha256": storage_new[source_paths[1]],
                    "normal_products_equal": True,
                    "callback_semantics_equal": True,
                    "interrupted_sink_equal": True,
                    "scientific_acceptance": False,
                },
            )
            execution_validation = evidence_assets.write_json_artifact(
                root,
                "evidence/execution.json",
                {
                    "kind": "production_ownership_real_execution_validation",
                    "mode_source_sha256": storage_old[source_paths[1]],
                    "mode_prototype_sha256": storage_new[source_paths[1]],
                    "execution_source_sha256": storage_old[source_paths[2]],
                    "execution_prototype_sha256": storage_new[source_paths[2]],
                    "source_regression_tolerance": 2e-5,
                    "maximum_peak_scaled_source_error": 1e-12,
                    "within_run_durable_matches_callbacks": True,
                    "scientific_acceptance": False,
                },
            )
            validations = {
                "writer": writer_validation,
                "callback": callback_validation,
                "execution": execution_validation,
            }
            storage_receipt["storage_change_validation"] = validations
            storage_entry = evidence_assets.write_json_artifact(
                root, "receipts/storage-refresh.json", storage_receipt
            )
            storage_marker = {
                "proof": proof_entry,
                "source_provenance_refreshes": [storage_entry],
            }
            sharing_writer = root / "history/sharing-writer.py"
            sharing_writer.write_bytes(b"reviewed sharing writer")
            sharing_hash = hashlib.sha256(
                sharing_writer.read_bytes()
            ).hexdigest()
            sharing_new = {
                **storage_new,
                migration._SELF: "9" * 64,
                source_paths[0]: sharing_hash,
            }
            sharing_current = save_preflight("sharing-current", sharing_new)
            sharing_before = evidence_assets.write_json_artifact(
                root, "before.json", {"preflight": storage_current}
            )
            sharing_receipt = copy.deepcopy(storage_receipt)
            sharing_receipt.update(
                current_preflight=sharing_current,
                previous_storage_receipt=storage_entry,
                sharing_previous_writer={
                    "source_path": source_paths[0],
                    "source_sha256": intermediate_hash,
                    "snapshot_path": "history/intermediate-writer.py",
                    "snapshot_sha256": intermediate_hash,
                },
            )
            sharing_receipt["source_delta"] = {
                name: {"before": storage_old[name], "after": sharing_new[name]}
                for name in sorted(storage_receipt["source_delta"])
            }
            full = {
                "kind": "production_hardlink_retention_probe",
                "previous_writer_sha256": intermediate_hash,
                "production_writer_sha256": sharing_hash,
                "before": sharing_before,
                "verification": verification_entry,
                "scientific_acceptance": False,
                "failure": None,
                "guard": {"min_free": 13 * 1024**3, "reason": None},
                "result": {
                    "checkpoint_work": checkpoint["completed_work"],
                    "real_rows": checkpoint["saved_nodes"],
                    "synthetic_tail_rows": 1,
                    "shape": [1, 6, 6],
                    "archive_readback": {
                        "archive_bytes": 100,
                        "archive_sha256": "c" * 64,
                        "verified_arrays": 7,
                        "bitwise_equal_to_verified_mirror": True,
                    },
                    "second_archive_readback": {
                        "archive_bytes": 100,
                        "archive_sha256": "c" * 64,
                        "identical_to_verified_archive": True,
                        "independent_paths_same_inode": True,
                    },
                    "owned_copy_bytes": 100,
                    "owned_copy_sampled_rows_bitwise_equal": True,
                },
            }
            execution = {
                "kind": "production_shared_history_real_execution_control",
                "previous_writer_sha256": intermediate_hash,
                "production_writer_sha256": sharing_hash,
                "scientific_acceptance": False,
                "result": {
                    "both_full_readbacks_equal": True,
                    "compression_calls": 1,
                    "different_key_identities": True,
                    "independent_binary_paths_same_inode": True,
                    "separate_manifests": True,
                    "source_regression_tolerance": 2e-5,
                    "maximum_peak_scaled_source_error": 1e-12,
                },
            }
            provenance = {
                "kind": "production_shared_history_real_migration_control",
                "previous_writer_sha256": intermediate_hash,
                "production_writer_sha256": sharing_hash,
                "before": sharing_before,
                "original_checkpoint_and_marker_unchanged": True,
                "scientific_acceptance": False,
                "result": {
                    "actual_migration_proof_and_receipts_validated": True,
                    "both_full_readbacks_equal": True,
                    "compression_calls": 1,
                    "distinct_manifests": True,
                    "forged_producer_rejected_by_both": True,
                    "independent_binary_paths_same_inode": True,
                    "keys": 2,
                    (
                        "second_key_survives_first_index_manifest_and_"
                        "binary_link_removal"
                    ): True,
                    "tampered_binary_rejected_by_both": True,
                },
            }
            sharing_validations = {
                name: evidence_assets.write_json_artifact(
                    root, f"evidence/sharing-{name}.json", report
                )
                for name, report in (
                    ("full", full),
                    ("execution", execution),
                    ("provenance", provenance),
                )
            }
            sharing_receipt["sharing_change_validation"] = sharing_validations
            sharing_entry = evidence_assets.write_json_artifact(
                root, "receipts/sharing-refresh.json", sharing_receipt
            )
            sharing_marker = {
                "proof": proof_entry,
                "source_provenance_refreshes": [storage_entry, sharing_entry],
            }
            origin = evidence_assets.write_json_artifact(
                root,
                "evidence/comparison-origin.json",
                {
                    "preflight": sharing_current,
                    "migration_proof": sharing_entry,
                    "target_checkpoint": {
                        **checkpoint,
                        "readback": {
                            "saved_nodes": checkpoint["saved_nodes"],
                            "stats": {
                                "completed_work": checkpoint["completed_work"]
                            },
                        },
                    },
                },
            )
            first_checkpoint = {
                **checkpoint,
                "sha256": "a" * 64,
                "chunks": checkpoint["chunks"] + 1,
                "saved_nodes": checkpoint["saved_nodes"] + 1,
                "completed_work": checkpoint["completed_work"] + 1,
                "previous_prefix_unchanged": True,
                "production_reader_verified": True,
                "appended_chunk": {
                    "start": checkpoint["saved_nodes"],
                    "stop": checkpoint["saved_nodes"] + 1,
                },
            }
            last_checkpoint = {
                **first_checkpoint,
                "sha256": "b" * 64,
                "chunks": first_checkpoint["chunks"] + 1,
                "saved_nodes": first_checkpoint["saved_nodes"] + 1,
                "completed_work": first_checkpoint["completed_work"] + 1,
                "appended_chunk": {
                    "start": first_checkpoint["saved_nodes"],
                    "stop": first_checkpoint["saved_nodes"] + 1,
                },
            }
            prior_source = verified_migration._preflight(
                root, sharing_current
            )[0]["source_identity"]
            point = {
                "case_id": "model_wcdm.yml:w_minus_09",
                "source_identity": prior_source,
                "dependency_identity": identity,
                "cancelled": True,
                "production_solve_completed": False,
                "numerical_accepted": False,
                "parity_accepted": False,
                "completion_accepted": False,
            }
            first_report = evidence_assets.write_json_artifact(
                root, "cases/first/report.json", point
            )
            last_report = evidence_assets.write_json_artifact(
                root, "cases/last/report.json", point
            )
            history_manifest = evidence_assets.write_json_artifact(
                root,
                "history/real-manifest.json",
                {
                    "binary": {"sha256": "c" * 64},
                    "products": {
                        "items": {
                            "producer": {
                                "kind": "scalar",
                                "value": "cases/first",
                            },
                            "identity": {
                                "kind": "mapping",
                                "items": {
                                    name: {"kind": "scalar", "value": value}
                                    for name, value in identity.items()
                                },
                            },
                        }
                    },
                },
            )
            first_history = {
                "artifact": history_manifest,
                "pointer": "history/pointer.json",
                "pointer_sha256": "d" * 64,
                "arrays": 3508,
                "production_reader_verified": True,
            }
            first_verification = evidence_assets.write_json_artifact(
                root,
                "evidence/comparison-first.json",
                {
                    "completed": True,
                    "scientific_acceptance": False,
                    "before": origin,
                    "source_provenance_receipt": sharing_entry,
                    "checkpoint": first_checkpoint,
                    "point_report": first_report,
                    "history": first_history,
                },
            )
            comparison_before = evidence_assets.write_json_artifact(
                root,
                "evidence/comparison-before.json",
                {
                    "prior_continuity": origin,
                    "continuation_verification": first_verification,
                    "migration_proof": sharing_entry,
                    "preflight": sharing_current,
                    "target_checkpoint": {
                        **first_checkpoint,
                        "readback": {
                            "saved_nodes": first_checkpoint["saved_nodes"],
                            "stats": {
                                "completed_work": first_checkpoint[
                                    "completed_work"
                                ]
                            },
                        },
                    },
                },
            )
            last_history = {
                **first_history,
                "archive_digest_verified": True,
                "verified_read_observed": True,
                "comparison_completed": False,
                "new_archive_published": False,
            }
            comparison_verification = evidence_assets.write_json_artifact(
                root,
                "evidence/comparison-last.json",
                {
                    "completed": True,
                    "scientific_acceptance": False,
                    "before": comparison_before,
                    "checkpoint": last_checkpoint,
                    "point_report": last_report,
                    "history": last_history,
                },
            )
            comparison_validation = evidence_assets.write_json_artifact(
                root,
                "evidence/comparison-probe.json",
                {
                    "kind": "production_streaming_comparison_probe",
                    "verification": first_verification,
                    "baseline": comparison_verification,
                    "previous_writer_sha256": sharing_hash,
                    "production_writer_sha256": "e" * 64,
                    "failure": None,
                    "scientific_acceptance": False,
                    "guard": {"reason": None, "min_free": 13 * 1024**3},
                    "result": {
                        "nodes": 237451,
                        "states": 3507,
                        "arrays": 3508,
                        "original_archive_sha256": "c" * 64,
                        "all_input_arrays_verified": True,
                        "archive_unchanged": True,
                        "pointer_unchanged": True,
                        "old_producer_preserved": True,
                        "matching_history_reused": True,
                        "materialized_fallback": False,
                    },
                },
            )
            comparison_new = {
                **sharing_new,
                migration._SELF: "8" * 64,
                source_paths[0]: "e" * 64,
            }
            comparison_current = save_preflight(
                "comparison-current", comparison_new
            )
            comparison_receipt = copy.deepcopy(sharing_receipt)
            comparison_receipt.update(
                current_preflight=comparison_current,
                previous_verification=comparison_verification,
                checkpoint={
                    name: last_checkpoint[name]
                    for name in (
                        "path",
                        "sha256",
                        "key_sha256",
                        "chunks",
                        "saved_nodes",
                        "completed_work",
                    )
                },
                previous_sharing_receipt=sharing_entry,
                comparison_previous_writer={
                    "source_path": source_paths[0],
                    "source_sha256": sharing_hash,
                    "snapshot_path": "history/sharing-writer.py",
                    "snapshot_sha256": sharing_hash,
                },
                comparison_change_validation=comparison_validation,
            )
            comparison_receipt["source_delta"] = {
                name: {
                    "before": storage_old[name],
                    "after": comparison_new[name],
                }
                for name in sorted(storage_receipt["source_delta"])
            }
            comparison_entry = evidence_assets.write_json_artifact(
                root, "receipts/comparison-refresh.json", comparison_receipt
            )
            comparison_marker = {
                "proof": proof_entry,
                "source_provenance_refreshes": [
                    storage_entry,
                    sharing_entry,
                    comparison_entry,
                ],
            }
            with (
                mock.patch.object(migration, "_NEW_ADAPTIVE", adaptive_hash),
                mock.patch.object(migration, "_ANCHOR_ADAPTIVE", "4" * 64),
                mock.patch.object(
                    migration, "_ANCHOR_VALIDATION", validation_entry
                ),
                mock.patch.object(
                    migration,
                    "_STORAGE_SOURCE_CHANGES",
                    source_changes,
                    create=True,
                ),
                mock.patch.object(
                    migration, "_STORAGE_VALIDATIONS", validations, create=True
                ),
                mock.patch.object(
                    migration, "_SHARING_NEW_WRITER", sharing_hash, create=True
                ),
                mock.patch.object(
                    migration,
                    "_SHARING_PREDECESSOR",
                    storage_entry,
                    create=True,
                ),
                mock.patch.object(
                    migration, "_SHARING_BEFORE", sharing_before, create=True
                ),
                mock.patch.object(
                    migration,
                    "_SHARING_VALIDATIONS",
                    sharing_validations,
                    create=True,
                ),
                mock.patch.object(
                    migration, "_COMPARISON_NEW_WRITER", "e" * 64, create=True
                ),
                mock.patch.object(
                    migration,
                    "_COMPARISON_PREDECESSOR",
                    sharing_entry,
                    create=True,
                ),
                mock.patch.object(
                    migration, "_COMPARISON_ORIGIN", origin, create=True
                ),
                mock.patch.object(
                    migration,
                    "_COMPARISON_BEFORE",
                    comparison_before,
                    create=True,
                ),
                mock.patch.object(
                    migration,
                    "_COMPARISON_FIRST",
                    first_verification,
                    create=True,
                ),
                mock.patch.object(
                    migration,
                    "_COMPARISON_LAST",
                    comparison_verification,
                    create=True,
                ),
                mock.patch.object(
                    migration,
                    "_COMPARISON_VALIDATION",
                    comparison_validation,
                    create=True,
                ),
            ):
                cache = {}
                try:
                    accepted = migration._source_refresh_identities(
                        root, storage_marker, storage_proof, identity, cache
                    )
                except ValueError as error:
                    self.fail(f"Reviewed storage receipt rejected: {error}")
                self.assertEqual(
                    accepted,
                    [
                        verified_migration._preflight(root, storage_current)[
                            0
                        ]["source_identity"]
                    ],
                )
                sharing_cache = {}
                sharing_accepted = migration._source_refresh_identities(
                    root,
                    sharing_marker,
                    storage_proof,
                    identity,
                    sharing_cache,
                )
                self.assertEqual(
                    sharing_accepted[-1],
                    verified_migration._preflight(root, sharing_current)[0][
                        "source_identity"
                    ],
                )
                comparison_cache = {}
                comparison_accepted = migration._source_refresh_identities(
                    root,
                    comparison_marker,
                    storage_proof,
                    identity,
                    comparison_cache,
                )
                self.assertEqual(
                    comparison_accepted[-1],
                    verified_migration._preflight(root, comparison_current)[0][
                        "source_identity"
                    ],
                )
                with self.assertRaisesRegex(ValueError, "predecessor"):
                    migration._source_refresh_identities(
                        root,
                        {
                            **comparison_marker,
                            "source_provenance_refreshes": [
                                storage_entry,
                                comparison_entry,
                            ],
                        },
                        storage_proof,
                        identity,
                        {},
                    )
                sharing_writer.write_bytes(b"tampered sharing writer")
                with self.assertRaisesRegex(ValueError, "receipt digest"):
                    migration._source_refresh_identities(
                        root,
                        comparison_marker,
                        storage_proof,
                        identity,
                        comparison_cache,
                    )
                sharing_writer.write_bytes(b"reviewed sharing writer")
                bad_comparison = evidence_assets.read_json_artifact(
                    root, comparison_validation
                )
                bad_comparison["result"]["all_input_arrays_verified"] = False
                bad_comparison_validation = (
                    evidence_assets.write_json_artifact(
                        root,
                        "evidence/comparison-bad-probe.json",
                        bad_comparison,
                    )
                )
                bad_comparison_receipt = {
                    **comparison_receipt,
                    "comparison_change_validation": bad_comparison_validation,
                }
                bad_comparison_entry = evidence_assets.write_json_artifact(
                    root,
                    "receipts/comparison-bad.json",
                    bad_comparison_receipt,
                )
                with (
                    mock.patch.object(
                        migration,
                        "_COMPARISON_VALIDATION",
                        bad_comparison_validation,
                    ),
                    self.assertRaisesRegex(
                        ValueError, "comparison validation"
                    ),
                ):
                    migration._source_refresh_identities(
                        root,
                        {
                            **comparison_marker,
                            "source_provenance_refreshes": [
                                storage_entry,
                                sharing_entry,
                                bad_comparison_entry,
                            ],
                        },
                        storage_proof,
                        identity,
                        {},
                    )
                forged_checkpoint = copy.deepcopy(comparison_receipt)
                forged_checkpoint["checkpoint"]["completed_work"] += 1
                forged_checkpoint_entry = evidence_assets.write_json_artifact(
                    root, "receipts/comparison-forged.json", forged_checkpoint
                )
                with self.assertRaisesRegex(ValueError, "previous checkpoint"):
                    migration._source_refresh_identities(
                        root,
                        {
                            **comparison_marker,
                            "source_provenance_refreshes": [
                                storage_entry,
                                sharing_entry,
                                forged_checkpoint_entry,
                            ],
                        },
                        storage_proof,
                        identity,
                        {},
                    )
                for entries in (
                    [sharing_entry],
                    [sharing_entry, storage_entry],
                ):
                    with self.assertRaisesRegex(ValueError, "predecessor"):
                        migration._source_refresh_identities(
                            root,
                            {
                                **sharing_marker,
                                "source_provenance_refreshes": entries,
                            },
                            storage_proof,
                            identity,
                            {},
                        )
                intermediate.write_bytes(b"tampered intermediate writer")
                with self.assertRaisesRegex(ValueError, "receipt digest"):
                    migration._source_refresh_identities(
                        root,
                        sharing_marker,
                        storage_proof,
                        identity,
                        sharing_cache,
                    )
                intermediate.write_bytes(b"reviewed intermediate writer")
                bad_provenance = copy.deepcopy(provenance)
                bad_provenance["result"][
                    "forged_producer_rejected_by_both"
                ] = False
                bad_entry = evidence_assets.write_json_artifact(
                    root,
                    "evidence/sharing-bad-provenance.json",
                    bad_provenance,
                )
                bad_validations = {
                    **sharing_validations,
                    "provenance": bad_entry,
                }
                bad_receipt = {
                    **sharing_receipt,
                    "sharing_change_validation": bad_validations,
                }
                bad_receipt_entry = evidence_assets.write_json_artifact(
                    root, "receipts/sharing-bad.json", bad_receipt
                )
                with (
                    mock.patch.object(
                        migration, "_SHARING_VALIDATIONS", bad_validations
                    ),
                    self.assertRaisesRegex(ValueError, "sharing validation"),
                ):
                    migration._source_refresh_identities(
                        root,
                        {
                            **sharing_marker,
                            "source_provenance_refreshes": [
                                storage_entry,
                                bad_receipt_entry,
                            ],
                        },
                        storage_proof,
                        identity,
                        {},
                    )
                callback_path = root / callback_validation["path"]
                callback_bytes = callback_path.read_bytes()
                callback_path.write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "receipt digest"):
                    migration._source_refresh_identities(
                        root, storage_marker, storage_proof, identity, cache
                    )
                callback_path.write_bytes(callback_bytes)
                failed_callback = json.loads(callback_bytes)
                failed_callback["interrupted_sink_equal"] = False
                failed_entry = evidence_assets.write_json_artifact(
                    root, "evidence/failed-callback.json", failed_callback
                )
                failed_validations = {**validations, "callback": failed_entry}
                failed_receipt = {
                    **storage_receipt,
                    "storage_change_validation": failed_validations,
                }
                failed_receipt_entry = evidence_assets.write_json_artifact(
                    root, "receipts/failed-storage.json", failed_receipt
                )
                failed_marker = {
                    "proof": proof_entry,
                    "source_provenance_refreshes": [failed_receipt_entry],
                }
                with (
                    mock.patch.object(
                        migration, "_STORAGE_VALIDATIONS", failed_validations
                    ),
                    self.assertRaisesRegex(ValueError, "storage validation"),
                ):
                    migration._source_refresh_identities(
                        root, failed_marker, storage_proof, identity, {}
                    )
                historical_path = root / historical_sources[0]["snapshot_path"]
                historical_path.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "source overlay"):
                    migration._source_refresh_identities(
                        root, storage_marker, storage_proof, identity, {}
                    )

            receipt["source_delta"][migration._SELF]["after"] = "0" * 64
            forged_entry = evidence_assets.write_json_artifact(
                root, "receipts/forged-refresh.json", receipt
            )
            marker["source_provenance_refreshes"] = [forged_entry]
            with self.assertRaisesRegex(ValueError, "receipt delta"):
                migration._source_refresh_identities(
                    root, marker, proof, identity, {}
                )

    def test_source_manifest_verifies_previous_link(self):
        """An inherited intermediate manifest must match its original."""

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = durable_history.DurableHistories(
                root, verified_migration._OLD_IDENTITY, "cases/original"
            )
            key = ("source", "fixture")
            original.set(key, {"state": numpy.arange(5.0)})
            pointer = json.loads(
                (root / (original._stem(key) + ".index.json")).read_text()
            )
            source = pointer["artifact"]
            producer = evidence_assets.write_json_artifact(
                root, "cases/original/producer.json", {"case_id": "fixture"}
            )
            proof = {
                "inventory": {
                    "artifacts": {
                        source["path"]: {
                            "sha256": source["sha256"],
                            "kind": "history",
                            "key_sha256": pointer["key_sha256"],
                            "producer": "cases/original",
                        }
                    },
                    "producers": {"cases/original": producer},
                }
            }
            original_manifest = evidence_assets.read_json_artifact(
                root, source
            )
            updated = copy.deepcopy(original_manifest)
            updated["products"]["items"]["identity"]["items"]["physical"][
                "value"
            ] = migration._OLD_IDENTITY["physical"]
            annotation = {"proof": migration._OLD_PROOF, "source": source}
            updated["migration"] = annotation
            entry = evidence_assets.write_json_artifact(
                root,
                f"resume/{verified_migration._scope(migration._OLD_IDENTITY)}/"
                "fixture.json",
                updated,
            )
            entry["migration"] = annotation
            result = migration._source_manifest(
                root,
                entry,
                "history",
                pointer["key_sha256"],
                proof,
                {},
                full=True,
            )
            self.assertEqual(result[1], "cases/original")
            self.assertEqual(result[3]["histories"]["state"].shape, (5,))
            forged = copy.deepcopy(updated)
            forged["products"]["items"]["producer"]["value"] = "cases/forged"
            bad_entry = evidence_assets.write_json_artifact(
                root, entry["path"], forged
            )
            bad_entry["migration"] = annotation
            with self.assertRaisesRegex(ValueError, "outside proof"):
                migration._source_manifest(
                    root,
                    bad_entry,
                    "history",
                    pointer["key_sha256"],
                    proof,
                    {},
                    full=False,
                )

    def test_migrate_and_restore_rejects_tampering(self):
        """Multiple chunks and durable products retain exact linked content."""

        old_identity = migration._OLD_IDENTITY
        new_identity = {**old_identity, "physical": "c" * 64}
        old_source = {"sha256": "old"}
        new_source = {"sha256": "new"}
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
        values = numpy.arange(36.0).reshape(1, 6, 6)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = durable_history.DurableHistories(
                root, old_identity, "cases/previous"
            )
            checkpoint = durable_history.RKCheckpoint(
                source, key, interval_seconds=0
            )
            checkpoint.record(values, 2, stats)
            checkpoint.record(values, 5, stats)
            source.set(history_key, {"state": numpy.arange(6.0)})
            source.set_product(product_key, {"spectrum": numpy.arange(4.0)})
            producer = evidence_assets.write_json_artifact(
                root,
                "cases/previous/producer.json",
                {
                    "case_id": verified_migration._CASE,
                    "dependency_identity": old_identity,
                    "source_identity": old_source,
                },
            )
            prior = evidence_assets.write_json_artifact(
                root, "migrations/prior.json", {"inventory": {}}
            )
            index_path = root / (checkpoint.stem + ".rk-index.json")
            index_bytes = index_path.read_bytes()
            index = json.loads(index_bytes)
            pointers = [
                root / (source._stem(history_key) + ".index.json"),
                root / (source._stem(product_key) + ".product-index.json"),
            ]
            inventory = {
                "indexes": {
                    index_path.relative_to(
                        root
                    ).as_posix(): evidence_assets._file_sha256(index_path)
                },
                "pointers": {
                    path.relative_to(
                        root
                    ).as_posix(): evidence_assets._file_sha256(path)
                    for path in pointers
                },
                "artifacts": {},
                "producers": {"cases/previous": producer},
            }
            links = [
                (chunk["artifact"], "rk", index["key_sha256"])
                for chunk in index["chunks"]
            ]
            for path, kind in zip(pointers, ("history", "product")):
                pointer = json.loads(path.read_text())
                links.append(
                    (pointer["artifact"], kind, pointer["key_sha256"])
                )
            for entry, kind, key_sha in links:
                inventory["artifacts"][entry["path"]] = {
                    "entry": entry,
                    "kind": kind,
                    "key_sha256": key_sha,
                    "producer": "cases/previous",
                }
            old = {"source_identity": old_source}
            target = {"source_identity": new_source}
            with (
                mock.patch.object(migration, "_OLD_PROOF", prior),
                mock.patch.object(
                    migration, "_context", return_value=(new_identity, {}, old)
                ),
                mock.patch.object(
                    migration, "_inventory", return_value=inventory
                ),
                mock.patch.object(
                    verified_migration,
                    "_preflight",
                    side_effect=lambda root, entry: (
                        old if entry == migration._OLD_PREFLIGHT else target,
                        {},
                    ),
                ),
            ):
                result = migration.migrate_reviewed_checkpoint(root, {})
                self.assertEqual(result["checkpoint_indexes"], 1)
                self.assertEqual(result["durable_indexes"], 2)
                self.assertEqual(index_path.read_bytes(), index_bytes)
                resumed = durable_history.DurableHistories(
                    root, new_identity, "cases/new"
                )
                restored = numpy.zeros_like(values)
                interval, counters = durable_history.RKCheckpoint(
                    resumed, key
                ).restore(restored)
                self.assertEqual((interval, counters), (5, stats))
                numpy.testing.assert_array_equal(restored, values)
                numpy.testing.assert_array_equal(
                    resumed.get(history_key)["state"], numpy.arange(6.0)
                )
                numpy.testing.assert_array_equal(
                    resumed.get_product(product_key)["spectrum"],
                    numpy.arange(4.0),
                )
                with self.assertRaises(FileExistsError):
                    migration.migrate_reviewed_checkpoint(root, {})
                target_index = root / (
                    durable_history.RKCheckpoint(resumed, key).stem
                    + ".rk-index.json"
                )
                saved_index = json.loads(target_index.read_text())
                record_source = saved_index["chunks"][0]["artifact"][
                    "migration"
                ]["source"]
                self.assertEqual(record_source, index["chunks"][0]["artifact"])
                with self.assertRaisesRegex(ValueError, "scope marker"):
                    migration.verify_migration_scope(
                        root, new_identity, {}, {}, {}, {}
                    )
                missing = copy.deepcopy(saved_index)
                missing["chunks"][0]["artifact"].pop("migration")
                evidence_assets.write_json_artifact(
                    root, target_index.relative_to(root), missing
                )
                with self.assertRaisesRegex(ValueError, "provenance"):
                    durable_history.RKCheckpoint(resumed, key).restore(
                        numpy.zeros_like(values)
                    )
                evidence_assets.write_json_artifact(
                    root, target_index.relative_to(root), saved_index
                )
                marker = root / "resume" / result["scope"] / "migration.json"
                parked = marker.with_suffix(".parked")
                marker.rename(parked)
                with self.assertRaisesRegex(ValueError, "proof kind"):
                    durable_history.RKCheckpoint(
                        durable_history.DurableHistories(
                            root, new_identity, "cases/retry"
                        ),
                        key,
                    ).restore(numpy.zeros_like(values))
                parked.rename(marker)
                producer_path = root / producer["path"]
                producer_bytes = producer_path.read_bytes()
                producer_path.write_bytes(producer_bytes + b" ")
                with self.assertRaisesRegex(ValueError, "digest"):
                    resumed.get(history_key)
                producer_path.write_bytes(producer_bytes)
                proof_path = root / result["proof"]["path"]
                proof_bytes = proof_path.read_bytes()
                proof_path.write_bytes(proof_bytes + b" ")
                with self.assertRaisesRegex(ValueError, "digest"):
                    resumed.get(history_key)
                proof_path.write_bytes(proof_bytes)
                source_manifest = evidence_assets.read_json_artifact(
                    root, index["chunks"][0]["artifact"]
                )
                (root / source_manifest["binary"]["path"]).write_bytes(b"bad")
                with self.assertRaisesRegex(ValueError, "binary digest"):
                    durable_history.RKCheckpoint(resumed, key).restore(
                        numpy.zeros_like(values)
                    )


if __name__ == "__main__":
    unittest.main()
