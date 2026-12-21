"""Verify exact continuation of the pinned continuous BDF solver."""

import gc as garbage_collector
import subprocess  # nosec B404 - fixed local Python test producers.
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy
from scipy.integrate import solve_ivp
from scipy.sparse import csc_matrix

from copernican.lib.likelihoods.cmb import evidence_assets
from copernican.lib.likelihoods.cmb.durable_history import (
    BDFCheckpoint,
    DurableHistories,
    retain_durable_histories,
)
from copernican.lib.likelihoods.cmb.runtime import bdf_checkpoint as bdf
from copernican.lib.likelihoods.cmb.runtime import history_store


class BDFCheckpointTestCase(unittest.TestCase):
    """Check sampled histories, solver state and corruption handling."""

    def test_cold_start_initializes_unused_difference_rows(self):
        """Uninitialized SciPy workspace cannot affect a fresh BDF solve."""

        eta = numpy.linspace(0.0, 1.0, 11)
        initial = numpy.array([1.0])

        def rhs(epoch, values):
            return -values

        def jac(epoch, values):
            return numpy.array([[-1.0]])

        def integrate():
            return bdf.integrate_bdf_checkpointed(
                rhs,
                jac,
                eta,
                initial,
                rtol=1e-6,
                atol=1e-9,
                checkpoint=None,
                rhs_calls=None,
                restore_rhs_calls=None,
                initial_rhs_calls=0,
            )

        bdf.bdf_implementation_identity()
        expected = integrate()
        constructor = bdf.BDF.__init__

        def poison_unused_rows(solver, *args, **kwargs):
            self.assertIsInstance(solver, bdf._InitializedBDF)
            constructor(solver, *args, **kwargs)
            solver.D[2:].view(numpy.uint64)[:] = 0x7FF0000000000001

        with (
            mock.patch.object(bdf.BDF, "__init__", new=poison_unused_rows),
            numpy.errstate(invalid="raise"),
        ):
            actual = integrate()
        numpy.testing.assert_array_equal(actual, expected)

    def test_retained_bdf_history_streams_and_releases_its_mapping(self):
        """A complete sampled solve retains one owned, bounded mapping."""

        eta = numpy.linspace(0.0, 3.0, 401)
        initial = numpy.array([1.0, 0.7])
        matrix = numpy.array([[-0.2, 0.1], [0.0, -2.0]])

        def rhs(epoch, values):
            return matrix @ values + numpy.sin(epoch)

        def jac(epoch, values):
            return matrix

        expected = solve_ivp(
            rhs,
            (eta[0], eta[-1]),
            initial,
            method="BDF",
            jac=jac,
            t_eval=eta,
            rtol=1e-7,
            atol=1e-9,
        )
        self.assertTrue(expected.success)
        streams = []
        sample_sizes = []
        temporary_file = tempfile.TemporaryFile
        dense_output = bdf.BdfDenseOutput._call_impl
        bdf.bdf_implementation_identity()

        def open_stream(*args, **kwargs):
            stream = temporary_file(*args, **kwargs)
            streams.append(stream)
            return stream

        def sample(output, epochs):
            sample_sizes.append(numpy.size(epochs))
            return dense_output(output, epochs)

        @history_store.with_native_history_storage
        def integrate():
            return bdf.integrate_bdf_checkpointed(
                rhs,
                jac,
                eta,
                initial,
                rtol=1e-7,
                atol=1e-9,
                checkpoint=None,
                rhs_calls=lambda: 0,
                restore_rhs_calls=lambda count: None,
                initial_rhs_calls=0,
                retain_native_history=True,
            )

        with (
            mock.patch.object(history_store, "NATIVE_HISTORY_MEMORY_CELLS", 1),
            mock.patch.object(history_store, "TemporaryFile", open_stream),
            mock.patch.object(bdf, "_BDF_DENSE_SAMPLE_CELLS", 6, create=True),
            mock.patch.object(bdf.BdfDenseOutput, "_call_impl", sample),
        ):
            actual = integrate()
        self.assertIsInstance(
            history_store._mapped_history_root(actual), numpy.memmap
        )
        self.assertTrue(streams and not streams[0].closed)
        self.assertTrue(actual.flags.c_contiguous)
        numpy.testing.assert_array_equal(actual, expected.y)
        self.assertTrue(sample_sizes)
        self.assertLessEqual(max(sample_sizes), 3)
        del actual
        garbage_collector.collect()
        self.assertTrue(streams[0].closed)

    def test_retained_bdf_checkpoint_restarts_and_cleans_failed_mapping(self):
        """Retain exact sampled states across a durable interrupted solve."""

        eta = numpy.linspace(0.0, 3.0, 121)
        initial = numpy.array([1.0, 0.7])
        matrix = csc_matrix([[-0.2, 0.1], [0.0, -2.0]])
        calls = [0]

        def rhs(epoch, values):
            calls[0] += 1
            return matrix @ values + numpy.sin(epoch)

        def jac(epoch, values):
            return matrix

        expected = solve_ivp(
            rhs,
            (eta[0], eta[-1]),
            initial,
            method="BDF",
            jac=jac,
            t_eval=eta,
            rtol=1e-7,
            atol=1e-9,
        )
        self.assertTrue(expected.success)
        original_calls = calls[0]
        streams = []
        temporary_file = tempfile.TemporaryFile

        def open_stream(*args, **kwargs):
            stream = temporary_file(*args, **kwargs)
            streams.append(stream)
            return stream

        class Interrupted(BDFCheckpoint):
            def due(self):
                return True

            def record(self, history, evaluated, state):
                if state["order"] >= 3 and evaluated >= 2:
                    super().record(history, evaluated, state)
                    raise RuntimeError("interrupted")

        @history_store.with_native_history_storage
        def integrate(checkpoint):
            return bdf.integrate_bdf_checkpointed(
                rhs,
                jac,
                eta,
                initial,
                rtol=1e-7,
                atol=1e-9,
                checkpoint=checkpoint,
                rhs_calls=lambda: calls[0],
                restore_rhs_calls=lambda value: calls.__setitem__(0, value),
                initial_rhs_calls=0,
                retain_native_history=True,
            )

        identity = {"physical": "a" * 64, "numerical": "b" * 64}
        with (
            tempfile.TemporaryDirectory() as root,
            retain_durable_histories(root, identity, "cases/test") as store,
            mock.patch.object(history_store, "NATIVE_HISTORY_MEMORY_CELLS", 1),
            mock.patch.object(history_store, "TemporaryFile", open_stream),
        ):
            calls[0] = 0
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                integrate(Interrupted(store, ("mode",), interval_seconds=0))
            self.assertTrue(streams[0].closed)
            calls[0] = 0
            checkpoint = BDFCheckpoint(store, ("mode",), interval_seconds=1000)
            with mock.patch.object(
                evidence_assets,
                "read_array_products",
                wraps=evidence_assets.read_array_products,
            ) as read_products:
                resumed = integrate(checkpoint)
            self.assertTrue(
                any(
                    "array_destinations" in call.kwargs
                    for call in read_products.call_args_list
                )
            )
            read_products.reset_mock()
            self.assertIsInstance(
                history_store._mapped_history_root(resumed), numpy.memmap
            )
            self.assertFalse(streams[-1].closed)
            numpy.testing.assert_array_equal(resumed, expected.y)
            self.assertEqual(calls[0], original_calls)
            self.assertGreater(checkpoint.restored_samples, 0)
            del resumed
            garbage_collector.collect()
            self.assertTrue(streams[-1].closed)

    def test_restart_matches_original_at_every_order_and_lu_backend(self):
        """Resume accepted steps at orders one through five without drift."""

        eta = numpy.linspace(0.0, 3.0, 101)
        initial = numpy.array([1.0, 0.7, -0.2])
        matrix = numpy.array(
            [[-0.2, 0.1, 0.0], [0.0, -2.0, 0.2], [0.1, 0.0, -9.0]]
        )
        for sparse in (False, True):
            for order in range(1, 6):
                with self.subTest(sparse=sparse, order=order):
                    calls = [0]

                    def rhs(epoch, values):
                        calls[0] += 1
                        return matrix @ values + numpy.sin(epoch)

                    def jac(epoch, values):
                        return csc_matrix(matrix) if sparse else matrix

                    def restore_calls(count):
                        calls[0] = count

                    original = solve_ivp(
                        rhs,
                        (eta[0], eta[-1]),
                        initial,
                        method="BDF",
                        jac=jac,
                        t_eval=eta,
                        rtol=1e-7,
                        atol=1e-9,
                    )
                    original_calls = calls[0]
                    self.assertTrue(original.success)
                    with tempfile.TemporaryDirectory() as root:
                        identity = {
                            "physical": "a" * 64,
                            "numerical": "b" * 64,
                        }
                        store = DurableHistories(Path(root), identity, "first")

                        class Interrupted(BDFCheckpoint):
                            def due(self):
                                return True

                            def record(self, history, evaluated, state):
                                if state["order"] == order:
                                    super().record(history, evaluated, state)
                                    raise RuntimeError("interrupted")

                        calls[0] = 0
                        with self.assertRaisesRegex(
                            RuntimeError, "interrupted"
                        ):
                            bdf.integrate_bdf_checkpointed(
                                rhs,
                                jac,
                                eta,
                                initial,
                                rtol=1e-7,
                                atol=1e-9,
                                checkpoint=Interrupted(
                                    store, ("mode",), interval_seconds=0
                                ),
                                rhs_calls=lambda: calls[0],
                                restore_rhs_calls=restore_calls,
                                initial_rhs_calls=0,
                            )
                        calls[0] = 0
                        checkpoint = BDFCheckpoint(
                            DurableHistories(Path(root), identity, "resume"),
                            ("mode",),
                            interval_seconds=1000,
                        )
                        resumed = bdf.integrate_bdf_checkpointed(
                            rhs,
                            jac,
                            eta,
                            initial,
                            rtol=1e-7,
                            atol=1e-9,
                            checkpoint=checkpoint,
                            rhs_calls=lambda: calls[0],
                            restore_rhs_calls=restore_calls,
                            initial_rhs_calls=0,
                        )
                        numpy.testing.assert_array_equal(resumed, original.y)
                        self.assertEqual(calls[0], original_calls)
                        self.assertGreater(checkpoint.restored_steps, 0)
                        self.assertGreater(checkpoint.restored_nfev, 0)

    def test_implementation_identity_includes_workspace_initialization(self):
        """A changed BDF workspace initializer changes checkpoint identity."""

        original_initializer = bdf._InitializedBDF.__init__
        bdf.bdf_implementation_identity.cache_clear()
        original_identity = bdf.bdf_implementation_identity()

        def alternate_initializer(solver, *args, **kwargs):
            return original_initializer(solver, *args, **kwargs)

        try:
            with mock.patch.object(
                bdf._InitializedBDF, "__init__", new=alternate_initializer
            ):
                bdf.bdf_implementation_identity.cache_clear()
                changed_identity = bdf.bdf_implementation_identity()
        finally:
            bdf.bdf_implementation_identity.cache_clear()
        self.assertNotEqual(changed_identity, original_identity)

    def test_matrix_validation_and_factor_identity(self):
        """Reject malformed sparse structures and changed numerical factors."""

        for matrix in (numpy.eye(3), csc_matrix(numpy.eye(3))):
            encoded = bdf._encode_bdf_matrix(matrix)
            decoded = bdf._decode_bdf_matrix(encoded, 3)
            actual = (
                decoded.toarray() if hasattr(decoded, "toarray") else decoded
            )
            numpy.testing.assert_array_equal(actual, numpy.eye(3))
            self.assertTrue(bdf._identical_bdf_product(encoded, encoded))
        sparse = bdf._encode_bdf_matrix(csc_matrix(numpy.eye(3)))
        sparse["indptr"][1] = 5
        with self.assertRaisesRegex(ValueError, "sparse matrix"):
            bdf._decode_bdf_matrix(sparse, 3)
        self.assertFalse(
            bdf._identical_bdf_product(
                {"factor": numpy.array([1.0])}, {"factor": numpy.array([2.0])}
            )
        )
        self.assertEqual(len(bdf.bdf_implementation_identity()), 64)

    def test_traced_lu_requires_identical_reconstructed_factors(self):
        """A numerically different reconstructed factorization is rejected."""

        eta = numpy.linspace(0.0, 3.0, 101)
        initial = numpy.array([1.0, 0.5])
        matrix = csc_matrix([[-1.0, 0.1], [0.0, -4.0]])

        def rhs(epoch, values):
            return matrix @ values + numpy.sin(epoch)

        def jac(epoch, values):
            return matrix

        original_step = bdf.BDF.step

        def observe_step(solver):
            self.assertEqual(solver.lu.__name__, "traced_lu")
            return original_step(solver)

        class Interrupted(BDFCheckpoint):
            def due(self):
                return True

            def record(self, history, evaluated, state):
                if state["factors"] is not None:
                    super().record(history, evaluated, state)
                    raise RuntimeError("interrupted")

        with tempfile.TemporaryDirectory() as root:
            identity = {"physical": "a" * 64, "numerical": "b" * 64}
            store = DurableHistories(Path(root), identity, "first")
            args = (rhs, jac, eta, initial)
            kwargs = {
                "rtol": 1e-7,
                "atol": 1e-9,
                "rhs_calls": lambda: 0,
                "restore_rhs_calls": lambda value: None,
                "initial_rhs_calls": 0,
            }
            with (
                mock.patch.object(bdf.BDF, "step", observe_step),
                self.assertRaisesRegex(RuntimeError, "interrupted"),
            ):
                bdf.integrate_bdf_checkpointed(
                    *args,
                    checkpoint=Interrupted(
                        store, ("mode",), interval_seconds=0
                    ),
                    **kwargs,
                )
            with (
                mock.patch.object(
                    bdf, "_identical_bdf_product", return_value=False
                ),
                self.assertRaisesRegex(ValueError, "LU factors differ"),
            ):
                bdf.integrate_bdf_checkpointed(
                    *args, checkpoint=BDFCheckpoint(store, ("mode",)), **kwargs
                )

    def test_failed_factor_reconstruction_keeps_restart_protected(self):
        """An invalid BDF solver snapshot cannot release the old prefix."""

        eta = numpy.linspace(0.0, 3.0, 101)
        initial = numpy.array([1.0, 0.5])
        matrix = csc_matrix([[-1.0, 0.1], [0.0, -4.0]])

        def rhs(epoch, values):
            return matrix @ values + numpy.sin(epoch)

        def jac(epoch, values):
            return matrix

        class Interrupted(BDFCheckpoint):
            def due(self):
                return True

            def record(self, history, evaluated, state):
                if state["factors"] is not None:
                    super().record(history, evaluated, state)
                    raise RuntimeError("interrupted")

        identity = {"physical": "a" * 64, "numerical": "b" * 64}
        kwargs = {
            "rtol": 1e-7,
            "atol": 1e-9,
            "rhs_calls": lambda: 0,
            "restore_rhs_calls": lambda value: None,
            "initial_rhs_calls": 0,
        }
        with tempfile.TemporaryDirectory() as root:
            with retain_durable_histories(
                root, identity, "first", checkpoint_only=True
            ) as store:
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    bdf.integrate_bdf_checkpointed(
                        rhs,
                        jac,
                        eta,
                        initial,
                        checkpoint=Interrupted(
                            store, ("mode",), interval_seconds=0
                        ),
                        **kwargs,
                    )
            with retain_durable_histories(
                root, identity, "retry", checkpoint_only=True
            ) as store:
                with (
                    mock.patch.object(
                        bdf, "_identical_bdf_product", return_value=False
                    ),
                    self.assertRaisesRegex(ValueError, "LU factors differ"),
                ):
                    bdf.integrate_bdf_checkpointed(
                        rhs,
                        jac,
                        eta,
                        initial,
                        checkpoint=BDFCheckpoint(store, ("mode",)),
                        **kwargs,
                    )
                earlier = BDFCheckpoint(
                    store, ("earlier",), interval_seconds=0
                )
                self.assertFalse(earlier.due())
                self.assertIsNotNone(store.restart_pending)
                self.assertFalse(store.restart_restored)
                self.assertEqual(store.deferred_checkpoint_writes, 1)

    def test_checkpoint_chunks_are_atomic_and_fail_closed(self):
        """Accept a step with no new samples and reject corrupted chunks."""

        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            identity = {"physical": "a" * 64, "numerical": "b" * 64}
            store = DurableHistories(root, identity, "first")
            checkpoint = BDFCheckpoint(store, ("mode",), interval_seconds=0)
            history = numpy.arange(8.0).reshape(2, 4)
            first = {"accepted_steps": 1, "t": 0.1, "evaluated": 1, "nfev": 2}
            second = {"accepted_steps": 2, "t": 0.2, "evaluated": 1, "nfev": 4}
            checkpoint.record(history, 1, first)
            pointer = evidence_assets.contained_path(
                root, checkpoint.stem + ".bdf-index.json"
            )
            old_index = pointer.read_bytes()
            with (
                mock.patch.object(
                    evidence_assets, "write_json_artifact", side_effect=OSError
                ),
                self.assertRaises(OSError),
            ):
                checkpoint.record(history, 1, second)
            self.assertEqual(pointer.read_bytes(), old_index)
            checkpoint.record(history, 1, second)
            restored = BDFCheckpoint(store, ("mode",))
            output = numpy.empty_like(history)
            self.assertEqual(restored.restore(output), second)
            numpy.testing.assert_array_equal(output[:, :1], history[:, :1])
            self.assertEqual(restored.restored_steps, 2)
            self.assertEqual(restored.restored_samples, 1)
            self.assertIsNone(BDFCheckpoint(store, ("other",)).restore(output))
            artifact = restored.entries[-1]["artifact"]
            path = evidence_assets.contained_path(root, artifact["path"])
            path.write_bytes(path.read_bytes() + b"corrupted")
            with self.assertRaises(ValueError):
                restored.restore(output)

    def test_bdf_restart_in_fresh_process(self):
        """A terminated producer continues the same sparse SciPy history."""

        script = """
import os, sys
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import csc_matrix
from copernican.lib.likelihoods.cmb.durable_history import (
    BDFCheckpoint, RKCheckpoint, retain_durable_histories,
)
from copernican.lib.likelihoods.cmb.runtime.bdf_checkpoint import (
    integrate_bdf_checkpointed,
)
from copernican.lib.likelihoods.cmb.runtime import history_store
root, mode, kind = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
eta = np.linspace(0., 3., 101)
initial = np.array([1., 0.5])
matrix = csc_matrix([[-1., 0.1], [0., -4.]])
calls = [0]
def rhs(t, y):
    calls[0] += 1
    return matrix @ y + np.sin(t)
def jac(t, y):
    return matrix
class Stop(BDFCheckpoint):
    def due(self):
        return True
    def record(self, history, evaluated, state):
        if state['order'] >= 4 and state['factors'] is not None:
            super().record(history, evaluated, state)
            os._exit(17)
if mode == 'original':
    result = solve_ivp(rhs, (eta[0], eta[-1]), initial, method='BDF',
                       jac=jac, t_eval=eta, rtol=1e-7, atol=1e-9).y
else:
    with retain_durable_histories(
        root, {'physical':'a'*64, 'numerical':'b'*64}, mode,
        checkpoint_only=True,
    ) as store:
        if mode == 'resume':
            earlier = RKCheckpoint(store, ('earlier',), interval_seconds=0)
            earlier.record(np.zeros((1, 4, 1)), 1, {
                'rk_stage_count': 4, 'total_substep_count': 1,
                'maximum_substeps': 1, 'split_interval_count': 0,
                'split_group_count': 0, 'completed_work': 2})
            assert store.deferred_checkpoint_writes == 1
        checkpoint = (Stop(store, ('mode',), interval_seconds=0)
                      if mode == 'stop' else BDFCheckpoint(store, ('mode',)))
        history_store.NATIVE_HISTORY_MEMORY_CELLS = 1
        @history_store.with_native_history_storage
        def integrate():
            return integrate_bdf_checkpointed(
                rhs, jac, eta, initial, rtol=1e-7, atol=1e-9,
                checkpoint=checkpoint, rhs_calls=lambda: calls[0],
                restore_rhs_calls=lambda n: calls.__setitem__(0,n),
                initial_rhs_calls=0, retain_native_history=(kind == 'mapped'))
        result = integrate()
        assert store.restart_restored
        if kind == 'mapped':
            root_mapping = history_store._mapped_history_root(result)
            assert isinstance(root_mapping, np.memmap)
np.save(root / (mode + '.npy'), result)
(root / (mode + '.count')).write_text(str(calls[0]))
"""
        with tempfile.TemporaryDirectory() as root:
            for kind in ("raw", "mapped"):
                case_root = Path(root) / kind
                case_root.mkdir()
                for mode, expected in (
                    ("stop", 17),
                    ("resume", 0),
                    ("original", 0),
                ):
                    completed = subprocess.run(  # nosec B603 - fixed script.
                        [
                            sys.executable,
                            "-c",
                            script,
                            str(case_root),
                            mode,
                            kind,
                        ],
                        check=False,
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    self.assertEqual(
                        completed.returncode, expected, completed.stderr
                    )
                numpy.testing.assert_array_equal(
                    numpy.load(case_root / "resume.npy"),
                    numpy.load(case_root / "original.npy"),
                )
                self.assertEqual(
                    (case_root / "resume.count").read_text(),
                    (case_root / "original.count").read_text(),
                )


if __name__ == "__main__":
    unittest.main()
