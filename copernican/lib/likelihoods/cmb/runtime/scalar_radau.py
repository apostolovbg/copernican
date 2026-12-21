"""Scalar Radau integration with reproducible complex stage arithmetic.

The step and collocation algorithms below are adapted from SciPy 1.12.0's
``scipy.integrate._ivp.radau``. They retain SciPy's solver controls and replace
only the scalar complex product that otherwise varies with array alignment.

Copyright (c) 2001-2002 Enthought, Inc. 2003-2024, SciPy Developers.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice,
   this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.
3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software
   without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
"""

from __future__ import annotations

import numpy
from scipy.integrate._ivp.common import norm
from scipy.integrate._ivp.radau import (
    MAX_FACTOR,
    MIN_FACTOR,
    MU_COMPLEX,
    MU_REAL,
    NEWTON_MAXITER,
)
from scipy.integrate._ivp.radau import TI as RADAU_INVERSE_TRANSFORM
from scipy.integrate._ivp.radau import TI_COMPLEX, TI_REAL
from scipy.integrate._ivp.radau import C as RADAU_NODES
from scipy.integrate._ivp.radau import E, Radau
from scipy.integrate._ivp.radau import T as RADAU_TRANSFORM
from scipy.integrate._ivp.radau import predict_factor


def _scalar_complex_product(multiplier, real, imaginary):
    """Multiply one complex stage using scalar floating-point operations."""

    product = complex(multiplier) * complex(
        float(real[0]), float(imaginary[0])
    )
    return numpy.asarray([product], dtype=complex)


def _solve_scalar_collocation(
    fun,
    epoch,
    state,
    step,
    initial,
    scale,
    tolerance,
    real_lu,
    complex_lu,
    solve_lu,
):
    """Solve SciPy's Radau collocation with a stable scalar complex product."""

    real_factor = MU_REAL / step
    complex_factor = MU_COMPLEX / step
    transformed = RADAU_INVERSE_TRANSFORM.dot(initial)
    stages = initial
    derivatives = numpy.empty((3, 1))
    offsets = step * RADAU_NODES
    old_norm = None
    update = numpy.empty_like(transformed)
    converged = False
    rate = None
    for iteration in range(NEWTON_MAXITER):
        for index in range(3):
            derivatives[index] = fun(
                epoch + offsets[index], state + stages[index]
            )
        if not numpy.all(numpy.isfinite(derivatives)):
            break
        real_rhs = derivatives.T.dot(TI_REAL) - real_factor * transformed[0]
        complex_rhs = derivatives.T.dot(TI_COMPLEX) - _scalar_complex_product(
            complex_factor, transformed[1], transformed[2]
        )
        real_update = solve_lu(real_lu, real_rhs)
        complex_update = solve_lu(complex_lu, complex_rhs)
        update[0] = real_update
        update[1] = complex_update.real
        update[2] = complex_update.imag
        update_norm = norm(update / scale)
        if old_norm is not None:
            rate = update_norm / old_norm
        if rate is not None and (
            rate >= 1
            or rate ** (NEWTON_MAXITER - iteration) / (1 - rate) * update_norm
            > tolerance
        ):
            break
        transformed += update
        stages = RADAU_TRANSFORM.dot(transformed)
        if update_norm == 0 or (
            rate is not None and rate / (1 - rate) * update_norm < tolerance
        ):
            converged = True
            break
        old_norm = update_norm
    return converged, iteration + 1, stages, rate


class ScalarRadau(Radau):
    """Use SciPy's pinned Radau method for one declared background state."""

    def __init__(self, *args, **kwargs):
        """Reject systems outside the scalar arithmetic contract."""

        super().__init__(*args, **kwargs)
        if self.n != 1:
            raise ValueError("Scalar Radau requires exactly one state")

    def _step_impl(self):
        """Follow SciPy's adaptive step using scalar collocation above."""

        epoch = self.t
        state = self.y
        derivative = self.f
        min_step = 10 * numpy.abs(
            numpy.nextafter(epoch, self.direction * numpy.inf) - epoch
        )
        if self.h_abs > self.max_step:
            h_abs = self.max_step
            h_abs_old = None
            error_norm_old = None
        elif self.h_abs < min_step:
            h_abs = min_step
            h_abs_old = None
            error_norm_old = None
        else:
            h_abs = self.h_abs
            h_abs_old = self.h_abs_old
            error_norm_old = self.error_norm_old

        jacobian = self.J
        real_lu = self.LU_real
        complex_lu = self.LU_complex
        current_jacobian = self.current_jac
        jac = self.jac
        rejected = False
        step_accepted = False
        while not step_accepted:
            if h_abs < min_step:
                return False, self.TOO_SMALL_STEP
            step = h_abs * self.direction
            new_t = epoch + step
            if self.direction * (new_t - self.t_bound) > 0:
                new_t = self.t_bound
            step = new_t - epoch
            h_abs = numpy.abs(step)
            if self.sol is None:
                initial = numpy.zeros((3, state.shape[0]))
            else:
                initial = self.sol(epoch + step * RADAU_NODES).T - state
            scale = self.atol + numpy.abs(state) * self.rtol
            converged = False
            while not converged:
                if real_lu is None or complex_lu is None:
                    real_lu = self.lu(MU_REAL / step * self.I - jacobian)
                    complex_lu = self.lu(MU_COMPLEX / step * self.I - jacobian)
                collocation = _solve_scalar_collocation(
                    self.fun,
                    epoch,
                    state,
                    step,
                    initial,
                    scale,
                    self.newton_tol,
                    real_lu,
                    complex_lu,
                    self.solve_lu,
                )
                converged, iterations, stages, rate = collocation
                if not converged:
                    if current_jacobian:
                        break
                    jacobian = jac(epoch, state, derivative)
                    current_jacobian = True
                    real_lu = None
                    complex_lu = None
            if not converged:
                h_abs *= 0.5
                real_lu = None
                complex_lu = None
                continue
            new_y = state + stages[-1]
            stage_error = stages.T.dot(E) / step
            error = self.solve_lu(real_lu, derivative + stage_error)
            magnitude = numpy.maximum(numpy.abs(state), numpy.abs(new_y))
            scale = self.atol + magnitude * self.rtol
            error_norm = norm(error / scale)
            safety = (
                0.9
                * (2 * NEWTON_MAXITER + 1)
                / (2 * NEWTON_MAXITER + iterations)
            )
            if rejected and error_norm > 1:
                error = self.solve_lu(
                    real_lu, self.fun(epoch, state + error) + stage_error
                )
                error_norm = norm(error / scale)
            if error_norm > 1:
                factor = predict_factor(
                    h_abs, h_abs_old, error_norm, error_norm_old
                )
                h_abs *= max(MIN_FACTOR, safety * factor)
                real_lu = None
                complex_lu = None
                rejected = True
            else:
                step_accepted = True

        recompute_jacobian = jac is not None and iterations > 2 and rate > 1e-3
        factor = predict_factor(h_abs, h_abs_old, error_norm, error_norm_old)
        factor = min(MAX_FACTOR, safety * factor)
        if not recompute_jacobian and factor < 1.2:
            factor = 1
        else:
            real_lu = None
            complex_lu = None
        new_derivative = self.fun(new_t, new_y)
        if recompute_jacobian:
            jacobian = jac(new_t, new_y, new_derivative)
            current_jacobian = True
        elif jac is not None:
            current_jacobian = False

        self.h_abs_old = self.h_abs
        self.error_norm_old = error_norm
        self.h_abs = h_abs * factor
        self.y_old = state
        self.t = new_t
        self.y = new_y
        self.f = new_derivative
        self.Z = stages
        self.LU_real = real_lu
        self.LU_complex = complex_lu
        self.current_jac = current_jacobian
        self.J = jacobian
        self.t_old = epoch
        self.sol = self._compute_dense_output()
        return step_accepted, None
