"""The controller of a batch against its formula for one environment at a time."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from test_properties import policies, synthesize

from vision_sls.control import SLSPolicy, measured_step
from vision_sls.interfaces import Plan
from vision_sls.solver.tube import LinearSystem


def one_by_one(policy, measurements, restart):
    """u_t = nominal u_t + sum over s <= t of K_ts (y_s - C x_s), for each environment by itself.

    :param restart: time at which each environment starts again, 0 for never
    """
    plan, (count, N, ny) = policy.plan, measurements.shape
    nu, gain = len(plan.nominal_u), policy.gain
    inputs = np.zeros((count, N, nu))
    for env in range(count):
        for now in range(N):
            first = restart[env] if now >= restart[env] else 0
            t = now - first
            inputs[env, now] = plan.nominal_u[:, t]
            for s in range(t + 1):
                expected = policy.C @ plan.nominal_x[:, measured_step(s)]
                inputs[env, now] += gain[t * nu:(t + 1) * nu, s * ny:(s + 1) * ny] @ (measurements[env, first + s] - expected)
    return inputs


def play(policy, measurements, restart):
    count, N, _ = measurements.shape
    policy.reset(np.arange(count))
    inputs = []
    for now in range(N):
        again = np.flatnonzero((restart == now) & (now > 0))
        if again.size:
            policy.reset(again)
        inputs.append(policy.act({"measurement": measurements[:, now]}))
    return np.stack(inputs, axis=1)


@settings(deadline=None)
@given(policies(), st.data())
def test_a_batch_gets_the_inputs_of_each_environment(case, data):
    """Also if some environments start again, and so are at another time step than the others."""
    policy, measurements = case
    count, N, _ = measurements.shape
    restart = np.array(data.draw(st.lists(st.integers(0, N - 1), min_size=count, max_size=count)))
    expected = one_by_one(policy, measurements, restart)
    size = 1 + np.abs(policy.gain).max() * (1 + np.abs(measurements).max() + np.abs(policy.expected).max())
    np.testing.assert_allclose(play(policy, measurements, restart), expected, rtol=0, atol=1e-13 * size)


def test_an_invalid_measurement_is_an_error():
    system = LinearSystem.stack(*(np.ones((2, 1, 1)) for _ in range(3)), *(np.ones((3, 1, 1)) for _ in range(2)),
                                np.ones((1, 2)), np.ones((1, 1)))
    response = synthesize(system)[1].matrices()
    plan = Plan(np.zeros((1, 3)), np.zeros((1, 2)), *(response[f"Phi_{key}_mat"] for key in ("xx", "ux", "xy", "uy")))
    policy, measurements = SLSPolicy(plan, np.eye(1), 3), np.zeros((3, 1))
    policy.act({"measurement": measurements})
    measurements[1, 0] = float("nan")
    with pytest.raises(ValueError, match="environment 1 at step 1 is not finite"):
        policy.act({"measurement": measurements})
    for wrong in (measurements[:2], measurements[:, :0], measurements[:, 0]):
        with pytest.raises(ValueError, match="must have shape"):
            policy.act({"measurement": wrong})
