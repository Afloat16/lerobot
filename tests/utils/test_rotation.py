#!/usr/bin/env python
# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy as np
import pytest

from lerobot.utils.rotation import Rotation


def test_zero_quaternion_rejected():
    with pytest.raises(ValueError, match="non-zero"):
        Rotation(np.zeros(4))


def test_non_finite_quaternion_rejected():
    with pytest.raises(ValueError, match="non-zero|finite"):
        Rotation(np.array([np.nan, 0.0, 0.0, 1.0]))


def test_wrong_shape_rejected():
    with pytest.raises(ValueError, match="shape"):
        Rotation(np.array([1.0, 0.0, 0.0]))


def test_identity_roundtrip():
    r = Rotation.from_rotvec(np.zeros(3))
    assert np.allclose(r.as_rotvec(), 0.0)
    assert np.allclose(r.as_matrix(), np.eye(3))


def test_rotvec_roundtrip():
    rotvec = np.array([0.1, -0.2, 0.3])
    r = Rotation.from_rotvec(rotvec)
    assert np.allclose(r.as_rotvec(), rotvec, atol=1e-6)


@pytest.mark.parametrize("angle", [1e-12, 1e-9, 3e-8, 1e-6])
def test_small_rotations_preserve_angle_and_axis(angle):
    axis = np.array([1.0, -2.0, 3.0]) / np.sqrt(14.0)
    rotvec = angle * axis
    rotation = Rotation.from_rotvec(rotvec)

    np.testing.assert_allclose(rotation.as_rotvec(), rotvec, rtol=1e-12, atol=1e-24)
    np.testing.assert_allclose(rotation.as_quat()[:3], axis * np.sin(angle / 2), rtol=1e-12, atol=1e-24)
    np.testing.assert_allclose((rotation * rotation).as_rotvec(), 2 * rotvec, rtol=1e-12, atol=1e-24)


def test_batched_conversions_have_scipy_bits():
    """The batched static methods repeat scipy's operations, so the results are bitwise scipy's."""
    scipy_rotation = pytest.importorskip("scipy.spatial.transform").Rotation
    rng = np.random.default_rng(0)
    rpy = rng.uniform(-np.pi, np.pi, size=(256, 3))
    rpy[:4, 1] = [np.pi / 2, -np.pi / 2, 0.0, 1e-9]  # gimbal lock and a tiny angle
    reference = scipy_rotation.from_euler("xyz", rpy)
    np.testing.assert_array_equal(Rotation.euler_xyz_to_quat_xyzw(rpy), reference.as_quat(canonical=False))
    matrices = Rotation.euler_xyz_to_matrix(rpy)
    np.testing.assert_array_equal(matrices, reference.as_matrix())
    np.testing.assert_array_equal(
        Rotation.matrix_to_quat_xyzw(matrices),
        scipy_rotation.from_matrix(matrices).as_quat(canonical=False),
    )
    quats = rng.normal(size=(256, 4))
    np.testing.assert_array_equal(
        Rotation.quat_xyzw_to_matrix(quats), scipy_rotation.from_quat(quats).as_matrix()
    )
    back = Rotation.matrix_to_euler_xyz(matrices[4:])
    np.testing.assert_allclose(Rotation.euler_xyz_to_matrix(back), matrices[4:], atol=1e-12)


@pytest.mark.parametrize("batch_shape", [(), (1,), (8,), (2, 4)])
def test_matrix_to_quat_preserves_branch_choices_and_batch_shape(batch_shape):
    scipy_rotation = pytest.importorskip("scipy.spatial.transform").Rotation
    # Cover all four largest-component branches and ties, including exact half turns.
    quaternions = np.array(
        [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
            [1, 1, 0, 0],
            [0, 1, 1, 0],
            [1, 0, 1, 0],
            [1, 1, 1, 1],
        ],
        dtype=np.float64,
    )
    matrices = scipy_rotation.from_quat(quaternions).as_matrix()
    count = int(np.prod(batch_shape))
    # Use a non-contiguous view to exercise the reshape at the public boundary.
    storage = np.repeat(matrices[:count], 2, axis=0)
    matrices = storage[::2].reshape(*batch_shape, 3, 3)
    expected = scipy_rotation.from_matrix(matrices.reshape(-1, 3, 3)).as_quat(canonical=False)
    actual = Rotation.matrix_to_quat_xyzw(matrices)
    assert actual.shape == (*batch_shape, 4)
    np.testing.assert_array_equal(actual.view(np.uint64), expected.reshape(*batch_shape, 4).view(np.uint64))


def test_matrix_to_quat_preserves_empty_batch():
    assert Rotation.matrix_to_quat_xyzw(np.empty((2, 0, 3, 3))).shape == (2, 0, 4)


def test_droid_training_window_preserves_scipy_pose_bits():
    scipy_rotation = pytest.importorskip("scipy.spatial.transform").Rotation
    from lerobot.policies.praxis.praxis_core.train.data import droid_pose8

    rng = np.random.default_rng(314159)
    cartesian = rng.uniform(-np.pi, np.pi, size=(93, 6))
    gripper = rng.uniform(-0.2, 1.2, size=93)
    matrices = scipy_rotation.from_euler("xyz", cartesian[:, 3:]).as_matrix()
    quaternions = scipy_rotation.from_matrix(matrices).as_quat(canonical=False)[:, [3, 0, 1, 2]]
    expected = np.concatenate(
        [cartesian[:, :3], quaternions, np.clip(gripper, 0, 1)[:, None]], axis=1
    ).astype(np.float32)
    np.testing.assert_array_equal(droid_pose8(cartesian, gripper).view(np.uint32), expected.view(np.uint32))
