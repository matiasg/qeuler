"""Unit tests for rotation engine and stack operations."""

import pytest
import numpy as np
from qeuler.rotation_engine import RotationEngine, RotationStack
from qeuler.settings import settings


class TestRotationEngine:
    """Test cases for RotationEngine class."""

    def test_identity_quaternion(self):
        """Test identity quaternion initialization."""
        engine = RotationEngine()
        engine.set_from_quaternion(np.array([1.0, 0.0, 0.0, 0.0]))

        q = engine.get_quaternion()
        expected = np.array([1.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(q, expected, atol=1e-6)

    def test_90_degree_yaw(self):
        """Test 90 degree yaw rotation."""
        engine = RotationEngine()
        engine.set_from_euler_xyz(np.array([0.0, 0.0, np.pi/2]))

        q = engine.get_quaternion()
        expected = np.array([np.sqrt(2)/2, 0.0, 0.0, np.sqrt(2)/2])
        np.testing.assert_allclose(q, expected, atol=1e-6)

    def test_copy_method(self):
        """Test that copy creates independent rotation."""
        # Create original rotation
        original = RotationEngine()
        original.set_from_euler_xyz(np.array([0.1, 0.2, 0.3]))

        # Create copy
        copy = original.copy()

        # Verify they are the same initially
        np.testing.assert_allclose(
            original.get_quaternion(),
            copy.get_quaternion(),
            atol=1e-6
        )

        # Modify original
        original.set_from_euler_xyz(np.array([1.0, 0.0, 0.0]))

        # Verify copy is unchanged (should still be the original [0.1, 0.2, 0.3] rotation)
        expected_quat = np.array([0.98334744, 0.0342708, 0.10602051, 0.14357218])
        np.testing.assert_allclose(copy.get_quaternion(), expected_quat, atol=1e-6)

    def test_copy_with_different_formats(self):
        """Test copy method with different input formats."""
        # Test quaternion copy
        q_engine = RotationEngine()
        q_engine.set_from_quaternion(np.array([0.707, 0.0, 0.0, 0.707]))
        q_copy = q_engine.copy()
        np.testing.assert_allclose(q_engine.get_quaternion(), q_copy.get_quaternion(), atol=1e-6)

        # Test MRP copy
        mrp_engine = RotationEngine()
        mrp_engine.set_from_mrp(np.array([0.1, 0.2, 0.3]))
        mrp_copy = mrp_engine.copy()
        np.testing.assert_allclose(mrp_engine.get_quaternion(), mrp_copy.get_quaternion(), atol=1e-6)

    def test_multiply(self):
        """Test rotation multiplication."""
        rot1 = RotationEngine()
        rot1.set_from_euler_xyz(np.array([0, 0, np.pi/2]))  # 90° yaw

        rot2 = RotationEngine()
        rot2.set_from_euler_xyz(np.array([np.pi/2, 0, 0]))  # 90° roll

        result = rot1.multiply(rot2)

        # Verify result is different from inputs
        assert not np.allclose(result.get_quaternion(), rot1.get_quaternion(), atol=1e-6)
        assert not np.allclose(result.get_quaternion(), rot2.get_quaternion(), atol=1e-6)

    def test_inverse(self):
        """Test rotation inversion."""
        original = RotationEngine()
        original.set_from_euler_xyz(np.array([0.5, 0.3, 0.7]))

        inverted = original.inverse()
        result = original.multiply(inverted)

        # Should be approximately identity
        q_identity = result.get_quaternion()
        np.testing.assert_allclose(q_identity, np.array([1.0, 0.0, 0.0, 0.0]), atol=1e-6)


class TestRotationStack:
    """Test cases for RotationStack class."""

    def test_stack_push_and_size(self):
        """Test pushing rotations to stack."""
        stack = RotationStack()

        rot1 = RotationEngine()
        rot1.set_from_quaternion(np.array([1.0, 0.0, 0.0, 0.0]))

        assert stack.size() == 0

        stack.push(rot1)
        assert stack.size() == 1

        rot2 = RotationEngine()
        rot2.set_from_euler_xyz(np.array([0, 0, np.pi/2]))
        stack.push(rot2)
        assert stack.size() == 2

    def test_stack_peek(self):
        """Test peeking at stack."""
        stack = RotationStack()

        # Empty stack
        assert stack.peek() is None

        # Add rotations
        rot1 = RotationEngine()
        rot1.set_from_quaternion(np.array([1.0, 0.0, 0.0, 0.0]))
        stack.push(rot1)

        rot2 = RotationEngine()
        rot2.set_from_euler_xyz(np.array([0, 0, np.pi/2]))
        stack.push(rot2)

        # Peek should return last added (rot2)
        peeked = stack.peek()
        np.testing.assert_allclose(peeked.get_quaternion(), rot2.get_quaternion(), atol=1e-6)

    def test_stack_pop(self):
        """Test popping from stack."""
        stack = RotationStack()

        rot1 = RotationEngine()
        rot1.set_from_quaternion(np.array([1.0, 0.0, 0.0, 0.0]))
        stack.push(rot1)

        rot2 = RotationEngine()
        rot2.set_from_euler_xyz(np.array([0, 0, np.pi/2]))
        stack.push(rot2)

        # Pop should return last added
        popped = stack.pop()
        assert popped is not None
        np.testing.assert_allclose(popped.get_quaternion(), rot2.get_quaternion(), atol=1e-6)
        assert stack.size() == 1

    def test_stack_invert_last(self):
        """Test inverting last rotation in stack."""
        stack = RotationStack()

        rot = RotationEngine()
        rot.set_from_euler_xyz(np.array([0.5, 0.0, 0.0]))
        stack.push(rot)

        original_quat = rot.get_quaternion().copy()

        # Invert last
        success = stack.invert_last()
        assert success

        # Check that the rotation was inverted
        inverted = stack.peek()
        result = rot.multiply(inverted)
        q_identity = result.get_quaternion()
        np.testing.assert_allclose(q_identity, np.array([1.0, 0.0, 0.0, 0.0]), atol=1e-6)

    def test_stack_clear(self):
        """Test clearing stack."""
        stack = RotationStack()

        stack.push(RotationEngine())
        stack.push(RotationEngine())
        stack.push(RotationEngine())

        assert stack.size() == 3

        stack.clear()
        assert stack.size() == 0
        assert stack.peek() is None

    def test_stack_multiply_last_two(self):
        """Test multiplying last two rotations in stack (like the UI does)."""
        stack = RotationStack()

        # Add three rotations
        rot1 = RotationEngine()
        rot1.set_from_euler_xyz(np.array([0, 0, np.pi/4]))  # 45° yaw
        stack.push(rot1)

        rot2 = RotationEngine()
        rot2.set_from_euler_xyz(np.array([0, np.pi/4, 0]))  # 45° pitch
        stack.push(rot2)

        rot3 = RotationEngine()
        rot3.set_from_euler_xyz(np.array([np.pi/4, 0, 0]))  # 45° roll
        stack.push(rot3)

        assert stack.size() == 3

        # Simulate UI multiply: rot3 * rot2 (last two)
        rot0 = stack.rotations[-1]  # Last (rot3)
        rot1 = stack.rotations[-2]  # Second to last (rot2)
        result = rot0.multiply(rot1)

        # Replace last two with result
        stack.rotations.pop()  # Remove rot3
        stack.rotations.pop()  # Remove rot2
        stack.rotations.append(result)  # Add result

        assert stack.size() == 2

        # The result should be different from both original rotations
        assert not np.allclose(result.get_quaternion(), rot0.get_quaternion(), atol=1e-6)
        assert not np.allclose(result.get_quaternion(), rot1.get_quaternion(), atol=1e-6)


def run_tests():
    """Run all tests."""
    import sys

    print("🧪 Running unit tests...")

    test_classes = [TestRotationEngine, TestRotationStack]
    passed = 0
    failed = 0

    for test_class in test_classes:
        print(f"\n📋 Running {test_class.__name__}...")

        # Get all test methods
        test_methods = [method for method in dir(test_class) if method.startswith('test_')]

        for method_name in test_methods:
            try:
                # Create test instance
                test_instance = test_class()

                # Run test method
                test_method = getattr(test_instance, method_name)
                test_method()

                print(f"  ✅ {method_name}")
                passed += 1

            except Exception as e:
                print(f"  ❌ {method_name}: {str(e)}")
                failed += 1

    print(f"\n📊 Test Results: {passed} passed, {failed} failed")

    if failed > 0:
        print("❌ Some tests failed!")
        sys.exit(1)
    else:
        print("✅ All tests passed!")
        sys.exit(0)


if __name__ == "__main__":
    run_tests()