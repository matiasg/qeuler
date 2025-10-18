"""Test the specific UI flow for adding rotations to stack."""

import numpy as np
from qeuler.rotation_engine import RotationEngine, RotationStack
from qeuler.settings import settings


def test_ui_stack_flow():
    """Test the complete UI flow for adding rotations to stack."""
    print("🧪 Testing UI stack flow...")

    # Simulate session state
    current_rotation = RotationEngine()
    current_rotation.set_from_quaternion(np.array([1.0, 0.0, 0.0, 0.0]))
    rotation_stack = RotationStack()

    # Test 1: Add first rotation (45° yaw)
    print("\n📝 Test 1: Adding 45° yaw rotation")
    current_rotation.set_from_euler_xyz(np.array([0, 0, np.pi/4]))
    quat1 = current_rotation.get_quaternion().copy()

    # Add to stack (simulating UI code)
    new_rotation = current_rotation.copy()
    rotation_stack.push(new_rotation)

    print(f"  Current: {quat1}")
    print(f"  Stack[0]: {rotation_stack.rotations[0].get_quaternion()}")
    print(f"  Same object? {id(current_rotation) == id(rotation_stack.rotations[0])}")
    assert rotation_stack.size() == 1

    # Test 2: Change input and add second rotation (30° pitch)
    print("\n📝 Test 2: Adding 30° pitch rotation")
    current_rotation.set_from_euler_xyz(np.array([0, np.pi/6, 0]))
    quat2 = current_rotation.get_quaternion().copy()

    # Add to stack
    new_rotation = current_rotation.copy()
    rotation_stack.push(new_rotation)

    print(f"  Current: {quat2}")
    print(f"  Stack[1]: {rotation_stack.rotations[1].get_quaternion()}")
    print(f"  Stack[0] unchanged: {rotation_stack.rotations[0].get_quaternion()}")
    assert rotation_stack.size() == 2

    # Test 3: Change input and add third rotation (90° roll)
    print("\n📝 Test 3: Adding 90° roll rotation")
    current_rotation.set_from_euler_xyz(np.array([np.pi/2, 0, 0]))
    quat3 = current_rotation.get_quaternion().copy()

    # Add to stack
    new_rotation = current_rotation.copy()
    rotation_stack.push(new_rotation)

    print(f"  Current: {quat3}")
    print(f"  Stack[2]: {rotation_stack.rotations[2].get_quaternion()}")
    print(f"  Stack[1] unchanged: {rotation_stack.rotations[1].get_quaternion()}")
    print(f"  Stack[0] unchanged: {rotation_stack.rotations[0].get_quaternion()}")
    assert rotation_stack.size() == 3

    # Verify all stack entries are different
    stack_quats = [rot.get_quaternion() for rot in rotation_stack.rotations]
    print(f"\n📊 Final stack contents:")
    for i, quat in enumerate(stack_quats):
        print(f"  [{i}]: {quat}")

    # Test 4: Verify no shared references
    print(f"\n🔍 Checking for shared references:")
    ids = [id(rot) for rot in rotation_stack.rotations]
    print(f"  Stack object IDs: {ids}")
    print(f"  Current rotation ID: {id(current_rotation)}")
    print(f"  Current ID in stack? {id(current_rotation) in ids}")

    # All objects should be different
    assert len(set(ids)) == len(ids), "Some stack entries share the same object!"

    # Test 5: Modify current rotation and verify stack unchanged
    print(f"\n📝 Test 5: Modifying current rotation")
    current_rotation.set_from_euler_xyz(np.array([1.0, 1.0, 1.0]))
    new_quat = current_rotation.get_quaternion()

    stack_quats_after = [rot.get_quaternion() for rot in rotation_stack.rotations]
    print(f"  Current changed to: {new_quat}")
    print(f"  Stack unchanged? {np.allclose(stack_quats, stack_quats_after)}")

    assert np.allclose(stack_quats, stack_quats_after), "Stack changed when current rotation was modified!"

    print("\n✅ All UI flow tests passed!")


def test_edge_cases():
    """Test edge cases for stack operations."""
    print("\n🧪 Testing edge cases...")

    # Test with MRP
    print("\n📝 Testing MRP rotations")
    engine = RotationEngine()
    stack = RotationStack()

    engine.set_from_mrp(np.array([0.1, 0.2, 0.3]))
    copy1 = engine.copy()
    stack.push(copy1)

    engine.set_from_mrp(np.array([0.4, 0.5, 0.6]))
    copy2 = engine.copy()
    stack.push(copy2)

    assert stack.size() == 2
    assert not np.allclose(stack.rotations[0].get_quaternion(), stack.rotations[1].get_quaternion())

    # Test with quaternions
    print("\n📝 Testing quaternion rotations")
    engine.set_from_quaternion(np.array([0.707, 0.707, 0, 0]))
    copy3 = engine.copy()
    stack.push(copy3)

    assert stack.size() == 3
    assert not np.allclose(stack.rotations[2].get_quaternion(), stack.rotations[0].get_quaternion())

    print("✅ Edge case tests passed!")


if __name__ == "__main__":
    test_ui_stack_flow()
    test_edge_cases()
    print("\n🎉 All tests passed! Stack operations work correctly.")