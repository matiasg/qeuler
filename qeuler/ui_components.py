"""Minimalist Streamlit UI components for rotation display."""

import streamlit as st
import numpy as np
from typing import Tuple, Optional
from .rotation_engine import RotationEngine, RotationStack
from .settings import settings


def rotation_input_panel(engine: RotationEngine) -> str:
    """Create input panel for all rotation formats."""
    st.markdown("### 📝 Input Rotation")

    # Get current values
    current = engine.get_all_representations()

    # Create columns for different input formats
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Quaternion [w, x, y, z]**")
        q_cols = st.columns(4)
        with q_cols[0]:
            w = st.number_input("w", value=float(current["quaternion"][0]),
                               step=0.01, format="%.4f", key="q_w")
        with q_cols[1]:
            x = st.number_input("x", value=float(current["quaternion"][1]),
                               step=0.01, format="%.4f", key="q_x")
        with q_cols[2]:
            y = st.number_input("y", value=float(current["quaternion"][2]),
                               step=0.01, format="%.4f", key="q_y")
        with q_cols[3]:
            z = st.number_input("z", value=float(current["quaternion"][3]),
                               step=0.01, format="%.4f", key="q_z")

        quat_input = np.array([w, x, y, z])

        # Show validation
        if settings.show_validation_warnings:
            is_valid, msg = engine.validate_quaternion(quat_input)
            if is_valid and "Auto-normalized" in msg:
                st.info(msg)
            elif not is_valid:
                st.error(msg)

        st.markdown("**Euler Angles XYZ**")
        euler_display, unit = engine.format_euler_display(current["euler_xyz"])
        e_cols = st.columns(3)
        with e_cols[0]:
            roll = st.number_input(f"Roll{unit}", value=float(euler_display[0]),
                                  step=1.0 if settings.euler_degrees else 0.01,
                                  format="%.2f" if settings.euler_degrees else "%.4f",
                                  key="e_roll")
        with e_cols[1]:
            pitch = st.number_input(f"Pitch{unit}", value=float(euler_display[1]),
                                   step=1.0 if settings.euler_degrees else 0.01,
                                   format="%.2f" if settings.euler_degrees else "%.4f",
                                   key="e_pitch")
        with e_cols[2]:
            yaw = st.number_input(f"Yaw{unit}", value=float(euler_display[2]),
                                 step=1.0 if settings.euler_degrees else 0.01,
                                 format="%.2f" if settings.euler_degrees else "%.4f",
                                 key="e_yaw")

        euler_input = np.array([roll, pitch, yaw])
        if settings.euler_degrees:
            euler_input = np.radians(euler_input)

    with col2:
        st.markdown("**Modified Rodrigues Parameters**")
        mrp_cols = st.columns(3)
        with mrp_cols[0]:
            mrp_x = st.number_input("x", value=float(current["mrp"][0]),
                                    step=0.01, format="%.4f", key="m_x")
        with mrp_cols[1]:
            mrp_y = st.number_input("y", value=float(current["mrp"][1]),
                                    step=0.01, format="%.4f", key="m_y")
        with mrp_cols[2]:
            mrp_z = st.number_input("z", value=float(current["mrp"][2]),
                                    step=0.01, format="%.4f", key="m_z")

        mrp_input = np.array([mrp_x, mrp_y, mrp_z])

        # Show MRP validation
        if settings.show_validation_warnings:
            is_valid, msg = engine.validate_mrp(mrp_input)
            if "⚠️" in msg:
                st.warning(msg)
            elif not is_valid:
                st.error(msg)

        st.markdown("**SO(3) Matrix**")
        matrix_input = st.text_area(
            "3×3 rotation matrix (space-separated):",
            value=engine.format_matrix(current["so3_matrix"]),
            height=100,
            key="matrix_input"
        )

    # Determine which format was changed (simplified - use last changed)
    if st.session_state.get("last_format_changed") == "quaternion":
        engine.set_from_quaternion(quat_input)
        return "quaternion"
    elif st.session_state.get("last_format_changed") == "euler":
        engine.set_from_euler_xyz(euler_input)
        return "euler_xyz"
    elif st.session_state.get("last_format_changed") == "mrp":
        engine.set_from_mrp(mrp_input)
        return "mrp"
    else:
        # Default to quaternion
        engine.set_from_quaternion(quat_input)
        return "quaternion"


def display_all_formats(engine: RotationEngine, active_format: str):
    """Display all rotation formats with active one highlighted."""
    st.markdown("### 🔄 All Representations")

    representations = engine.get_all_representations()

    # Create columns for each format
    cols = st.columns(4)

    # Quaternion
    with cols[0]:
        container = st.success if active_format == "quaternion" else st.info
        with container():
            st.markdown("**Quaternion**")
            q = representations["quaternion"]
            st.write(f"w: {q[0]:.4f}")
            st.write(f"x: {q[1]:.4f}")
            st.write(f"y: {q[2]:.4f}")
            st.write(f"z: {q[3]:.4f}")
            st.write(f"‖q‖: {np.linalg.norm(q):.4f}")

    # Euler Angles
    with cols[1]:
        container = st.success if active_format == "euler_xyz" else st.info
        with container():
            st.markdown("**Euler XYZ**")
            euler = representations["euler_xyz"]
            euler_display, unit = engine.format_euler_display(euler)
            st.write(f"Roll: {euler_display[0]:.2f}{unit}")
            st.write(f"Pitch: {euler_display[1]:.2f}{unit}")
            st.write(f"Yaw: {euler_display[2]:.2f}{unit}")

    # MRP
    with cols[2]:
        container = st.success if active_format == "mrp" else st.info
        with container():
            st.markdown("**MRP**")
            mrp = representations["mrp"]
            st.write(f"x: {mrp[0]:.4f}")
            st.write(f"y: {mrp[1]:.4f}")
            st.write(f"z: {mrp[2]:.4f}")
            sigma_squared = np.dot(mrp, mrp)
            st.write(f"σ²: {sigma_squared:.4f}")

    # SO(3) Matrix
    with cols[3]:
        container = st.success if active_format == "so3_matrix" else st.info
        with container():
            st.markdown("**SO(3) Matrix**")
            st.code(engine.format_matrix(representations["so3_matrix"]), language=None)


def rotation_stack_panel(stack: RotationStack) -> Tuple[bool, bool]:
    """Create rotation stack panel with multiply/invert controls."""
    st.markdown("### ⚙️ Rotation Stack")

    # Stack info
    stack_info = stack.get_stack_info()

    if stack_info:
        st.write(f"Stack contains {len(stack_info)} rotation(s):")

        # Display stack contents
        for info in stack_info:
            status = "✅" if info["valid"] else "❌"
            st.write(f"{status} {info['index']}: {info['format']}")

        # Operation buttons
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            multiply_clicked = st.button("× Multiply All", type="primary")

        with col2:
            invert_clicked = st.button("↻ Invert Last")

        with col3:
            pop_clicked = st.button("↑ Remove Last")

        with col4:
            clear_clicked = st.button("🗑️ Clear All")

        # Handle button clicks
        if multiply_clicked:
            result = stack.multiply_all()
            if result:
                st.session_state["result_rotation"] = result
                st.success("Multiplied all rotations!")
            else:
                st.error("No rotations to multiply")

        if invert_clicked:
            if stack.invert_last():
                st.success("Inverted last rotation!")
            else:
                st.error("No rotation to invert")

        if pop_clicked:
            if stack.pop():
                st.success("Removed last rotation!")
            else:
                st.error("Stack is empty")

        if clear_clicked:
            stack.clear()
            st.success("Cleared stack!")

    else:
        st.info("Stack is empty. Add a rotation below.")
        multiply_clicked = False
        invert_clicked = False

    return multiply_clicked, invert_clicked


def add_to_stack_panel(stack: RotationStack, engine: RotationEngine):
    """Create panel to add current rotation to stack."""
    st.markdown("### ➕ Add to Stack")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Add Current Rotation", type="secondary"):
            if engine.is_valid():
                # Create a copy of the current engine
                new_rotation = RotationEngine()
                new_rotation._rotation = engine._rotation
                new_rotation._source_format = engine._source_format
                new_rotation._source_values = engine._source_values

                stack.push(new_rotation)
                st.success(f"Added to stack! (Size: {stack.size()})")
                st.rerun()
            else:
                st.error("Current rotation is not valid")

    with col2:
        # Show result if available
        if "result_rotation" in st.session_state:
            st.markdown("**Last Operation Result:**")
            result = st.session_state["result_rotation"]
            if result.is_valid():
                representations = result.get_all_representations()

                # Show a compact version of the result
                q = representations["quaternion"]
                euler = representations["euler_xyz"]
                euler_display, unit = result.format_euler_display(euler)

                st.write(f"Q: [{q[0]:.3f}, {q[1]:.3f}, {q[2]:.3f}, {q[3]:.3f}]")
                st.write(f"E: [{euler_display[0]:.1f}{unit}, {euler_display[1]:.1f}{unit}, {euler_display[2]:.1f}{unit}]")
            else:
                st.error("Invalid result")


def settings_panel():
    """Create settings configuration panel."""
    with st.expander("⚙️ Settings"):
        col1, col2 = st.columns(2)

        with col1:
            new_precision = st.number_input(
                "Matrix precision (decimal places)",
                min_value=0,
                max_value=10,
                value=settings.matrix_precision,
                key="matrix_precision"
            )
            if new_precision != settings.matrix_precision:
                settings.matrix_precision = new_precision
                st.rerun()

            euler_degrees = st.checkbox(
                "Display Euler angles in degrees",
                value=settings.euler_degrees,
                key="euler_degrees"
            )
            if euler_degrees != settings.euler_degrees:
                settings.euler_degrees = euler_degrees
                st.rerun()

        with col2:
            auto_normalize = st.checkbox(
                "Auto-normalize quaternions",
                value=settings.auto_normalize_quaternions,
                key="auto_normalize"
            )
            if auto_normalize != settings.auto_normalize_quaternions:
                settings.auto_normalize_quaternions = auto_normalize
                st.rerun()

            show_warnings = st.checkbox(
                "Show validation warnings",
                value=settings.show_validation_warnings,
                key="show_warnings"
            )
            if show_warnings != settings.show_validation_warnings:
                settings.show_validation_warnings = show_warnings
                st.rerun()


def preset_buttons(engine: RotationEngine):
    """Create preset rotation buttons."""
    st.markdown("### 🎯 Quick Presets")

    cols = st.columns(5)

    presets = [
        ("Identity", lambda: engine.set_from_quaternion(np.array([1.0, 0.0, 0.0, 0.0]))),
        ("90° X", lambda: engine.set_from_euler_xyz(np.array([np.pi/2, 0.0, 0.0]))),
        ("90° Y", lambda: engine.set_from_euler_xyz(np.array([0.0, np.pi/2, 0.0]))),
        ("90° Z", lambda: engine.set_from_euler_xyz(np.array([0.0, 0.0, np.pi/2]))),
        ("Random", lambda: engine.set_from_quaternion(Rotation.random().as_quat()))
    ]

    for i, (name, action) in enumerate(presets):
        with cols[i]:
            if st.button(name):
                if name == "Random":
                    # Random rotation needs special handling
                    from scipy.spatial.transform import Rotation as ScipyRotation
                    q_random = ScipyRotation.random().as_quat()  # [x, y, z, w]
                    engine.set_from_quaternion(np.array([q_random[3], q_random[0], q_random[1], q_random[2]]))
                else:
                    action()
                st.rerun()