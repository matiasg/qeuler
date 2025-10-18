"""Minimalist Streamlit UI components for rotation display."""

import streamlit as st
import numpy as np
from typing import Tuple, Optional
from .rotation_engine import RotationEngine, RotationStack
from .settings import settings


def rotation_input_panel(engine: RotationEngine) -> str:
    """Create input panel with format selection."""
    st.markdown("### 📝 Input Rotation")

    # Format selector and add button
    col1, col2 = st.columns([3, 1])

    format_options = {
        "quaternion": "Quaternion [w, x, y, z]",
        "euler_xyz": "Euler Angles XYZ",
        "mrp": "Modified Rodrigues Parameters",
        "so3_matrix": "SO(3) Rotation Matrix"
    }

    # Get or set the current input format in session state
    if "input_format" not in st.session_state:
        st.session_state.input_format = "quaternion"

    with col1:
        selected_format = st.selectbox(
            "Choose input format:",
            options=list(format_options.keys()),
            format_func=lambda x: format_options[x],
            key="input_format_selector"
        )

    with col2:
        st.markdown("<br>", unsafe_allow_html=True)  # Add spacing to align button
        if st.button("➕ Add to Stack", type="primary", use_container_width=True):
            if engine.is_valid():
                # Create a proper copy of the current engine
                if 'rotation_stack' in st.session_state:
                    stack = st.session_state.rotation_stack

                    # Create new rotation engine and set it from the current values
                    # This ensures we don't have any reference sharing issues
                    new_rotation = RotationEngine()
                    representations = engine.get_all_representations()

                    # Set from the same source format if available
                    if engine._source_format == "quaternion" and engine._source_values is not None:
                        new_rotation.set_from_quaternion(engine._source_values.copy())
                    elif engine._source_format == "euler_xyz" and engine._source_values is not None:
                        new_rotation.set_from_euler_xyz(engine._source_values.copy())
                    elif engine._source_format == "mrp" and engine._source_values is not None:
                        new_rotation.set_from_mrp(engine._source_values.copy())
                    else:
                        # Fallback: set from current quaternion
                        new_rotation.set_from_quaternion(representations["quaternion"].copy())

                    stack.push(new_rotation)
                    st.success(f"Added! Stack size: {stack.size()}")
                    st.rerun()
            else:
                st.error("Current rotation is not valid")

    # Update session state when format changes
    if selected_format != st.session_state.input_format:
        st.session_state.input_format = selected_format
        # Clear stored input values when switching formats
        for key in ["quat_input_values", "euler_input_values", "mrp_input_values", "matrix_input_values"]:
            if key in st.session_state:
                del st.session_state[key]

    # Get current values from engine
    current = engine.get_all_representations()

    # Show input fields for selected format only
    changed = False

    if selected_format == "quaternion":
        st.markdown("**Enter Quaternion [w, x, y, z]**")

        # Use session state to store input values to avoid infinite loops
        if "quat_input_values" not in st.session_state:
            st.session_state.quat_input_values = current["quaternion"].copy()

        q_cols = st.columns(4)
        with q_cols[0]:
            w = st.number_input("w", value=float(st.session_state.quat_input_values[0]),
                               step=0.01, format="%.4f", key="q_w")
        with q_cols[1]:
            x = st.number_input("x", value=float(st.session_state.quat_input_values[1]),
                               step=0.01, format="%.4f", key="q_x")
        with q_cols[2]:
            y = st.number_input("y", value=float(st.session_state.quat_input_values[2]),
                               step=0.01, format="%.4f", key="q_y")
        with q_cols[3]:
            z = st.number_input("z", value=float(st.session_state.quat_input_values[3]),
                               step=0.01, format="%.4f", key="q_z")

        # Check if values changed from stored input values
        new_quat = np.array([w, x, y, z])
        if not np.allclose(new_quat, st.session_state.quat_input_values, atol=1e-6):
            # Update stored input values
            st.session_state.quat_input_values = new_quat.copy()

            # Validate and set in engine
            if settings.show_validation_warnings:
                is_valid, msg = engine.validate_quaternion(new_quat)
                if not is_valid:
                    st.error(msg)
                    return selected_format

            # Set the quaternion in engine
            engine.set_from_quaternion(new_quat)
            changed = True

        # Show validation
        if settings.show_validation_warnings:
            is_valid, msg = engine.validate_quaternion(new_quat)
            if is_valid and "Auto-normalized" in msg:
                st.info(msg)
            elif not is_valid:
                st.error(msg)

    elif selected_format == "euler_xyz":
        st.markdown("**Enter Euler Angles XYZ**")

        # Use session state to store input values to avoid infinite loops
        if "euler_input_values" not in st.session_state:
            euler_display, unit = engine.format_euler_display(current["euler_xyz"])
            st.session_state.euler_input_values = euler_display.copy()
            st.session_state.euler_unit = unit

        euler_display = st.session_state.euler_input_values
        unit = st.session_state.euler_unit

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

        euler_input_display = np.array([roll, pitch, yaw])
        euler_input = np.radians(euler_input_display) if settings.euler_degrees else euler_input_display

        # Check if values changed from stored input values
        if not np.allclose(euler_input_display, st.session_state.euler_input_values, atol=1e-6):
            # Update stored input values
            st.session_state.euler_input_values = euler_input_display.copy()

            # Validate and set in engine
            if settings.show_validation_warnings:
                is_valid, msg = engine.validate_euler(euler_input)
                if not is_valid:
                    st.error(msg)
                    return selected_format

            # Set the Euler angles in engine
            engine.set_from_euler_xyz(euler_input)
            changed = True

        # Show validation
        if settings.show_validation_warnings:
            is_valid, msg = engine.validate_euler(euler_input)
            if "⚠️" in msg:
                st.warning(msg)
            elif not is_valid:
                st.error(msg)

    elif selected_format == "mrp":
        st.markdown("**Enter Modified Rodrigues Parameters**")

        # Use session state to store input values to avoid infinite loops
        if "mrp_input_values" not in st.session_state:
            st.session_state.mrp_input_values = current["mrp"].copy()

        mrp_cols = st.columns(3)
        with mrp_cols[0]:
            mrp_x = st.number_input("x", value=float(st.session_state.mrp_input_values[0]),
                                    step=0.01, format="%.4f", key="m_x")
        with mrp_cols[1]:
            mrp_y = st.number_input("y", value=float(st.session_state.mrp_input_values[1]),
                                    step=0.01, format="%.4f", key="m_y")
        with mrp_cols[2]:
            mrp_z = st.number_input("z", value=float(st.session_state.mrp_input_values[2]),
                                    step=0.01, format="%.4f", key="m_z")

        new_mrp = np.array([mrp_x, mrp_y, mrp_z])

        # Check if values changed from stored input values
        if not np.allclose(new_mrp, st.session_state.mrp_input_values, atol=1e-6):
            # Update stored input values
            st.session_state.mrp_input_values = new_mrp.copy()

            # Validate and set in engine
            if settings.show_validation_warnings:
                is_valid, msg = engine.validate_mrp(new_mrp)
                if not is_valid:
                    st.error(msg)
                    return selected_format

            # Set the MRP in engine
            engine.set_from_mrp(new_mrp)
            changed = True

        # Show MRP validation
        if settings.show_validation_warnings:
            is_valid, msg = engine.validate_mrp(new_mrp)
            if "⚠️" in msg:
                st.warning(msg)
            elif not is_valid:
                st.error(msg)

    elif selected_format == "so3_matrix":
        st.markdown("**Enter SO(3) Rotation Matrix**")

        # Use session state to store input values to avoid infinite loops
        if "matrix_input_values" not in st.session_state:
            st.session_state.matrix_input_values = engine.format_matrix(current["so3_matrix"])

        matrix_input = st.text_area(
            "Enter 3×3 rotation matrix (space-separated, one row per line):",
            value=st.session_state.matrix_input_values,
            height=120,
            key="matrix_input"
        )

        # Check if matrix input changed
        if matrix_input != st.session_state.matrix_input_values:
            # Update stored input values
            st.session_state.matrix_input_values = matrix_input

            try:
                # Parse matrix input
                lines = matrix_input.strip().split('\n')
                if len(lines) == 3:
                    new_matrix = np.array([
                        [float(x) for x in line.split()] for line in lines
                    ])

                    if new_matrix.shape == (3, 3):
                        # Set the matrix in engine
                        engine.set_from_so3_matrix(new_matrix)
                        changed = True
                    else:
                        st.error("Matrix must be 3×3")
                else:
                    st.error("Matrix must have exactly 3 rows")
            except (ValueError, IndexError):
                st.error("Invalid matrix format. Use space-separated numbers.")

    # Trigger rerun if values changed
    if changed:
        st.rerun()

    return selected_format


def display_all_formats(engine: RotationEngine, active_format: str):
    """Display all rotation formats with active one highlighted."""
    st.markdown("### 🔄 All Representations")

    representations = engine.get_all_representations()

    # Create columns for each format
    cols = st.columns(4)

    # Get precision from settings
    precision = settings.matrix_precision
    float_fmt = f"{{:.{precision}f}}"
    int_fmt = f"{{:.{precision}f}}"

    # Quaternion
    with cols[0]:
        if active_format == "quaternion":
            st.success("🎯 Active")
        else:
            st.info("Quaternion")

        q = representations["quaternion"]
        st.write(f"w: {float_fmt.format(q[0])}")
        st.write(f"x: {float_fmt.format(q[1])}")
        st.write(f"y: {float_fmt.format(q[2])}")
        st.write(f"z: {float_fmt.format(q[3])}")
        st.write(f"‖q‖: {float_fmt.format(np.linalg.norm(q))}")

    # Euler Angles
    with cols[1]:
        if active_format == "euler_xyz":
            st.success("🎯 Active")
        else:
            st.info("Euler XYZ")

        euler = representations["euler_xyz"]
        euler_display, unit = engine.format_euler_display(euler)
        st.write(f"Roll: {float_fmt.format(euler_display[0])}{unit}")
        st.write(f"Pitch: {float_fmt.format(euler_display[1])}{unit}")
        st.write(f"Yaw: {float_fmt.format(euler_display[2])}{unit}")

    # MRP
    with cols[2]:
        if active_format == "mrp":
            st.success("🎯 Active")
        else:
            st.info("MRP")

        mrp = representations["mrp"]
        st.write(f"x: {float_fmt.format(mrp[0])}")
        st.write(f"y: {float_fmt.format(mrp[1])}")
        st.write(f"z: {float_fmt.format(mrp[2])}")
        sigma_squared = np.dot(mrp, mrp)
        st.write(f"σ²: {int_fmt.format(sigma_squared)}")

    # SO(3) Matrix
    with cols[3]:
        if active_format == "so3_matrix":
            st.success("🎯 Active")
        else:
            st.info("SO(3) Matrix")

        st.code(engine.format_matrix(representations["so3_matrix"]), language=None)


def rotation_stack_panel(stack: RotationStack, current_engine: RotationEngine) -> bool:
    """Create rotation stack panel with multiply/invert controls."""
    st.markdown("### ⚙️ Rotation Stack")

    if stack.size() > 0:
        st.write(f"Stack contains {stack.size()} rotation(s):")

        # Display stack in reverse order (0th = last added)
        rotations = stack.rotations[::-1]  # Reverse the list
        precision = settings.matrix_precision

        for i, rotation in enumerate(rotations):
            status = "✅" if rotation.is_valid() else "❌"
            if i == 0:
                st.markdown(f"**{status} {i}:** (latest)")
            else:
                st.write(f"{status} {i}:")

            # Show quaternion for each rotation
            q = rotation.get_quaternion()
            float_fmt = f"{{:.{precision}f}}"
            quat_str = f"[{float_fmt.format(q[0])}, {float_fmt.format(q[1])}, {float_fmt.format(q[2])}, {float_fmt.format(q[3])}]"
            st.write(f"  Quaternion: {quat_str}")

        # Operation buttons
        col1, col2, col3, col4 = st.columns(4)

        button_clicked = False

        with col1:
            if st.button("× Multiply", type="primary", disabled=stack.size() < 2):
                if stack.size() >= 2:
                    # Get 0th and 1st rotations (last two added)
                    rot0 = stack.rotations[-1]  # Last (0th in display)
                    rot1 = stack.rotations[-2]  # Second to last (1st in display)

                    # Create result by multiplying rot0 * rot1
                    result = rot0.multiply(rot1)

                    # Replace last two with result
                    stack.rotations.pop()  # Remove last (rot0)
                    stack.rotations.pop()  # Remove second to last (rot1)
                    stack.rotations.append(result)  # Add result as new last

                    # Update current engine to show the result
                    current_engine._rotation = result._rotation
                    current_engine._source_format = result._source_format
                    current_engine._source_values = result._source_values

                    st.success("Multiplied 0th × 1st rotations!")
                    button_clicked = True

        with col2:
            if st.button("↻ Invert Last", disabled=stack.size() < 1):
                # Invert the 0th rotation (last added) manually to avoid in-place modification
                if stack.size() >= 1:
                    last_rotation = stack.rotations[-1]
                    inverted_rotation = last_rotation.inverse()
                    stack.rotations[-1] = inverted_rotation

                    # Update current engine to show the inverted rotation
                    current_engine._rotation = inverted_rotation._rotation
                    current_engine._source_format = inverted_rotation._source_format
                    current_engine._source_values = inverted_rotation._source_values

                    st.success("Inverted 0th rotation!")
                    button_clicked = True

        with col3:
            if st.button("↑ Remove Last", disabled=stack.size() < 1):
                if stack.pop():
                    # Update current engine to show the new 0th rotation (if any)
                    if stack.size() > 0:
                        new_0th = stack.rotations[-1]
                        current_engine._rotation = new_0th._rotation
                        current_engine._source_format = new_0th._source_format
                        current_engine._source_values = new_0th._source_values
                    st.success("Removed 0th rotation!")
                    button_clicked = True

        with col4:
            if st.button("🗑️ Clear All", disabled=stack.size() < 1):
                stack.clear()
                # Don't update current engine when clearing - let user keep their input
                st.success("Cleared stack!")
                button_clicked = True

        # NOTE: Don't automatically update current engine
        # Current rotation should only change when user explicitly operates on stack
        # The stack display will show 0th rotation, but current input remains unchanged

    else:
        st.info("Stack is empty. Add a rotation using the button above.")
        button_clicked = False

    return button_clicked




def settings_panel():
    """Create settings configuration panel."""
    with st.expander("⚙️ Settings"):
        col1, col2 = st.columns(2)

        with col1:
            new_precision = st.number_input(
                "Precision (decimal places)",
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