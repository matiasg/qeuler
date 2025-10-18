"""Minimalist rotation comparison app with stack operations."""

import streamlit as st
import numpy as np
from qeuler.rotation_engine import RotationEngine, RotationStack
from qeuler.ui_components import (
    rotation_input_panel,
    display_all_formats,
    rotation_stack_panel,
    add_to_stack_panel,
    settings_panel,
    preset_buttons
)


def set_page_config():
    """Configure Streamlit page settings."""
    st.set_page_config(
        page_title="Rotation Comparison",
        page_icon="🔄",
        layout="wide",
        initial_sidebar_state="collapsed"
    )


def setup_session_state():
    """Initialize session state variables."""
    if 'current_rotation' not in st.session_state:
        st.session_state.current_rotation = RotationEngine()
        st.session_state.current_rotation.set_from_quaternion(np.array([1.0, 0.0, 0.0, 0.0]))

    if 'rotation_stack' not in st.session_state:
        st.session_state.rotation_stack = RotationStack()

    if 'last_format_changed' not in st.session_state:
        st.session_state.last_format_changed = "quaternion"


def handle_format_change():
    """Track which format was last changed."""
    # This is a simplified approach - in a real app you might want more sophisticated change detection
    pass


def main():
    """Main application."""
    set_page_config()
    setup_session_state()

    # Get current rotation and stack
    engine = st.session_state.current_rotation
    stack = st.session_state.rotation_stack

    # Header
    st.title("🔄 Rotation Comparison")
    st.markdown("Compare and combine different rotation representations")

    # Main layout - all formats visible
    # Input section
    rotation_input_panel(engine)

    st.markdown("---")

    # Display all formats
    display_all_formats(engine, st.session_state.last_format_changed)

    st.markdown("---")

    # Stack operations
    multiply_clicked, invert_clicked = rotation_stack_panel(stack)

    st.markdown("---")

    # Add to stack and presets
    col1, col2 = st.columns([2, 1])

    with col1:
        add_to_stack_panel(stack, engine)

    with col2:
        preset_buttons(engine)

    # Settings
    settings_panel()


if __name__ == "__main__":
    main()