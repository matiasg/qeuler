"""Rotation conversion engine using scipy."""

import numpy as np
from scipy.spatial.transform import Rotation
from typing import Dict, List, Tuple, Union, Optional
from .settings import settings


class RotationEngine:
    """Clean rotation conversion engine using scipy."""

    def __init__(self):
        self._rotation: Optional[Rotation] = None
        self._source_format: str = ""
        self._source_values: Optional[np.ndarray] = None

    def set_from_quaternion(self, q: np.ndarray) -> 'RotationEngine':
        """Set rotation from quaternion [w, x, y, z]."""
        # Convert to scipy format [x, y, z, w]
        q_scipy = np.array([q[1], q[2], q[3], q[0]])
        self._rotation = Rotation.from_quat(q_scipy)
        self._source_format = "quaternion"
        self._source_values = q
        return self

    def set_from_euler_xyz(self, euler: np.ndarray) -> 'RotationEngine':
        """Set rotation from Euler angles XYZ (in radians)."""
        self._rotation = Rotation.from_euler('xyz', euler)
        self._source_format = "euler_xyz"
        self._source_values = euler
        return self

    def set_from_mrp(self, mrp: np.ndarray) -> 'RotationEngine':
        """Set rotation from Modified Rodrigues Parameters."""
        self._rotation = Rotation.from_mrp(mrp)
        self._source_format = "mrp"
        self._source_values = mrp
        return self

    def set_from_so3_matrix(self, matrix: np.ndarray) -> 'RotationEngine':
        """Set rotation from SO(3) rotation matrix."""
        self._rotation = Rotation.from_matrix(matrix)
        self._source_format = "so3_matrix"
        self._source_values = matrix
        return self

    def get_quaternion(self) -> np.ndarray:
        """Get quaternion as [w, x, y, z]."""
        if self._rotation is None:
            return np.array([1.0, 0.0, 0.0, 0.0])
        q_scipy = self._rotation.as_quat()  # [x, y, z, w]
        return np.array([q_scipy[3], q_scipy[0], q_scipy[1], q_scipy[2]])

    def get_euler_xyz(self) -> np.ndarray:
        """Get Euler angles XYZ in radians."""
        if self._rotation is None:
            return np.array([0.0, 0.0, 0.0])
        return self._rotation.as_euler('xyz')

    def get_mrp(self) -> np.ndarray:
        """Get Modified Rodrigues Parameters."""
        if self._rotation is None:
            return np.array([0.0, 0.0, 0.0])
        return self._rotation.as_mrp()

    def get_so3_matrix(self) -> np.ndarray:
        """Get SO(3) rotation matrix."""
        if self._rotation is None:
            return np.eye(3)
        return self._rotation.as_matrix()

    def get_all_representations(self) -> Dict[str, np.ndarray]:
        """Get all rotation representations."""
        return {
            "quaternion": self.get_quaternion(),
            "euler_xyz": self.get_euler_xyz(),
            "mrp": self.get_mrp(),
            "so3_matrix": self.get_so3_matrix()
        }

    def multiply(self, other: 'RotationEngine') -> 'RotationEngine':
        """Multiply this rotation by another (self * other)."""
        if self._rotation is None or other._rotation is None:
            result = RotationEngine()
            result._rotation = self._rotation or other._rotation
            return result

        result = RotationEngine()
        result._rotation = self._rotation * other._rotation
        result._source_format = f"multiplied_{self._source_format}_{other._source_format}"
        result._source_values = None
        return result

    def copy(self) -> 'RotationEngine':
        """Create a deep copy of this rotation engine."""
        result = RotationEngine()
        if self._rotation is not None:
            # Create a new scipy rotation object with the same parameters
            result._rotation = Rotation.from_quat(self._rotation.as_quat())
        result._source_format = self._source_format
        result._source_values = self._source_values.copy() if self._source_values is not None else None
        return result

    def inverse(self) -> 'RotationEngine':
        """Get the inverse of this rotation."""
        if self._rotation is None:
            return RotationEngine()

        result = RotationEngine()
        result._rotation = self._rotation.inv()
        result._source_format = f"inverse_{self._source_format}"
        result._source_values = None
        return result

    def is_valid(self) -> bool:
        """Check if the rotation is valid."""
        return self._rotation is not None

    def format_matrix(self, matrix: np.ndarray) -> str:
        """Format matrix with configured precision."""
        precision = settings.matrix_precision
        fmt_str = f"{{:.{precision}f}}"

        formatted_rows = []
        for row in matrix:
            formatted_row = " ".join(fmt_str.format(x) for x in row)
            formatted_rows.append(f"[{formatted_row}]")

        return "\n".join(formatted_rows)

    def format_euler_display(self, euler: np.ndarray) -> Tuple[np.ndarray, str]:
        """Format Euler angles for display (convert to degrees if needed)."""
        if settings.euler_degrees:
            euler_deg = np.degrees(euler)
            display_values = euler_deg
            unit = "°"
        else:
            display_values = euler
            unit = " rad"

        return display_values, unit

    def validate_quaternion(self, q: np.ndarray) -> Tuple[bool, str]:
        """Validate quaternion input."""
        norm = np.linalg.norm(q)

        if norm < 1e-6:
            return False, "Quaternion norm is too small"

        if settings.auto_normalize_quaternions and abs(norm - 1.0) > 1e-3:
            return True, f"Auto-normalized (norm was {norm:.4f})"

        if abs(norm - 1.0) > 1e-2:
            return False, f"Quaternion not normalized (norm: {norm:.4f})"

        return True, "Valid quaternion"

    def validate_euler(self, euler: np.ndarray) -> Tuple[bool, str]:
        """Validate Euler angles."""
        pitch = euler[1]

        # Check for gimbal lock
        if abs(abs(pitch) - np.pi/2) < 1e-3:
            return True, "⚠️ Near gimbal lock (pitch ≈ ±90°)"

        return True, "Valid Euler angles"

    def validate_mrp(self, mrp: np.ndarray) -> Tuple[bool, str]:
        """Validate MRP input."""
        sigma_squared = np.dot(mrp, mrp)

        if sigma_squared >= 4.0:
            return False, "MRP at singularity (σ² ≥ 4.0)"

        if sigma_squared > 3.5:
            return True, "⚠️ Approaching singularity"

        return True, "Valid MRP"


class RotationStack:
    """Stack of rotations for operations."""

    def __init__(self):
        self.rotations: List[RotationEngine] = []

    def push(self, rotation: RotationEngine) -> int:
        """Add a rotation to the stack."""
        self.rotations.append(rotation)
        return len(self.rotations)

    def pop(self) -> Optional[RotationEngine]:
        """Remove and return the last rotation."""
        if self.rotations:
            return self.rotations.pop()
        return None

    def peek(self) -> Optional[RotationEngine]:
        """Get the last rotation without removing it."""
        if self.rotations:
            return self.rotations[-1]
        return None

    def multiply_all(self) -> Optional[RotationEngine]:
        """Multiply all rotations in the stack."""
        if not self.rotations:
            return None

        if len(self.rotations) == 1:
            return self.rotations[0]

        result = self.rotations[0]
        for rotation in self.rotations[1:]:
            result = result.multiply(rotation)

        return result

    def invert_last(self) -> bool:
        """Invert the last rotation in the stack."""
        if not self.rotations:
            return False

        self.rotations[-1] = self.rotations[-1].inverse()
        return True

    def clear(self):
        """Clear all rotations from the stack."""
        self.rotations.clear()

    def size(self) -> int:
        """Get the number of rotations in the stack."""
        return len(self.rotations)

    def get_stack_info(self) -> List[Dict]:
        """Get information about rotations in the stack."""
        info = []
        for i, rot in enumerate(self.rotations):
            info.append({
                "index": i,
                "format": rot._source_format,
                "valid": rot.is_valid()
            })
        return info