"""Application settings and configuration."""

import json
import os
from pathlib import Path


class Settings:
    """Application settings manager."""

    def __init__(self):
        self.settings_file = Path("settings.json")
        self.default_settings = {
            "matrix_precision": 3,
            "euler_degrees": True,
            "auto_normalize_quaternions": True,
            "show_validation_warnings": True
        }
        self.settings = self.load_settings()

    def load_settings(self) -> dict:
        """Load settings from file or create default."""
        if self.settings_file.exists():
            try:
                with open(self.settings_file, 'r') as f:
                    loaded_settings = json.load(f)
                # Merge with defaults to ensure all keys exist
                settings = self.default_settings.copy()
                settings.update(loaded_settings)
                return settings
            except (json.JSONDecodeError, IOError):
                return self.default_settings.copy()
        return self.default_settings.copy()

    def save_settings(self):
        """Save current settings to file."""
        try:
            with open(self.settings_file, 'w') as f:
                json.dump(self.settings, f, indent=2)
        except IOError:
            pass  # Silently fail if can't save

    def get(self, key: str, default=None):
        """Get a setting value."""
        return self.settings.get(key, default)

    def set(self, key: str, value):
        """Set a setting value."""
        self.settings[key] = value
        self.save_settings()

    @property
    def matrix_precision(self) -> int:
        """Get matrix precision (number of decimal places)."""
        return self.get("matrix_precision", 3)

    @matrix_precision.setter
    def matrix_precision(self, value: int):
        self.set("matrix_precision", max(0, min(10, value)))  # Clamp between 0-10

    @property
    def euler_degrees(self) -> bool:
        """Whether to display Euler angles in degrees."""
        return self.get("euler_degrees", True)

    @euler_degrees.setter
    def euler_degrees(self, value: bool):
        self.set("euler_degrees", bool(value))

    @property
    def auto_normalize_quaternions(self) -> bool:
        """Whether to auto-normalize quaternions."""
        return self.get("auto_normalize_quaternions", True)

    @auto_normalize_quaternions.setter
    def auto_normalize_quaternions(self, value: bool):
        self.set("auto_normalize_quaternions", bool(value))

    @property
    def show_validation_warnings(self) -> bool:
        """Whether to show validation warnings."""
        return self.get("show_validation_warnings", True)

    @show_validation_warnings.setter
    def show_validation_warnings(self, value: bool):
        self.set("show_validation_warnings", bool(value))


# Global settings instance
settings = Settings()