# Rotation Comparison Tool (QEuler)

A Streamlit application for comparing different rotation representations: Quaternions, Euler Angles (XYZ), and Modified Rodrigues Parameters (MRP).

## Features

- **Real-time Conversion**: Convert between quaternion, Euler angles (XYZ intrinsic), and Modified Rodrigues Parameters
- **Interactive Input**: Edit any rotation format and see instant updates in all other formats
- **Visual Comparison**: Clear display of equivalent representations with highlighting of active format
- **Rotation Matrix**: View the 3x3 rotation matrix for any rotation
- **Validation**: Built-in validation and warnings for singularities and invalid inputs
- **Presets**: Quick access to common rotations (identity, 90° rotations, random)
- **Educational**: Examples and validation information for learning about different representations

## Supported Representations

### Quaternions
- Format: [w, x, y, z]
- Auto-normalization available
- No gimbal lock
- Interpolation friendly

### Euler Angles (XYZ)
- Format: [roll, pitch, yaw] in degrees
- Intrinsic rotation sequence
- Gimbal lock at ±90° pitch
- Intuitive for many applications

### Modified Rodrigues Parameters
- Format: [x, y, z]
- Minimal 3-parameter representation
- Singularity at 360° rotation
- Efficient for small rotations

## Installation

1. Clone or download this repository
2. Install dependencies using pip:

```bash
pip install -e .
```

Or using pip directly:

```bash
pip install streamlit numpy scipy plotly
```

## Usage

Run the application:

```bash
cd src/qeuler
streamlit run main.py
```

Or using Python:

```bash
python -m streamlit run src/qeuler/main.py
```

The application will open in your web browser at `http://localhost:8501`

## Project Structure

```
qeuler/
├── pyproject.toml          # Project dependencies
├── README.md              # This file
└── src/qeuler/
    ├── __init__.py        # Package initialization
    ├── app.py             # Main Streamlit application
    ├── main.py            # Entry point
    ├── rotations.py       # Rotation conversion utilities
    └── ui_components.py   # Streamlit UI components
```

## Mathematical Background

### Quaternion to Euler XYZ
```python
roll = atan2(2(w*x + y*z), 1 - 2(x² + y²))
pitch = asin(2(w*y - z*x))
yaw = atan2(2(w*z + x*y), 1 - 2(y² + z²))
```

### Quaternion to MRP
```python
MRP = [x, y, z] / (1 + w)
```

### MRP to Quaternion
```python
σ² = x² + y² + z²
w = (1 - σ²) / (1 + σ²)
[x, y, z] = 2 * [x, y, z] / (1 + σ²)
```

## Development

### Running Tests

```bash
pip install -e .[dev]
pytest
```

### Code Formatting

```bash
black src/qeuler/
```

### Linting

```bash
flake8 src/qeuler/
```

## License

MIT License - see LICENSE file for details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## Acknowledgments

- Built with [Streamlit](https://streamlit.io/)
- Mathematical operations using [NumPy](https://numpy.org/) and [SciPy](https://scipy.org/)
- Rotation conversions based on standard aerospace engineering conventions