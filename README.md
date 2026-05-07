## Requirements

- Python 3.7+
- OpenCV
- NumPy
- Tkinter (optional — for file dialog and save confirmation popups)

## Installation

```bash
# Create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows

# Install dependencies
pip install opencv-python numpy
# Usage

```bash
# Launch with splash screen (load an image via L key)
python angle_measure.py

# Launch with an image pre-loaded
python angle_measure.py path/to/image.jpg
```

## Controls

| Key | Action |
|-----|--------|
| `A` | Switch to **Angle** mode |
| `X` | Switch to **Crop** mode |
| `P` | Switch to **Perspective** mode |
| `L` | Load image from file |
| `S` | Save annotated image |
| `R` | Reset / clear current selection |
| `U` | Undo last crop or perspective warp |
| `Enter` | Apply crop or perspective warp |
| `Q` / `Esc` | Quit |

### Angle Mode
Click three points in order: **P1** (line end) → **Vertex** → **P2** (line end). The angle at the vertex is displayed on screen and printed to the terminal.

### Crop Mode
Click and drag to draw a selection rectangle, then press **Enter** to apply.

### Perspective Mode
Click four corners in order: **Top-Left → Top-Right → Bottom-Right → Bottom-Left**, then press **Enter** to warp.
