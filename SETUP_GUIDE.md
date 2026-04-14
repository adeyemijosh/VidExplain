# VidExplain Setup Guide

This guide is specific to the VidExplain repository. It covers the
project dependencies, verification steps, and usage.

## Prerequisites

- Python 3.10 or higher
- Internet access for the first model download
- A `videos/` folder containing input clips

## Install dependencies

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Verify the environment

Run the verification script:

```bash
python test_setup.py
```

This script checks:
- Python package imports
- VideoMAE model loading
- dummy prediction
- GradCAM generation
- video loading and output creation

The first run downloads the model weights from Hugging Face.

## Run the project

Place input video files in `videos/`.

Process a single video:

```bash
python demo.py videos/your_clip.mp4
```

Process all videos in a directory:

```bash
python demo.py --batch videos/
```

Optional: set the output frame rate with `--fps`.

```bash
python demo.py videos/your_clip.mp4 --fps 8
```

## Output files

After execution, the project saves results under `outputs/`:

- `outputs/<clip>_explained.mp4`
- `outputs/<clip>_summary.png`
- `outputs/<clip>_results.json`

## Notes

- The model expects exactly 16 sampled frames.
- The summary image uses the four highest-attention frames from the clip.
- If a video fails to open, verify the path and format.

## Project structure

```
videxplain/
├── src/
│   ├── __init__.py
│   ├── model.py
│   ├── video_loader.py
│   ├── gradcam.py
│   └── visualizer.py
├── videos/                  # Input videos
├── outputs/                 # Generated outputs
├── demo.py                  # Main inference script
├── test_setup.py            # Verification script
└── requirements.txt         # Dependencies
```
