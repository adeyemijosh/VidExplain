# VidExplain

Video activity recognition with GradCAM explainability.

VidExplain analyzes a short video clip, predicts the dominant human
activity, and produces visual outputs that show which frames and image
regions influenced the model prediction.

## Overview

The pipeline performs three core tasks:

1. Load and sample 16 frames from the input video.
2. Run a pre-trained VideoMAE action recognition model.
3. Compute GradCAM attention maps and save explainable outputs.

### Input

- Video file: `mp4`, `avi`, `mov`, `mkv`, `webm`

### Output

- `outputs/<clip>_explained.mp4`
- `outputs/<clip>_summary.png`
- `outputs/<clip>_results.json`

## Demo

After running the project on test videos, the following summary images are generated. Each shows the four frames with the highest attention scores from the video, with original frames on top and GradCAM overlays below.

### Run video (jogging, 99.4% confidence)

![Run video summary](outputs/run_summary.png)

### Sit_Posture video (air drumming, 34.9% confidence)

![Sit_Posture video summary](outputs/Sit_Posture_summary.png)

### Vertical_Jump video (squat, 16.8% confidence)

![Vertical_Jump video summary](outputs/Vertical_Jump_summary.png)

### Walk video (jogging, 15.9% confidence)

![Walk video summary](outputs/Walk_summary.png)

These images illustrate how the model focuses on different parts of the video when making predictions.

## How it works

- `demo.py` is the main entry point.
- `src/video_loader.py` extracts 16 evenly spaced frames from the video.
- `src/model.py` loads VideoMAE and predicts the activity label.
- `src/gradcam.py` computes per-frame attention heatmaps.
- `src/visualizer.py` generates the comparison video, summary image,
  and JSON report.

## Installation

1. Create and activate a virtual environment.

```bash
python -m venv venv
venv\Scripts\activate
```

2. Install dependencies.

```bash
pip install -r requirements.txt
```

3. Verify the environment.

```bash
python test_setup.py
```

The first run downloads the VideoMAE weights from Hugging Face.

## Usage

Process a single video:

```bash
python demo.py videos/your_clip.mp4
```

Process all videos in a folder:

```bash
python demo.py --batch videos/
```

Use `--fps` to adjust the output video frame rate:

```bash
python demo.py videos/your_clip.mp4 --fps 8
```

## Output files

### Comparison video

`outputs/<clip>_explained.mp4`

- Left side: original frames.
- Right side: frames with GradCAM attention overlay.
- Bottom area: predicted label, confidence, and top predictions.

### Summary image

`outputs/<clip>_summary.png`

- Shows the four frames with the highest attention scores.
- Top row: original frames.
- Bottom row: GradCAM overlay frames.
- Each selected shot is drawn from the input video and represents a
  moment with high model focus.

### JSON report

`outputs/<clip>_results.json`

- Prediction label and confidence.
- Top-5 class scores.
- Per-frame attention scores.
- Timestamp and video metadata.

## Example shot selection

The summary image is built from the top attention shots selected from the
video. For each clip, it captures:

1. A frame with the strongest model attention.
2. A second key frame showing the most relevant motion.
3. A third frame that reinforces the predicted activity.
4. A fourth frame providing temporal context.

These shots are the frames where the model focuses most strongly when
making its prediction.

## Project structure

```
videxplain/
├── src/
│   ├── __init__.py
│   ├── model.py
│   ├── video_loader.py
│   ├── gradcam.py
│   └── visualizer.py
├── videos/                  # Input videos for analysis
├── outputs/                 # Generated outputs
├── demo.py                  # Main inference script
├── test_setup.py            # Installation verification script
└── requirements.txt         # Python dependencies
```

## Notes

- The model expects exactly 16 sampled frames per clip.
- Frame input is resized to 224×224 for the model.
- GradCAM is computed on the final transformer encoder block.
- The summary image reports the shots selected by the model as the most
  informative parts of the video.

## Running the project

1. Place videos in `videos/`.
2. Run `python demo.py --batch videos/` or a single clip.
3. Review the generated `outputs/` files.

## Verification

Run `python test_setup.py` after installing dependencies. The script
verifies imports, model loading, prediction, GradCAM generation,
video loading, and visualizer output.
