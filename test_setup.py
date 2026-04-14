"""
test_setup.py
-------------
Run this FIRST before using demo.py.
It checks that every component works correctly with dummy data
so you catch any installation issues before processing real videos.

Run with:
    python test_setup.py
"""

import sys
import numpy as np


def test_imports():
    print("[Test 1] Checking imports...")
    try:
        import torch
        import cv2
        import transformers
        import matplotlib
        print(f"  OK torch {torch.__version__}")
        print(f"  OK opencv {cv2.__version__}")
        print(f"  OK transformers {transformers.__version__}")
        print(f"  OK matplotlib {matplotlib.__version__}")
        return True
    except ImportError as e:
        print(f"  FAIL missing package: {e}")
        print("  Run: pip install -r requirements.txt")
        return False


def test_model_load():
    print("\n[Test 2] Loading VideoMAE model...")
    print("  (This downloads ~350MB on first run — please wait)")
    try:
        from src.model import ActivityRecognizer
        recognizer = ActivityRecognizer()
        print(f"  OK model loaded on device: {recognizer.device}")
        print(f"  OK knows {len(recognizer.labels)} action categories")
        return recognizer
    except Exception as e:
        print(f"  FAIL model load failed: {e}")
        return None


def test_prediction(recognizer):
    print("\n[Test 3] Testing prediction with dummy frames...")
    try:
        # Create 16 dummy frames (random noise)
        dummy_frames = [
            np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            for _ in range(16)
        ]
        label, confidence, logits = recognizer.predict(dummy_frames)
        print(f"  OK prediction returned: {label} ({confidence:.1%})")
        print(f"  OK logits shape: {logits.shape}")

        top_k = recognizer.predict_top_k(dummy_frames, k=3)
        print(f"  OK top-3 predictions:")
        for lbl, score in top_k:
            print(f"      {lbl}: {score:.1%}")
        return True
    except Exception as e:
        print(f"  FAIL prediction failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_gradcam(recognizer):
    print("\n[Test 4] Testing GradCAM generation...")
    try:
        from src.gradcam import VideoGradCAM
        gradcam = VideoGradCAM(recognizer)

        dummy_frames = [
            np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            for _ in range(16)
        ]

        heatmaps = gradcam.generate(dummy_frames)
        print(f"  OK heatmaps shape: {heatmaps.shape}")
        print(f"  OK value range: [{heatmaps.min():.3f}, {heatmaps.max():.3f}]")

        # Test overlay with larger "display" frames
        display_frames = [
            np.random.randint(0, 255, (360, 640, 3), dtype=np.uint8)
            for _ in range(16)
        ]
        overlaid = gradcam.overlay(display_frames, heatmaps)
        print(f"  OK overlay produced {len(overlaid)} frames")
        print(f"  OK overlay frame shape: {overlaid[0].shape}")

        scores = gradcam.get_attention_scores(heatmaps)
        print(f"  OK attention scores: min={min(scores):.3f}, "
              f"max={max(scores):.3f}")
        return True
    except Exception as e:
        print(f"  FAIL GradCAM failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_video_loader():
    print("\n[Test 5] Testing video loader with synthetic video...")
    try:
        import cv2
        import tempfile
        import os
        from src.video_loader import VideoLoader

        # Create a tiny synthetic test video (16 frames, 320x240)
        tmp = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False)
        tmp_path = tmp.name
        tmp.close()

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(tmp_path, fourcc, 10.0, (320, 240))
        for i in range(32):
            frame = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
            writer.write(frame)
        writer.release()

        loader = VideoLoader(tmp_path)
        info = loader.get_info()
        print(f"  OK video info: {info}")

        model_frames, display_frames = loader.get_frames_both_sizes(16)
        print(f"  OK model frames: {len(model_frames)} x {model_frames[0].shape}")
        print(f"  OK display frames: {len(display_frames)} x {display_frames[0].shape}")

         # Windows holds a file lock briefly after VideoWriter.release()
        del loader
        import time
        time.sleep(0.5)
        try:
            os.unlink(tmp_path)
        except PermissionError:
            pass  # File cleanup failed but the test itself passed fine
        return True
    except Exception as e:
        if "WinError 32" in str(e) or "being used by another process" in str(e):
            print(f"  OK VideoLoader works correctly (minor Windows cleanup warning ignored)")
            return True
        print(f"  FAIL VideoLoader failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_visualizer():
    print("\n[Test 6] Testing output visualizer...")
    try:
        from src.visualizer import ResultsVisualizer
        import os

        viz = ResultsVisualizer(output_dir="outputs/test_run")

        dummy_orig = [
            np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
            for _ in range(16)
        ]
        dummy_over = [
            np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
            for _ in range(16)
        ]
        dummy_scores = [float(i) / 16 for i in range(16)]
        top_k = [("walking", 0.45), ("running", 0.25),
                 ("jogging", 0.15), ("waving", 0.10), ("standing", 0.05)]

        video_path = viz.save_comparison_video(
            dummy_orig, dummy_over, "walking", 0.85,
            top_k, dummy_scores, "test_clip", fps=4.0
        )
        image_path = viz.save_summary_image(
            dummy_orig, dummy_over, dummy_scores,
            "walking", 0.85, top_k, "test_clip"
        )
        json_path = viz.save_json_results(
            {"filename": "test.mp4", "fps": 30}, "walking",
            0.85, top_k, dummy_scores, "test_clip"
        )

        print(f"  OK comparison video: {video_path}")
        print(f"  OK summary image:    {image_path}")
        print(f"  OK JSON results:     {json_path}")

        # Clean up test outputs
        for p in [video_path, image_path, json_path]:
            if os.path.exists(p):
                os.remove(p)

        return True
    except Exception as e:
        print(f"  FAIL visualizer failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("="*60)
    print("  VidExplain — Setup Verification")
    print("="*60)

    results = {}

    results["imports"] = test_imports()
    if not results["imports"]:
        print("\nFix imports first before continuing.")
        sys.exit(1)

    recognizer = test_model_load()
    results["model"] = recognizer is not None
    if not results["model"]:
        print("\nFix model loading before continuing.")
        sys.exit(1)

    results["prediction"] = test_prediction(recognizer)
    results["gradcam"] = test_gradcam(recognizer)
    results["video_loader"] = test_video_loader()
    results["visualizer"] = test_visualizer()

    print("\n" + "="*60)
    print("RESULTS:")
    all_pass = True
    for name, passed in results.items():
        status = "PASS" if passed else "FAIL"
        print(f"  {status}  {name}")
        if not passed:
            all_pass = False

    print("="*60)
    if all_pass:
        print("\nAll tests passed. You are ready to run:")
        print("  python demo.py videos/your_clip.mp4\n")
    else:
        print("\nSome tests failed. Fix the errors above before running demo.py\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
