"""
demo.py
-------
Main entry point for VidExplain.

Run with:
    python demo.py videos/your_clip.mp4
    python demo.py videos/your_clip.mp4 --fps 8
    python demo.py --batch videos/   (process all videos in a folder)

What this script does:
1. Loads your video
2. Extracts 16 evenly-spaced frames
3. Runs VideoMAE to predict the activity
4. Runs GradCAM to generate attention heatmaps
5. Produces 3 output files in outputs/:
   - <clip>_explained.mp4  : side-by-side comparison video
   - <clip>_summary.png    : top-attention frames as a grid image
   - <clip>_results.json   : all prediction data
"""

import sys
import argparse
import time
from pathlib import Path

from src.model import ActivityRecognizer
from src.video_loader import VideoLoader
from src.gradcam import VideoGradCAM
from src.visualizer import ResultsVisualizer


def process_video(video_path: str,
                  recognizer: ActivityRecognizer,
                  gradcam: VideoGradCAM,
                  visualizer: ResultsVisualizer,
                  fps: float = 6.0) -> dict:
    """
    Full pipeline for a single video file.

    Returns a dict with prediction results.
    """
    print(f"\n{'='*60}")
    print(f"Processing: {video_path}")
    print(f"{'='*60}")

    t_start = time.time()

    # ------------------------------------------------------------------ #
    # Step 1: Load the video and extract frames
    # ------------------------------------------------------------------ #
    loader = VideoLoader(video_path)
    video_info = loader.get_info()

    # Get frames at both model size (224x224) and display size (original)
    print("\n[Step 1/4] Extracting frames...")
    model_frames, display_frames = loader.get_frames_both_sizes(num_frames=16)
    print(f"  Extracted 16 frames from {video_info['total_frames']} total")

    # ------------------------------------------------------------------ #
    # Step 2: Predict the activity
    # ------------------------------------------------------------------ #
    print("\n[Step 2/4] Running activity recognition...")
    label, confidence, logits = recognizer.predict(model_frames)
    top_k = recognizer.predict_top_k(logits=logits, k=5)

    print(f"  Prediction : {label}")
    print(f"  Confidence : {confidence:.1%}")
    print(f"  Top 5:")
    for rank, (lbl, score) in enumerate(top_k, 1):
        bar = "█" * int(score * 20)
        print(f"    {rank}. {lbl:<35} {score:.1%}  {bar}")

    # ------------------------------------------------------------------ #
    # Step 3: Generate GradCAM attention heatmaps
    # ------------------------------------------------------------------ #
    print("\n[Step 3/4] Generating GradCAM attention maps...")
    heatmaps = gradcam.generate(model_frames)
    overlaid_frames = gradcam.overlay(display_frames, heatmaps)
    attention_scores = gradcam.get_attention_scores(heatmaps)

    highest_frame = attention_scores.index(max(attention_scores)) + 1
    print(f"  Heatmaps generated for all 16 frames")
    print(f"  Highest attention: frame {highest_frame} "
          f"(score: {max(attention_scores):.3f})")

    # ------------------------------------------------------------------ #
    # Step 4: Save all outputs
    # ------------------------------------------------------------------ #
    print("\n[Step 4/4] Saving outputs...")
    clip_name = Path(video_path).stem

    video_out = visualizer.save_comparison_video(
        display_frames, overlaid_frames,
        label, confidence, top_k, attention_scores,
        clip_name, fps=fps
    )
    image_out = visualizer.save_summary_image(
        display_frames, overlaid_frames,
        attention_scores, label, confidence, top_k,
        clip_name
    )
    json_out = visualizer.save_json_results(
        video_info, label, confidence, top_k, attention_scores,
        clip_name
    )

    elapsed = time.time() - t_start
    print(f"\nDone in {elapsed:.1f}s")
    print(f"  Video  : {video_out}")
    print(f"  Image  : {image_out}")
    print(f"  JSON   : {json_out}")

    return {
        "clip": clip_name,
        "label": label,
        "confidence": confidence,
        "top_k": top_k,
        "outputs": {
            "video": video_out,
            "image": image_out,
            "json": json_out,
        }
    }


def main():
    parser = argparse.ArgumentParser(
        description="VidExplain — Video Activity Recognition with GradCAM Explainability",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python demo.py videos/walking.mp4
  python demo.py videos/running.mp4 --fps 8
  python demo.py --batch videos/
        """
    )
    parser.add_argument(
        "video", nargs="?",
        help="Path to a video file (mp4, avi, mov, etc.)"
    )
    parser.add_argument(
        "--batch", metavar="DIR",
        help="Process all videos in a directory"
    )
    parser.add_argument(
        "--fps", type=float, default=6.0,
        help="Output video frame rate (default: 6.0)"
    )
    parser.add_argument(
        "--output-dir", default="outputs",
        help="Directory to save results (default: outputs/)"
    )
    args = parser.parse_args()

    if not args.video and not args.batch:
        parser.print_help()
        print("\nError: provide a video path or use --batch DIR")
        sys.exit(1)

    # ------------------------------------------------------------------ #
    # Load the model once (shared across all videos in batch mode)
    # ------------------------------------------------------------------ #
    print("\n" + "="*60)
    print("  VidExplain — Activity Recognition with Explainability")
    print("  Built for MoDDL / TU Delft collaboration exploration")
    print("="*60)

    recognizer = ActivityRecognizer()
    gradcam = VideoGradCAM(recognizer)
    visualizer = ResultsVisualizer(output_dir=args.output_dir)

    # ------------------------------------------------------------------ #
    # Collect video files to process
    # ------------------------------------------------------------------ #
    video_files = []

    if args.batch:
        batch_dir = Path(args.batch)
        if not batch_dir.is_dir():
            print(f"Error: {args.batch} is not a directory")
            sys.exit(1)
        extensions = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
        video_files = [
            str(f) for f in batch_dir.iterdir()
            if f.suffix.lower() in extensions
        ]
        if not video_files:
            print(f"No video files found in {args.batch}")
            sys.exit(1)
        print(f"\nFound {len(video_files)} video(s) to process")

    elif args.video:
        video_files = [args.video]

    # ------------------------------------------------------------------ #
    # Process each video
    # ------------------------------------------------------------------ #
    all_results = []
    errors = []

    for video_path in video_files:
        try:
            result = process_video(
                video_path, recognizer, gradcam, visualizer, args.fps
            )
            all_results.append(result)
        except FileNotFoundError as e:
            print(f"\nError: {e}")
            errors.append((video_path, str(e)))
        except Exception as e:
            print(f"\nError processing {video_path}: {e}")
            errors.append((video_path, str(e)))
            import traceback
            traceback.print_exc()

    # ------------------------------------------------------------------ #
    # Final summary
    # ------------------------------------------------------------------ #
    print(f"\n{'='*60}")
    print(f"SUMMARY: {len(all_results)} succeeded, {len(errors)} failed")
    if all_results:
        print("\nResults:")
        for r in all_results:
            print(f"  {r['clip']:<30} → {r['label']} ({r['confidence']:.0%})")
    if errors:
        print("\nErrors:")
        for path, msg in errors:
            print(f"  {path}: {msg}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
