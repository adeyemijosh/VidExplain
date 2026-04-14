"""
visualizer.py
-------------
Handles all output generation:

1. Side-by-side comparison video (original | attention overlay)
2. Summary image showing the top-attention frames as a grid
3. JSON results file with all prediction data

This is what you will screenshot and put in your README/email.
"""

import cv2
import numpy as np
import json
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from datetime import datetime


class ResultsVisualizer:
    """
    Generates all output artifacts from a VidExplain run.

    Usage:
        viz = ResultsVisualizer(output_dir="outputs")
        viz.save_comparison_video(original, overlaid, label, confidence, "clip_name")
        viz.save_summary_image(original, overlaid, scores, label, confidence, "clip_name")
        viz.save_json_results(info, label, confidence, top_k, scores, "clip_name")
    """

    # Color scheme for the output video
    COLORS = {
        "background": (20, 20, 20),
        "text_primary": (240, 240, 240),
        "text_label": (100, 230, 100),
        "text_secondary": (180, 180, 180),
        "divider": (80, 80, 80),
        "highlight": (255, 200, 50),
    }

    def __init__(self, output_dir: str = "outputs"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        print(f"[Visualizer] Output directory: {self.output_dir.resolve()}")

    def save_comparison_video(self,
                               original_frames: list,
                               overlaid_frames: list,
                               label: str,
                               confidence: float,
                               top_k: list,
                               attention_scores: list,
                               clip_name: str,
                               fps: float = 6.0) -> str:
        """
        Save a side-by-side comparison video.

        Left panel  : original video frames
        Right panel : frames with GradCAM attention heatmap overlay
        Bottom bar  : prediction label, confidence, top-k results

        Args:
            original_frames  : list of original numpy frames (H, W, 3)
            overlaid_frames  : list of frames with heatmap (H, W, 3)
            label            : predicted action label
            confidence       : confidence score 0.0-1.0
            top_k            : list of (label, score) for top 5 predictions
            attention_scores : per-frame attention intensity scores
            clip_name        : base name for the output file
            fps              : output video frame rate

        Returns:
            path to saved video file
        """
        if not original_frames or not overlaid_frames:
            raise ValueError("No frames to save.")

        h, w = original_frames[0].shape[:2]

        # Layout dimensions
        panel_w = w
        panel_h = h
        gap = 12
        info_bar_h = 120
        header_h = 40
        total_w = panel_w * 2 + gap * 3
        total_h = header_h + panel_h + info_bar_h + gap * 2

        output_path = str(self.output_dir / f"{clip_name}_explained.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps,
                                 (total_w, total_h))

        if not writer.isOpened():
            # Fallback codec
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            output_path = str(self.output_dir / f"{clip_name}_explained.avi")
            writer = cv2.VideoWriter(output_path, fourcc, fps,
                                     (total_w, total_h))

        for frame_idx, (orig, overlay) in enumerate(
                zip(original_frames, overlaid_frames)):

            # Create canvas
            canvas = np.full((total_h, total_w, 3),
                             self.COLORS["background"], dtype=np.uint8)

            # --- Header bar ---
            header_text = "VidExplain  |  AI Activity Recognition with Explainability"
            cv2.putText(canvas, header_text,
                        (gap, 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, self.COLORS["text_secondary"], 1, cv2.LINE_AA)

            # Divider line under header
            cv2.line(canvas,
                     (0, header_h - 2), (total_w, header_h - 2),
                     self.COLORS["divider"], 1)

            # --- Left panel: original ---
            y_start = header_h + gap
            x_left = gap
            orig_bgr = cv2.cvtColor(orig, cv2.COLOR_RGB2BGR)
            canvas[y_start:y_start + panel_h,
                   x_left:x_left + panel_w] = orig_bgr

            # Panel label
            cv2.putText(canvas, "Original Footage",
                        (x_left + 6, y_start + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        self.COLORS["text_secondary"], 1, cv2.LINE_AA)

            # --- Right panel: attention overlay ---
            x_right = panel_w + gap * 2
            overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
            canvas[y_start:y_start + panel_h,
                   x_right:x_right + panel_w] = overlay_bgr

            # Panel label
            cv2.putText(canvas, "AI Attention (GradCAM)",
                        (x_right + 6, y_start + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        self.COLORS["text_secondary"], 1, cv2.LINE_AA)

            # Attention bar for this frame
            if attention_scores:
                score = attention_scores[frame_idx]
                bar_w = int(panel_w * score)
                bar_y = y_start + panel_h - 8
                cv2.rectangle(canvas,
                               (x_right, bar_y),
                               (x_right + panel_w, bar_y + 6),
                               (40, 40, 40), -1)
                if bar_w > 0:
                    cv2.rectangle(canvas,
                                   (x_right, bar_y),
                                   (x_right + bar_w, bar_y + 6),
                                   (0, 200, 255), -1)

            # --- Info bar ---
            info_y = header_h + gap + panel_h + gap
            cv2.line(canvas,
                     (0, info_y), (total_w, info_y),
                     self.COLORS["divider"], 1)
            info_y += 10

            # Main prediction
            conf_pct = int(confidence * 100)
            main_text = f"Prediction: {label}"
            cv2.putText(canvas, main_text,
                        (gap, info_y + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        self.COLORS["text_label"], 2, cv2.LINE_AA)

            conf_text = f"{conf_pct}% confidence"
            cv2.putText(canvas, conf_text,
                        (gap, info_y + 46),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        self.COLORS["text_secondary"], 1, cv2.LINE_AA)

            # Top-k alternatives
            if top_k:
                alt_x = panel_w + gap * 2
                cv2.putText(canvas, "Top predictions:",
                            (alt_x, info_y + 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                            self.COLORS["text_secondary"], 1, cv2.LINE_AA)
                for i, (alt_label, alt_score) in enumerate(top_k[:4]):
                    bar_len = int(150 * alt_score)
                    ty = info_y + 32 + i * 20
                    # mini bar
                    cv2.rectangle(canvas,
                                   (alt_x, ty - 8),
                                   (alt_x + bar_len, ty - 2),
                                   (60, 120, 60), -1)
                    short_label = alt_label[:28]
                    cv2.putText(canvas,
                                f"{short_label} ({alt_score:.0%})",
                                (alt_x + 158, ty - 1),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                                self.COLORS["text_secondary"], 1, cv2.LINE_AA)

            # Frame counter
            frame_text = f"Frame {frame_idx + 1}/{len(original_frames)}"
            cv2.putText(canvas, frame_text,
                        (total_w - 130, info_y + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        self.COLORS["text_secondary"], 1, cv2.LINE_AA)

            writer.write(canvas)

        writer.release()
        print(f"[Visualizer] Saved comparison video: {output_path}")
        return output_path

    def save_summary_image(self,
                            original_frames: list,
                            overlaid_frames: list,
                            attention_scores: list,
                            label: str,
                            confidence: float,
                            top_k: list,
                            clip_name: str) -> str:
        """
        Save a static summary image showing:
        - Top 4 frames by attention score (side by side pairs)
        - Prediction and confidence info
        - Colorbar legend

        This is what you include in your README and email.
        """
        # Find the 4 frames with highest attention
        if attention_scores:
            top_indices = sorted(
                range(len(attention_scores)),
                key=lambda i: attention_scores[i],
                reverse=True
            )[:4]
            top_indices = sorted(top_indices)  # restore temporal order
        else:
            step = max(1, len(original_frames) // 4)
            top_indices = list(range(0, len(original_frames), step))[:4]

        n_cols = 4
        n_rows = 2  # row 0: original, row 1: overlay
        cell_h, cell_w = 200, 200

        fig_w = n_cols * cell_w / 100 + 0.5
        fig_h = n_rows * cell_h / 100 + 2.0

        fig, axes = plt.subplots(n_rows, n_cols,
                                 figsize=(fig_w * 2.5, fig_h * 2.5))
        fig.patch.set_facecolor('#1a1a1a')

        for col, frame_idx in enumerate(top_indices):
            orig = original_frames[frame_idx]
            over = overlaid_frames[frame_idx]
            score = attention_scores[frame_idx] if attention_scores else 0.0

            # Row 0: original
            ax_top = axes[0][col]
            ax_top.imshow(orig)
            ax_top.set_title(
                f"Frame {frame_idx + 1}\nAttn: {score:.2f}",
                color='#aaaaaa', fontsize=8, pad=3
            )
            ax_top.axis('off')

            # Row 1: overlay
            ax_bot = axes[1][col]
            ax_bot.imshow(over)
            ax_bot.set_title(
                "GradCAM overlay",
                color='#aaaaaa', fontsize=8, pad=3
            )
            ax_bot.axis('off')

        # Row labels
        axes[0][0].set_ylabel("Original", color='white', fontsize=9)
        axes[1][0].set_ylabel("Attention", color='white', fontsize=9)

        # Main title
        fig.suptitle(
            f'VidExplain — "{label}" ({confidence:.0%} confidence)\n'
            f'Top 4 frames by attention intensity  |  clip: {clip_name}',
            color='white', fontsize=11, y=0.98
        )

        # Colorbar legend
        cax = fig.add_axes([0.15, 0.02, 0.7, 0.018])
        gradient = np.linspace(0, 1, 256).reshape(1, -1)
        cax.imshow(gradient, aspect='auto', cmap='jet')
        cax.set_yticks([])
        cax.set_xticks([0, 128, 255])
        cax.set_xticklabels(['Low attention', 'Medium', 'High attention'],
                             color='#aaaaaa', fontsize=8)
        cax.tick_params(colors='#aaaaaa')
        for spine in cax.spines.values():
            spine.set_edgecolor('#444444')

        plt.subplots_adjust(left=0.05, right=0.98, top=0.92, bottom=0.08)

        output_path = str(self.output_dir / f"{clip_name}_summary.png")
        plt.savefig(output_path, dpi=120, bbox_inches='tight',
                    facecolor='#1a1a1a')
        plt.close()
        print(f"[Visualizer] Saved summary image: {output_path}")
        return output_path

    def save_json_results(self,
                           video_info: dict,
                           label: str,
                           confidence: float,
                           top_k: list,
                           attention_scores: list,
                           clip_name: str) -> str:
        """
        Save all results as a JSON file.
        Useful for comparing runs, building reports, future analysis.
        """
        results = {
            "timestamp": datetime.now().isoformat(),
            "clip_name": clip_name,
            "video_info": video_info,
            "prediction": {
                "label": label,
                "confidence": round(confidence, 4),
                "confidence_pct": f"{confidence:.1%}",
            },
            "top_5_predictions": [
                {"label": lbl, "confidence": round(score, 4)}
                for lbl, score in top_k
            ],
            "per_frame_attention": [
                {"frame": i + 1, "attention_score": round(s, 4)}
                for i, s in enumerate(attention_scores)
            ],
            "highest_attention_frame": (
                int(np.argmax(attention_scores)) + 1
                if attention_scores else None
            ),
            "mean_attention": round(float(np.mean(attention_scores)), 4)
            if attention_scores else None,
        }

        output_path = str(self.output_dir / f"{clip_name}_results.json")
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)

        print(f"[Visualizer] Saved JSON results: {output_path}")
        return output_path
