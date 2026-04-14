"""
video_loader.py
---------------
Handles all video file reading and frame extraction.

VideoMAE requires exactly 16 frames per clip, evenly sampled
from the full video duration. This module handles that extraction,
resizing, and format conversion.
"""

import cv2
import numpy as np
from pathlib import Path


class VideoLoader:
    """
    Loads a video file and extracts frames for model input.

    Usage:
        loader = VideoLoader("path/to/video.mp4")
        frames = loader.get_frames(num_frames=16)
        info   = loader.get_info()
    """

    # VideoMAE requires 224x224 input frames
    TARGET_SIZE = (224, 224)

    def __init__(self, video_path: str):
        """
        Args:
            video_path: path to any video file (mp4, avi, mov, etc.)
        """
        self.path = Path(video_path)
        if not self.path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        # Open the video and read its properties
        self.cap = cv2.VideoCapture(str(self.path))
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")

        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.duration_s = self.total_frames / self.fps if self.fps > 0 else 0

        print(f"[VideoLoader] Loaded: {self.path.name}")
        print(f"[VideoLoader] {self.total_frames} frames | "
              f"{self.fps:.1f} FPS | "
              f"{self.width}x{self.height} | "
              f"{self.duration_s:.1f}s duration")

    def get_frames(self, num_frames: int = 16,
                   original_size: bool = False) -> list:
        """
        Extract evenly-spaced frames from the video.

        Args:
            num_frames    : how many frames to extract (default 16 for VideoMAE)
            original_size : if True, return at original resolution
                            if False, resize to 224x224 for model input

        Returns:
            list of numpy arrays, shape (H, W, 3), dtype uint8, RGB color
        """
        if self.total_frames < num_frames:
            print(f"[VideoLoader] Warning: video has only {self.total_frames} "
                  f"frames but {num_frames} requested. Using all frames.")

        # Calculate evenly-spaced frame indices
        indices = np.linspace(0, self.total_frames - 1, num_frames, dtype=int)

        frames = []
        for idx in indices:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = self.cap.read()

            if not ret:
                # If a frame fails to read, duplicate the last good frame
                if frames:
                    frames.append(frames[-1].copy())
                else:
                    # fallback: black frame
                    frames.append(np.zeros(
                        (self.TARGET_SIZE[1], self.TARGET_SIZE[0], 3),
                        dtype=np.uint8
                    ))
                continue

            # OpenCV loads as BGR — convert to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            if not original_size:
                frame_rgb = cv2.resize(frame_rgb, self.TARGET_SIZE)

            frames.append(frame_rgb)

        return frames

    def get_frames_both_sizes(self, num_frames: int = 16) -> tuple:
        """
        Returns frames at both model size (224x224) AND original size.
        We need both: model-size for inference, original-size for output video.

        Returns:
            model_frames    : list of (224, 224, 3) arrays for model input
            display_frames  : list of (H, W, 3) arrays for visualization
        """
        model_frames = self.get_frames(num_frames, original_size=False)
        display_frames = self.get_frames(num_frames, original_size=True)
        return model_frames, display_frames

    def get_info(self) -> dict:
        """Return video metadata as a dictionary."""
        return {
            "filename": self.path.name,
            "total_frames": self.total_frames,
            "fps": round(self.fps, 2),
            "width": self.width,
            "height": self.height,
            "duration_seconds": round(self.duration_s, 2),
        }

    def __del__(self):
        """Release the video capture when done."""
        if hasattr(self, 'cap') and self.cap.isOpened():
            self.cap.release()
