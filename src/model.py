"""
model.py
--------
Loads the pre-trained VideoMAE model from Hugging Face.
VideoMAE is a transformer-based video understanding model pre-trained
on Kinetics-400 (400 human action categories like running, walking,
fighting, waving, etc.)

We use it here purely for inference — no training required.
"""

import torch
import numpy as np
from transformers import VideoMAEImageProcessor, VideoMAEForVideoClassification


class ActivityRecognizer:
    """
    Wraps the VideoMAE model for easy use.

    Usage:
        recognizer = ActivityRecognizer()
        label, confidence, logits = recognizer.predict(frames)
    """

    # The Hugging Face model identifier.
    # This is pre-trained on Kinetics-400 — 400 human action categories.
    MODEL_ID = "MCG-NJU/videomae-base-finetuned-kinetics"

    # VideoMAE expects exactly 16 frames per clip.
    NUM_FRAMES = 16

    def __init__(self, device: str = None):
        """
        Load the model and processor.
        Automatically uses GPU if available, otherwise CPU.
        """
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        print(f"[Model] Loading VideoMAE from Hugging Face...")
        print(f"[Model] Using device: {self.device}")
        print(f"[Model] (First run will download ~350MB — this is normal)")

        self.processor = VideoMAEImageProcessor.from_pretrained(self.MODEL_ID)
        self.model = VideoMAEForVideoClassification.from_pretrained(self.MODEL_ID)
        self.model = self.model.to(self.device)
        self.model.eval()

        # Build a readable label list from the model config
        self.labels = self.model.config.id2label

        print(f"[Model] Ready. Knows {len(self.labels)} action categories.")

    def predict(self, frames: list) -> tuple:
        """
        Run inference on a list of frames.

        Args:
            frames: list of numpy arrays, each shape (H, W, 3), dtype uint8, RGB

        Returns:
            label       (str)   : predicted activity name e.g. "walking"
            confidence  (float) : confidence score 0.0 to 1.0
            logits      (tensor): raw model output for all 400 classes
        """
        if len(frames) != self.NUM_FRAMES:
            raise ValueError(
                f"Expected exactly {self.NUM_FRAMES} frames, got {len(frames)}. "
                f"Use VideoLoader to extract the right number of frames."
            )

        # The processor handles resizing, normalization, and tensor conversion
        inputs = self.processor(list(frames), return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)

        logits = outputs.logits  # shape: (1, 400)

        # Get the top prediction
        predicted_id = logits.argmax(-1).item()
        confidence = torch.softmax(logits, dim=-1)[0, predicted_id].item()
        label = self.labels[predicted_id]

        return label, confidence, logits

    def predict_top_k(self, frames: list = None, logits=None, k: int = 5) -> list:
        """
        Return the top-k predictions with confidence scores.

        Args:
            frames: optional list of frames to run inference on
            logits: optional logits tensor from a prior forward pass
            k: number of top predictions to return

        Returns:
            list of (label, confidence) tuples, sorted by confidence desc
        """
        if logits is None:
            if frames is None:
                raise ValueError(
                    "predict_top_k requires either frames or logits"
                )
            _, _, logits = self.predict(frames)

        probs = torch.softmax(logits, dim=-1)[0]
        top_k = torch.topk(probs, k)

        results = []
        for score, idx in zip(top_k.values, top_k.indices):
            results.append((self.labels[idx.item()], score.item()))

        return results
