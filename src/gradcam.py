"""
gradcam.py
----------
The core explainability engine.

GradCAM (Gradient-weighted Class Activation Mapping) works by:
1. Running a forward pass through the model
2. Computing the gradient of the predicted class score
   with respect to the activations of a target layer
3. Weighting the activations by these gradients
4. The resulting "importance map" shows which spatial regions
   and temporal moments influenced the prediction most

For video models, this produces a heatmap per frame — red regions
mean "the model was paying attention here", blue means "ignored".

This is exactly what Pascal Benschop described needing:
"visual input can often be directly linked to a model's predictions.
This makes it easier to understand why a model arrives at a conclusion."
"""

import torch
import numpy as np
import cv2
from src.model import ActivityRecognizer


class VideoGradCAM:
    """
    Generates GradCAM attention heatmaps for VideoMAE predictions.

    Usage:
        recognizer = ActivityRecognizer()
        gradcam    = VideoGradCAM(recognizer)
        heatmaps   = gradcam.generate(model_frames)
        overlaid   = gradcam.overlay(display_frames, heatmaps)
    """

    def __init__(self, recognizer: ActivityRecognizer):
        self.recognizer = recognizer
        self.model = recognizer.model
        self.processor = recognizer.processor

        # Storage for captured hook values
        self._activations = None
        self._gradients = None

        # Register the forward and backward hooks on the last encoder layer
        self._register_hooks()

    def _register_hooks(self):
        """
        Attach hooks to the last transformer block of VideoMAE.

        A forward hook captures the layer's output (activations).
        A backward hook captures the gradients flowing through it.
        Together these give us GradCAM.
        """
        # Target: the last layer of the transformer encoder
        target_layer = self.model.videomae.encoder.layer[-1]

        def save_activation(module, input, output):
            # output is a tuple; first element is the hidden states
            if isinstance(output, tuple):
                self._activations = output[0].detach()
            else:
                self._activations = output.detach()

        def save_gradient(module, grad_input, grad_output):
            if isinstance(grad_output, tuple):
                self._gradients = grad_output[0].detach()
            else:
                self._gradients = grad_output.detach()

        target_layer.register_forward_hook(save_activation)
        target_layer.register_full_backward_hook(save_gradient)

    def generate(self, model_frames: list,
                 target_class: int = None) -> np.ndarray:
        """
        Generate per-frame attention heatmaps.

        Args:
            model_frames  : list of 16 frames at 224x224 (model input size)
            target_class  : which class to explain (None = use top prediction)

        Returns:
            heatmaps: numpy array of shape (16, H, W) with values 0.0 to 1.0
                      where 1.0 = maximum attention, 0.0 = no attention
        """
        # Prepare inputs
        inputs = self.processor(list(model_frames), return_tensors="pt")
        inputs = {k: v.to(self.recognizer.device) for k, v in inputs.items()}

        # Reset stored values
        self._activations = None
        self._gradients = None

        # Forward pass — this time we NEED gradients
        self.model.zero_grad()
        outputs = self.model(**inputs)
        logits = outputs.logits  # shape: (1, num_classes)

        # Choose which class to explain
        if target_class is None:
            target_class = logits.argmax(-1).item()

        # Backward pass — compute gradients for the target class
        class_score = logits[0, target_class]
        class_score.backward()

        # Sanity check
        if self._activations is None or self._gradients is None:
            raise RuntimeError(
                "Hooks did not capture activations/gradients. "
                "Check that the target layer is correct."
            )

        # GradCAM computation
        # activations shape: (1, num_patches, hidden_dim)
        # gradients shape:   (1, num_patches, hidden_dim)
        activations = self._activations.cpu().numpy()[0]  # (patches, dim)
        gradients = self._gradients.cpu().numpy()[0]       # (patches, dim)

        # Weight each activation channel by its mean gradient
        weights = gradients.mean(axis=-1)          # (patches,)
        cam = activations * weights[:, np.newaxis]  # (patches, dim)
        cam = cam.mean(axis=-1)                     # (patches,)

        # ReLU: only keep positive contributions
        cam = np.maximum(cam, 0)

        # Normalize to [0, 1]
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)

        # VideoMAE patches: the sequence encodes (time x height x width)
        # We need to reshape this 1D patch sequence back into frames
        num_frames = len(model_frames)
        heatmaps = self._reshape_patches_to_frames(cam, num_frames)

        return heatmaps

    def _reshape_patches_to_frames(self, cam_flat: np.ndarray,
                                   num_frames: int) -> np.ndarray:
        """
        VideoMAE divides each 224x224 frame into 14x14 patches (16x16 px each).
        With 16 frames and tubelet size 2, there are 8 temporal positions.
        Total patches = 8 * 14 * 14 = 1568.

        We reshape this back into (num_frames, 224, 224) heatmaps.

        Args:
            cam_flat   : flat array of patch importance scores
            num_frames : number of output frames (16)

        Returns:
            heatmaps: array of shape (num_frames, 224, 224)
        """
        patch_size = 16     # each patch is 16x16 pixels
        grid_size = 14      # 224 / 16 = 14 patches per spatial dimension
        tubelet_size = 2    # VideoMAE temporal patch size

        # Number of temporal patch positions
        t_patches = num_frames // tubelet_size  # 16 // 2 = 8

        expected_patches = t_patches * grid_size * grid_size
        actual_patches = len(cam_flat)

        if actual_patches != expected_patches:
            # Fallback: simple interpolation if shapes don't match
            # (can happen with different VideoMAE variants)
            cam_1d = cam_flat[:min(actual_patches, expected_patches)]
            cam_padded = np.zeros(expected_patches)
            cam_padded[:len(cam_1d)] = cam_1d
            cam_flat = cam_padded

        # Reshape to (temporal_patches, spatial_h, spatial_w)
        cam_3d = cam_flat.reshape(t_patches, grid_size, grid_size)

        # Upsample each temporal position to full frame resolution
        heatmaps = []
        for frame_idx in range(num_frames):
            # Map frame index to temporal patch position
            t_idx = min(frame_idx // tubelet_size, t_patches - 1)
            spatial_cam = cam_3d[t_idx]  # shape: (14, 14)

            # Resize from (14, 14) to (224, 224)
            heatmap = cv2.resize(
                spatial_cam.astype(np.float32),
                (224, 224),
                interpolation=cv2.INTER_LINEAR
            )

            # Smooth the heatmap for better visualization
            heatmap = cv2.GaussianBlur(heatmap, (11, 11), 0)

            heatmaps.append(heatmap)

        return np.array(heatmaps)  # shape: (16, 224, 224)

    def overlay(self, display_frames: list,
                heatmaps: np.ndarray,
                alpha: float = 0.45) -> list:
        """
        Overlay the attention heatmaps onto the original display frames.

        Args:
            display_frames : list of original frames at any resolution
            heatmaps       : array of shape (16, 224, 224) from generate()
            alpha          : heatmap opacity (0=invisible, 1=fully opaque)

        Returns:
            overlaid_frames: list of frames with colored attention overlay
        """
        result = []

        for i, (frame, heatmap) in enumerate(zip(display_frames, heatmaps)):
            h, w = frame.shape[:2]

            # Resize heatmap to match display frame size
            heatmap_resized = cv2.resize(
                heatmap.astype(np.float32), (w, h),
                interpolation=cv2.INTER_LINEAR
            )

            # Convert to uint8 color map
            # COLORMAP_JET: blue=low attention, green=medium, red=high
            heatmap_uint8 = np.uint8(255 * heatmap_resized)
            colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
            colored_rgb = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)

            # Blend: original frame + colored heatmap
            frame_float = frame.astype(np.float32)
            colored_float = colored_rgb.astype(np.float32)

            blended = (1 - alpha) * frame_float + alpha * colored_float
            blended = np.clip(blended, 0, 255).astype(np.uint8)

            result.append(blended)

        return result

    def get_attention_scores(self, heatmaps: np.ndarray) -> list:
        """
        Compute a single attention intensity score per frame.
        Useful for identifying which frames had highest model focus.

        Returns:
            list of floats, one per frame, range 0.0 to 1.0
        """
        scores = []
        for heatmap in heatmaps:
            # Use mean of top 10% of values as the frame's attention score
            threshold = np.percentile(heatmap, 90)
            high_attention = heatmap[heatmap >= threshold]
            score = float(high_attention.mean()) if len(high_attention) > 0 else 0.0
            scores.append(score)
        return scores
