"""
sam_backend.py
Optional Segment Anything (SAM) backend for click-to-select object masking.

This wraps the Ultralytics SAM model.  It is entirely optional: if the
'ultralytics' package or its weights are unavailable, is_available() returns
False and the GUI falls back to the classical region segmentation.

Usage
-----
    backend = SamBackend()          # cheap; does not load the model yet
    if backend.is_available():
        backend.load()              # downloads/loads weights (slow, once)
        backend.set_image(bgr)      # call when the image changes
        mask = backend.predict(points, labels)   # points [[x,y]], labels [1/0]

Points use image pixel coordinates.  labels: 1 = include (positive click),
0 = exclude (negative click).  predict() returns a uint8 HxW mask (0/255) or
None.
"""

from typing import List, Optional, Tuple

import numpy as np


# Candidate model files from smallest/fastest to largest/most accurate.
# Ultralytics downloads these automatically on first use.
_MODEL_CANDIDATES = ["sam2.1_b.pt", "sam2_b.pt", "sam_b.pt", "mobile_sam.pt"]


class SamBackend:
    def __init__(self) -> None:
        self._model = None
        self._model_name: Optional[str] = None
        self._image: Optional[np.ndarray] = None
        self._device = "cpu"
        self._import_ok = False
        self._check_import()

    # ------------------------------------------------------------------

    def _check_import(self) -> None:
        try:
            import importlib.util
            self._import_ok = importlib.util.find_spec("ultralytics") is not None
        except Exception:
            self._import_ok = False

    def is_available(self) -> bool:
        """True if the ultralytics package is importable (model loads lazily)."""
        return self._import_ok

    def has_gpu(self) -> bool:
        try:
            import torch
            return bool(torch.cuda.is_available())
        except Exception:
            return False

    # ------------------------------------------------------------------

    def load(self, model_name: Optional[str] = None) -> Tuple[bool, str]:
        """
        Load the SAM model.  Returns (success, message).  This may download
        weights on first run, which can take a while.
        """
        if self._model is not None:
            return True, f"SAM model '{self._model_name}' already loaded."
        if not self._import_ok:
            return False, ("The 'ultralytics' package is not installed.\n"
                           "Install it with:  pip install ultralytics")
        try:
            from ultralytics import SAM
        except Exception as exc:
            return False, f"Could not import ultralytics SAM: {exc}"

        self._device = "cuda" if self.has_gpu() else "cpu"

        names = [model_name] if model_name else _MODEL_CANDIDATES
        last_err = ""
        for name in names:
            try:
                self._model = SAM(name)
                self._model_name = name
                return True, (f"Loaded SAM model '{name}' on "
                              f"{self._device.upper()}.")
            except Exception as exc:
                last_err = str(exc)
                continue
        return False, f"Failed to load any SAM model.  Last error: {last_err}"

    # ------------------------------------------------------------------

    def set_image(self, bgr_image: np.ndarray) -> None:
        """Set the working image (BGR).  Call whenever the image changes."""
        self._image = bgr_image

    def predict(
        self,
        points: List[List[float]],
        labels: List[int],
    ) -> Optional[np.ndarray]:
        """
        Run SAM with the given prompt points.

        Parameters
        ----------
        points : list of [x, y] in image pixels
        labels : list of 1 (include) / 0 (exclude), same length as points

        Returns
        -------
        uint8 mask (H x W, values 0/255), or None on failure / empty prompt.
        """
        if self._model is None or self._image is None or not points:
            return None

        try:
            results = self._model(
                self._image,
                points=[list(map(float, p)) for p in points],
                labels=list(map(int, labels)),
                device=self._device,
                verbose=False,
            )
        except Exception:
            return None

        h, w = self._image.shape[:2]
        out = np.zeros((h, w), np.uint8)
        for r in results:
            masks = getattr(r, "masks", None)
            if masks is None or masks.data is None:
                continue
            data = masks.data
            try:
                data = data.cpu().numpy()
            except Exception:
                data = np.asarray(data)
            for m in data:
                mm = (m > 0.5).astype(np.uint8) * 255
                if mm.shape != (h, w):
                    import cv2
                    mm = cv2.resize(mm, (w, h), interpolation=cv2.INTER_NEAREST)
                out = np.maximum(out, mm)
        if int((out > 0).sum()) == 0:
            return None
        return out
