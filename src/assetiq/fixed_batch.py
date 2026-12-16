"""Stable computational batch shape for the experimental CUDA scorer."""
import numpy as np

EXECUTION_BATCH = 512
WINDOW_SHAPE = (60, 15)


class FixedBatchScorer:
    """Score present valid windows without waiting for more readings.

    Duplicate the final real window to fill the CUDA execution batch.
    The duplicate outputs are discarded, never passed to alert policy/state.
    """

    def __init__(self, predict):
        self.predict = predict

    def __call__(self, windows):
        x = np.asarray(windows)
        if (x.ndim != 3 or x.shape[1:] != WINDOW_SHAPE
                or not 1 <= len(x) <= EXECUTION_BATCH):
            raise ValueError("Expected 1 to 512 raw windows shaped [N,60,15]")
        if x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError("Expected finite float32 raw windows")
        n = len(x)
        # Always allocate: the caller's input is never modified.
        full = np.empty((EXECUTION_BATCH, *WINDOW_SHAPE), dtype=np.float32)
        full[:n] = x
        if n < EXECUTION_BATCH:
            full[n:] = x[-1]
        result = np.asarray(self.predict(full))
        if (result.shape != (EXECUTION_BATCH,) or not np.isfinite(result).all()
                or (result < 0).any()):
            raise RuntimeError("Invalid fixed-batch model response")
        return result[:n].copy()
