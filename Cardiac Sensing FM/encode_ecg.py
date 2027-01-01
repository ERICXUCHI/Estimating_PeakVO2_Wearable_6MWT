"""Use the pretrained CSFM encoder to create ECG embeddings for one ID.

Usage:
    python encode_ecg.py N0002 --model tiny
    python encode_ecg.py N0002 --model base

The input is read from ``<project>/6min/<ID>/crop_ecg_nn.npy``.  The first
360 seconds are split into 36 non-overlapping 10-second windows, and one
768-dimensional embedding is produced per window.  The resulting ``(36, 768)``
array is saved to ``<project>/6min/<ID>/ecg_embeddings_<model>.npy``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
DATA_ROOT = PROJECT_ROOT / "6min"
CHECKPOINT_DIR = PROJECT_ROOT / "Cardiac-Sensing-FM" / "pretrained"
MODEL_CHOICES = ("tiny", "base")
SOURCE_FS = 512
WINDOW_SECONDS = 10
WINDOW_SAMPLES = SOURCE_FS * WINDOW_SECONDS
NUM_WINDOWS = 36
TOTAL_SAMPLES = NUM_WINDOWS * WINDOW_SAMPLES
TARGET_SAMPLES = 2500
EMBEDDING_DIM = 768

# Make direct execution (``python tools/csfm/encode_ecg.py``) import the local
# CSFM implementation rather than the project's unrelated top-level model package.
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model import CSFM_model  # noqa: E402
from preprocess import preprocess_ecg  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Encode 6min/<ID>/crop_ecg_nn.npy with CSFM tiny or base and save "
            "6min/<ID>/ecg_embeddings_<model>.npy."
        )
    )
    parser.add_argument("id", help="ID directory name under the project's 6min directory")
    parser.add_argument(
        "--model",
        choices=MODEL_CHOICES,
        default="tiny",
        help="CSFM model variant and checkpoint to use (default: tiny)",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="inference device (default: auto, use CUDA when available)",
    )
    return parser.parse_args()


def resolve_id_dir(subject_id: str) -> Path:
    """Resolve an ID while preventing paths outside DATA_ROOT."""
    if not subject_id or Path(subject_id).name != subject_id:
        raise ValueError(f"Invalid ID directory name: {subject_id!r}")

    id_dir = (DATA_ROOT / subject_id).resolve()
    if id_dir.parent != DATA_ROOT.resolve():
        raise ValueError(f"Invalid ID directory name: {subject_id!r}")
    if not id_dir.is_dir():
        raise FileNotFoundError(f"ID directory does not exist: {id_dir}")
    return id_dir


def select_device(requested: str) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but no CUDA device is available")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_encoder(device: torch.device, model_name: str) -> nn.Module:
    if model_name not in MODEL_CHOICES:
        raise ValueError(
            f"Unsupported CSFM model {model_name!r}; choose from {MODEL_CHOICES}"
        )

    checkpoint_path = CHECKPOINT_DIR / f"CSFM_{model_name}.pth"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"CSFM checkpoint does not exist: {checkpoint_path}")

    model = CSFM_model(model_name).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict):
        raise TypeError("CSFM checkpoint must contain a state-dict mapping")

    encoder_state_dict = {k.replace('encoder.', ''): v for k, v in checkpoint.items() if k.startswith('encoder.') and 'mlp_head' not in k}

    if not encoder_state_dict:
        raise RuntimeError("No encoder weights were found in the CSFM checkpoint")

    model.load_state_dict(encoder_state_dict, strict=False)
    model.mlp_head = nn.Identity()
    model.eval()
    return model


def _as_single_channel(ecg: np.ndarray) -> np.ndarray:
    """Return a one-dimensional ECG while accepting common singleton shapes."""
    if ecg.ndim == 1:
        return ecg

    if ecg.shape[0] > ecg.shape[1]:
        ecg = ecg.T
    if ecg.shape[0] != 1:
        raise ValueError(f"Expected one ECG channel, got shape {ecg.shape}")
    return ecg[0]


def encode_ecg(
    input_path: Path, device: torch.device, model_name: str = "tiny"
) -> np.ndarray:
    ecg = np.load(input_path, allow_pickle=False)
    if ecg.ndim not in (1, 2):
        raise ValueError(f"Expected a 1D or 2D ECG array, got shape {ecg.shape}")
    if not np.issubdtype(ecg.dtype, np.number):
        raise TypeError(f"Expected numeric ECG data, got dtype {ecg.dtype}")
    if not np.isfinite(ecg).all():
        raise ValueError(f"ECG data contains NaN or infinite values: {input_path}")

    ecg = _as_single_channel(ecg)
    if ecg.shape[0] < TOTAL_SAMPLES:
        duration = ecg.shape[0] / SOURCE_FS
        raise ValueError(
            f"ECG must contain at least {TOTAL_SAMPLES} samples "
            f"({NUM_WINDOWS * WINDOW_SECONDS} seconds at {SOURCE_FS} Hz); "
            f"got {ecg.shape[0]} samples ({duration:.3f} seconds)"
        )

    # Use exactly the first 360 seconds.  Splitting at the original 512 Hz
    # sampling rate guarantees that every CSFM input represents one contiguous
    # 10-second interval.  Each window is independently resampled to 250 Hz,
    # cleaned, and normalized by preprocess_ecg.
    raw_windows = ecg[:TOTAL_SAMPLES].reshape(NUM_WINDOWS, WINDOW_SAMPLES)
    signals = np.stack(
        [preprocess_ecg(window, fs=SOURCE_FS) for window in raw_windows], axis=0
    )
    expected_signal_shape = (NUM_WINDOWS, 1, TARGET_SAMPLES)
    if signals.shape != expected_signal_shape:
        raise RuntimeError(
            f"Unexpected preprocessed ECG shape {signals.shape}; "
            f"expected {expected_signal_shape}"
        )

    signal_tensor = torch.as_tensor(signals, dtype=torch.float32, device=device)
    channels = torch.tensor([1], dtype=torch.long, device=device)

    model = load_encoder(device, model_name)
    with torch.inference_mode():
        features = model(signal_tensor, channels)

    embeddings = features.detach().cpu().numpy()
    print('shape of signals:', signals.shape, 'shape of embeddings:', embeddings.shape)
    expected_embedding_shape = (NUM_WINDOWS, EMBEDDING_DIM)
    if embeddings.shape != expected_embedding_shape:
        raise RuntimeError(
            f"Unexpected embedding shape {embeddings.shape}; "
            f"expected {expected_embedding_shape}"
        )

    return embeddings


def main() -> int:
    args = parse_args()

    try:
        id_dir = resolve_id_dir(args.id)
        input_path = id_dir / "crop_ecg_nn.npy"
        output_path = id_dir / f"ecg_embeddings_{args.model}.npy"
        if not input_path.is_file():
            raise FileNotFoundError(f"ECG input does not exist: {input_path}")

        device = select_device(args.device)
        print(f"Input: {input_path}")
        print(f"Model: {args.model}")
        print(f"Device: {device}")
        embeddings = encode_ecg(input_path, device, args.model)
        np.save(output_path, embeddings)
        print(f"Saved: {output_path}")
        print(
            f"Windowing: first {NUM_WINDOWS * WINDOW_SECONDS} seconds as "
            f"{NUM_WINDOWS} x {WINDOW_SECONDS}-second windows"
        )
        print(f"Embedding shape: {embeddings.shape}, dtype: {embeddings.dtype}")
        return 0
    except (FileNotFoundError, RuntimeError, TypeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    main()
