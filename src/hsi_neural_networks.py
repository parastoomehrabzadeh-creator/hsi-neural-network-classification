"""
HSI Neural Network Classification Pipeline

This module converts hyperspectral image cubes into supervised learning datasets
and trains neural-network classifiers for spectral and spectral-spatial
classification.

The original dataset is intentionally not included in the repository. Place
local .dat hyperspectral cubes and mask images inside data/ before running.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Literal, Sequence

import cv2
import numpy as np
from sklearn.feature_extraction import image as sk_image
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils import shuffle as sklearn_shuffle

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "TensorFlow is required for this project. Install dependencies with: "
        "pip install -r requirements.txt"
    ) from exc


WAVE_AREA = 100
FIRST_NM = 8
LAST_NM = 100
RANDOM_STATE = 42


@dataclass
class ClassificationMetrics:
    sensitivity: float
    specificity: float
    f1_score: float
    roc_auc: float
    accuracy: float
    threshold: float


def _import_cube_reader():
    """Import the Cube_Read helper from utils/hypercube_data.py."""
    try:
        from hypercube_data import Cube_Read
        return Cube_Read
    except ImportError:
        pass

    try:
        from utils.hypercube_data import Cube_Read
        return Cube_Read
    except ImportError as exc:
        raise ImportError(
            "Could not import Cube_Read. Place hypercube_data.py inside utils/ "
            "or ensure it is available on PYTHONPATH."
        ) from exc


def mask_path_for_dat(dat_path: str | Path) -> Path:
    """Infer the mask file path for a .dat hyperspectral cube."""
    dat_path = Path(dat_path)
    name = dat_path.name

    if name.endswith("_SpecCube (1).dat"):
        mask_name = name.replace("_SpecCube (1).dat", "_SpecCube_mask (1).png")
    else:
        mask_name = dat_path.with_suffix("").name + "_mask.png"

    return dat_path.with_name(mask_name)


def read_cube(dat_path: str | Path) -> np.ndarray:
    """Read a hyperspectral cube from a .dat file."""
    Cube_Read = _import_cube_reader()
    spectrum_data, _ = Cube_Read(
        str(dat_path),
        wavearea=WAVE_AREA,
        Firstnm=FIRST_NM,
        Lastnm=LAST_NM,
    ).cube_matrix()
    return np.asarray(spectrum_data)


def load_binary_mask(mask_path: str | Path) -> np.ndarray:
    """Load a grayscale mask and return it as a binary foreground/background mask."""
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Mask not found or unreadable: {mask_path}")
    return mask


def extract_pixel_dataset(dat_path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert one hyperspectral cube and its binary mask into a 2D feature dataset.

    Returns:
        X: spectral vectors, shape (n_pixels, n_bands)
        y: binary labels, 1 for mask-positive pixels and 0 for background/negative pixels
        patient_names: source file name for each pixel
        coordinates: pixel coordinates as (x, y)
    """
    dat_path = Path(dat_path)
    spectrum = read_cube(dat_path)
    mask = load_binary_mask(mask_path_for_dat(dat_path))

    if spectrum.shape[:2] != mask.shape[:2]:
        raise ValueError(
            f"Mask shape {mask.shape} does not match cube spatial shape {spectrum.shape[:2]}"
        )

    positive_idx = np.where(mask >= 128)
    negative_idx = np.where(mask < 128)

    pos_spectrum = spectrum[positive_idx[0], positive_idx[1], :]
    neg_spectrum = spectrum[negative_idx[0], negative_idx[1], :]

    X = np.vstack([pos_spectrum, neg_spectrum]).astype(np.float32)
    y = np.hstack([
        np.ones(len(pos_spectrum), dtype=np.int32),
        np.zeros(len(neg_spectrum), dtype=np.int32),
    ])

    pos_coords = np.vstack((positive_idx[1], positive_idx[0])).T
    neg_coords = np.vstack((negative_idx[1], negative_idx[0])).T
    coordinates = np.vstack([pos_coords, neg_coords]).astype(np.int32)

    patient_names = np.array([dat_path.name] * len(y), dtype=object)
    return X, y, patient_names, coordinates


def prepare_2d_npz(data_dir: str | Path = "data", output_dir: str | Path = "data_npz") -> None:
    """Create one .npz file per .dat cube using pixel-level spectral features."""
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dat_paths = sorted(data_dir.glob("*.dat"))
    if not dat_paths:
        raise FileNotFoundError(f"No .dat files found in {data_dir}")

    for dat_path in dat_paths:
        X, y, patient_names, coordinates = extract_pixel_dataset(dat_path)
        output_path = output_dir / f"{dat_path.stem}.npz"
        np.savez_compressed(
            output_path,
            X=X,
            y=y,
            patient_names=patient_names,
            coordinates=coordinates,
        )
        print(f"Saved {output_path} | X={X.shape} | y={y.shape}")


def load_npz_dataset(pattern: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load and stack datasets from .npz files."""
    paths = sorted(glob.glob(str(pattern)))
    if not paths:
        raise FileNotFoundError(f"No .npz files matched pattern: {pattern}")

    X_parts, y_parts, patient_parts, coord_parts = [], [], [], []

    for path in paths:
        data = np.load(path, allow_pickle=True)
        X = data["X"]
        y = data["y"]

        patient_names = (
            data["patient_names"]
            if "patient_names" in data.files
            else np.array([Path(path).name] * len(y), dtype=object)
        )
        coordinates = (
            data["coordinates"]
            if "coordinates" in data.files
            else np.full((len(y), 2), -1, dtype=np.int32)
        )

        X_parts.append(X)
        y_parts.append(y)
        patient_parts.append(patient_names)
        coord_parts.append(coordinates)

    return (
        np.vstack(X_parts),
        np.concatenate(y_parts).astype(np.int32),
        np.concatenate(patient_parts),
        np.vstack(coord_parts).astype(np.int32),
    )


def split_and_scale(
    X: np.ndarray,
    y: np.ndarray,
    patient_names: np.ndarray,
    coordinates: np.ndarray,
    test_size: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """Shuffle, split, and scale spectral feature data without data leakage."""
    X, y, patient_names, coordinates = sklearn_shuffle(
        X, y, patient_names, coordinates, random_state=RANDOM_STATE
    )

    train_X, test_X, train_y, test_y, train_patient, test_patient, train_coordinates, test_coordinates = train_test_split(
        X,
        y,
        patient_names,
        coordinates,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    scaler = StandardScaler()
    train_X = scaler.fit_transform(train_X)
    test_X = scaler.transform(test_X)

    return (
        train_X,
        train_y,
        test_X,
        test_y,
        train_patient,
        test_patient,
        train_coordinates,
        test_coordinates,
        scaler,
    )


def compute_metrics(y_true: np.ndarray, y_probability: np.ndarray, threshold: float = 0.5) -> ClassificationMetrics:
    """Compute binary classification metrics with class 1 treated as the positive class."""
    y_true = np.asarray(y_true).astype(int).ravel()
    y_probability = np.asarray(y_probability).ravel()
    y_pred = (y_probability >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = f1_score(y_true, y_pred, zero_division=0)
    accuracy = (tp + tn) / (tp + tn + fp + fn)

    try:
        roc_auc = roc_auc_score(y_true, y_probability)
    except ValueError:
        roc_auc = float("nan")

    return ClassificationMetrics(
        sensitivity=float(sensitivity),
        specificity=float(specificity),
        f1_score=float(f1),
        roc_auc=float(roc_auc),
        accuracy=float(accuracy),
        threshold=float(threshold),
    )


def build_fully_connected_model(input_dim: int, learning_rate: float = 1e-3) -> keras.Model:
    """Build a compact fully connected neural network for spectral vectors."""
    model = keras.Sequential(
        [
            layers.Input(shape=(input_dim,)),
            layers.Dense(16, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(8, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(1, activation="sigmoid"),
        ],
        name="fully_connected_hsi_classifier",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[keras.metrics.BinaryAccuracy(name="accuracy"), keras.metrics.AUC(name="auc")],
    )
    return model


def build_conv1d_model(input_length: int, learning_rate: float = 1e-3) -> keras.Model:
    """Build a 1D CNN over spectral bands."""
    model = keras.Sequential(
        [
            layers.Input(shape=(input_length, 1)),
            layers.Conv1D(filters=8, kernel_size=5, activation="relu"),
            layers.MaxPooling1D(pool_size=2),
            layers.Conv1D(filters=16, kernel_size=3, activation="relu"),
            layers.MaxPooling1D(pool_size=2),
            layers.Flatten(),
            layers.Dense(16, activation="relu"),
            layers.Dense(1, activation="sigmoid"),
        ],
        name="conv1d_hsi_classifier",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[keras.metrics.BinaryAccuracy(name="accuracy"), keras.metrics.AUC(name="auc")],
    )
    return model


def extract_3d_patches(spectrum: np.ndarray, patch_size: tuple[int, int] = (3, 3)) -> np.ndarray:
    """
    Extract spectral-spatial patches for every pixel.

    Output shape:
        (height, width, patch_height, patch_width, spectral_bands)
    """
    patch_height, patch_width = patch_size
    pad_y = (patch_height - 1) // 2
    pad_x = (patch_width - 1) // 2

    padded = np.pad(
        spectrum,
        ((pad_y, pad_y), (pad_x, pad_x), (0, 0)),
        mode="edge",
    )

    height, width, bands = spectrum.shape
    patches = sk_image.extract_patches_2d(
        padded,
        patch_size=(patch_height, patch_width),
        max_patches=height * width,
        random_state=RANDOM_STATE,
    )
    return patches.reshape(height, width, patch_height, patch_width, bands)


def prepare_3d_npz(
    data_dir: str | Path = "data",
    output_dir: str | Path = "data_3d_npz",
    patch_size: tuple[int, int] = (3, 3),
) -> None:
    """Create .npz files containing spectral-spatial patches."""
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dat_paths = sorted(data_dir.glob("*.dat"))
    if not dat_paths:
        raise FileNotFoundError(f"No .dat files found in {data_dir}")

    for dat_path in dat_paths:
        spectrum = read_cube(dat_path)
        mask = load_binary_mask(mask_path_for_dat(dat_path))

        positive_idx = np.where(mask >= 128)
        negative_idx = np.where(mask < 128)

        patches = extract_3d_patches(spectrum, patch_size=patch_size)

        pos_patches = patches[positive_idx[0], positive_idx[1], :, :, :]
        neg_patches = patches[negative_idx[0], negative_idx[1], :, :, :]

        X = np.concatenate([pos_patches, neg_patches], axis=0).astype(np.float32)
        y = np.concatenate([
            np.ones(len(pos_patches), dtype=np.int32),
            np.zeros(len(neg_patches), dtype=np.int32),
        ])

        coordinates = np.vstack(
            [
                np.vstack((positive_idx[1], positive_idx[0])).T,
                np.vstack((negative_idx[1], negative_idx[0])).T,
            ]
        ).astype(np.int32)

        patient_names = np.array([dat_path.name] * len(y), dtype=object)

        output_path = output_dir / f"{dat_path.stem}_3d.npz"
        np.savez_compressed(
            output_path,
            X=X,
            y=y,
            patient_names=patient_names,
            coordinates=coordinates,
        )
        print(f"Saved {output_path} | X={X.shape} | y={y.shape}")


def minmax_scale_3d(train_X: np.ndarray, test_X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scale 3D patch data using only training-set statistics."""
    train_min = np.min(train_X, axis=0, keepdims=True)
    train_max = np.max(train_X, axis=0, keepdims=True)
    denom = train_max - train_min + 1e-8
    return (train_X - train_min) / denom, (test_X - train_min) / denom


def build_conv3d_model(patch_shape: Sequence[int], learning_rate: float = 1e-3) -> keras.Model:
    """Build a compact 3D CNN for spectral-spatial HSI patches."""
    model = keras.Sequential(
        [
            layers.Input(shape=tuple(patch_shape)),
            layers.Conv3D(filters=4, kernel_size=(3, 3, 7), activation="relu"),
            layers.MaxPooling3D(pool_size=(1, 1, 2)),
            layers.Conv3D(filters=8, kernel_size=(1, 1, 5), activation="relu"),
            layers.MaxPooling3D(pool_size=(1, 1, 2)),
            layers.Flatten(),
            layers.Dense(16, activation="relu"),
            layers.Dense(1, activation="sigmoid"),
        ],
        name="conv3d_hsi_classifier",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[keras.metrics.BinaryAccuracy(name="accuracy"), keras.metrics.AUC(name="auc")],
    )
    return model


def save_test_npz(
    output_path: str | Path,
    X: np.ndarray,
    y: np.ndarray,
    patient_names: np.ndarray,
    coordinates: np.ndarray,
) -> None:
    """Save a test dataset for later evaluation."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        X=X,
        y=y,
        patient_names=patient_names,
        coordinates=coordinates,
    )


def save_metrics(metrics: ClassificationMetrics, output_path: str | Path) -> None:
    """Save metrics as JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(asdict(metrics), indent=2), encoding="utf-8")


def train_spectral_model(
    model_type: Literal["fc", "conv1d"],
    npz_pattern: str = "data_npz/*.npz",
    epochs: int = 5,
    batch_size: int = 512,
    threshold: float = 0.5,
) -> ClassificationMetrics:
    """Train either the fully connected model or the 1D CNN."""
    X, y, patient_names, coordinates = load_npz_dataset(npz_pattern)
    train_X, train_y, test_X, test_y, train_patient, test_patient, train_coordinates, test_coordinates, _ = split_and_scale(
        X, y, patient_names, coordinates
    )

    if model_type == "fc":
        model = build_fully_connected_model(train_X.shape[1])
        model_input_train = train_X
        model_input_test = test_X
    elif model_type == "conv1d":
        model = build_conv1d_model(train_X.shape[1])
        model_input_train = np.expand_dims(train_X, axis=-1)
        model_input_test = np.expand_dims(test_X, axis=-1)
    else:
        raise ValueError("model_type must be 'fc' or 'conv1d'.")

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_auc",
            mode="max",
            patience=2,
            restore_best_weights=True,
        )
    ]

    model.fit(
        model_input_train,
        train_y,
        validation_data=(model_input_test, test_y),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    probabilities = model.predict(model_input_test, verbose=0).ravel()
    results = compute_metrics(test_y, probabilities, threshold=threshold)

    Path("models").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)

    model.save(Path("models") / f"{model_type}_model.keras")
    save_test_npz(
        Path("preprocessed_data") / f"{model_type}_test_data.npz",
        test_X,
        test_y,
        test_patient,
        test_coordinates,
    )
    np.savez_compressed(
        Path("results") / f"{model_type}_predictions.npz",
        y_true=test_y,
        y_probability=probabilities,
        patient_names=test_patient,
        coordinates=test_coordinates,
    )
    save_metrics(results, Path("results") / f"{model_type}_metrics.json")
    return results


def train_conv3d_model(
    npz_pattern: str = "data_3d_npz/*.npz",
    epochs: int = 3,
    batch_size: int = 256,
    threshold: float = 0.5,
) -> ClassificationMetrics:
    """Train the 3D CNN using spectral-spatial patch datasets."""
    X, y, patient_names, coordinates = load_npz_dataset(npz_pattern)

    train_X, train_y, test_X, test_y, train_patient, test_patient, train_coordinates, test_coordinates = train_test_split(
        X,
        y,
        patient_names,
        coordinates,
        test_size=0.1,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    train_X, test_X = minmax_scale_3d(train_X, test_X)
    train_X = np.expand_dims(train_X, axis=-1)
    test_X = np.expand_dims(test_X, axis=-1)

    model = build_conv3d_model(train_X.shape[1:])

    model.fit(
        train_X,
        train_y,
        validation_data=(test_X, test_y),
        epochs=epochs,
        batch_size=batch_size,
        verbose=1,
    )

    probabilities = model.predict(test_X, verbose=0).ravel()
    results = compute_metrics(test_y, probabilities, threshold=threshold)

    Path("models").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    Path("preprocessed_data").mkdir(exist_ok=True)

    model.save(Path("models") / "conv3d_model.keras")
    save_test_npz(
        Path("preprocessed_data") / "conv3d_test_data.npz",
        test_X,
        test_y,
        test_patient,
        test_coordinates,
    )
    np.savez_compressed(
        Path("results") / "conv3d_predictions.npz",
        y_true=test_y,
        y_probability=probabilities,
        patient_names=test_patient,
        coordinates=test_coordinates,
    )
    save_metrics(results, Path("results") / "conv3d_metrics.json")
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HSI neural network classification pipeline.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("prepare-2d", help="Convert .dat cubes and masks into 2D spectral .npz files.")
    subparsers.add_parser("prepare-3d", help="Convert .dat cubes and masks into 3D spectral-spatial patch .npz files.")

    train_fc = subparsers.add_parser("train-fc", help="Train the fully connected neural network.")
    train_fc.add_argument("--epochs", type=int, default=5)
    train_fc.add_argument("--batch-size", type=int, default=512)
    train_fc.add_argument("--threshold", type=float, default=0.5)

    train_conv1d = subparsers.add_parser("train-conv1d", help="Train the 1D convolutional neural network.")
    train_conv1d.add_argument("--epochs", type=int, default=5)
    train_conv1d.add_argument("--batch-size", type=int, default=512)
    train_conv1d.add_argument("--threshold", type=float, default=0.5)

    train_conv3d = subparsers.add_parser("train-conv3d", help="Train the 3D convolutional neural network.")
    train_conv3d.add_argument("--epochs", type=int, default=3)
    train_conv3d.add_argument("--batch-size", type=int, default=256)
    train_conv3d.add_argument("--threshold", type=float, default=0.5)

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.command == "prepare-2d":
        prepare_2d_npz()
    elif args.command == "prepare-3d":
        prepare_3d_npz()
    elif args.command == "train-fc":
        results = train_spectral_model("fc", epochs=args.epochs, batch_size=args.batch_size, threshold=args.threshold)
        print(results)
    elif args.command == "train-conv1d":
        results = train_spectral_model("conv1d", epochs=args.epochs, batch_size=args.batch_size, threshold=args.threshold)
        print(results)
    elif args.command == "train-conv3d":
        results = train_conv3d_model(epochs=args.epochs, batch_size=args.batch_size, threshold=args.threshold)
        print(results)


if __name__ == "__main__":
    main()
