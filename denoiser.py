"""Lightweight CNN image denoising pipeline for MNIST digits."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

TRAIN_SAMPLES = 5000
TEST_SAMPLES = 1000
DEFAULT_NOISE_STD = 0.4
IMAGE_SHAPE = (28, 28, 1)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "saved_model"
MODEL_PATH = MODEL_DIR / "denoising_cnn.keras"
METRICS_PATH = MODEL_DIR / "test_metrics.json"


def _configure_tensorflow_dll_path() -> None:
    """Register TensorFlow's DLL directory on Windows when supported."""
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return
    spec = importlib.util.find_spec("tensorflow")
    if spec is None or not spec.origin:
        return
    tf_python_dir = Path(spec.origin).resolve().parent / "python"
    if tf_python_dir.is_dir():
        os.add_dll_directory(str(tf_python_dir))


_configure_tensorflow_dll_path()
import tensorflow as tf  # noqa: E402


def load_mnist_data(
    train_count: int = TRAIN_SAMPLES,
    test_count: int = TEST_SAMPLES,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Download MNIST via Keras, slice train/test subsets, and normalize to [0, 1]."""
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    x_train = x_train[:train_count].astype(np.float32) / 255.0
    y_train = y_train[:train_count]
    x_test = x_test[:test_count].astype(np.float32) / 255.0
    y_test = y_test[:test_count]

    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)
    return (x_train, y_train), (x_test, y_test)


def add_gaussian_noise(
    images: np.ndarray,
    noise_std: float = DEFAULT_NOISE_STD,
    seed: int | None = None,
) -> np.ndarray:
    """Add zero-mean Gaussian noise to normalized images and clip to [0, 1]."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=noise_std, size=images.shape).astype(np.float32)
    noisy = np.clip(images + noise, 0.0, 1.0)
    return noisy.astype(np.float32)


def build_denoising_cnn(input_shape: tuple[int, int, int] = IMAGE_SHAPE) -> tf.keras.Model:
    """Build and compile a lightweight CNN for image denoising."""
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=input_shape),
            tf.keras.layers.Conv2D(32, (3, 3), padding="same"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.LeakyReLU(negative_slope=0.1),
            tf.keras.layers.MaxPooling2D((2, 2), padding="same"),
            tf.keras.layers.Conv2D(64, (3, 3), padding="same"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.LeakyReLU(negative_slope=0.1),
            tf.keras.layers.UpSampling2D((2, 2)),
            tf.keras.layers.Conv2D(32, (3, 3), padding="same"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.LeakyReLU(negative_slope=0.1),
            tf.keras.layers.Conv2D(1, (3, 3), activation="sigmoid", padding="same"),
        ],
        name="small_denoising_cnn",
    )
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss="mse")
    return model


def compute_mse_psnr(clean: np.ndarray, estimate: np.ndarray) -> tuple[float, float]:
    """Compute Mean Squared Error (MSE) and Peak Signal-to-Noise Ratio (PSNR in dB)."""
    clean_f = clean.astype(np.float32)
    est_f = estimate.astype(np.float32)
    mse = float(np.mean((clean_f - est_f) ** 2))
    if mse <= 1e-12:
        return mse, float("inf")
    psnr = float(10.0 * np.log10(1.0 / mse))
    return mse, psnr


def evaluate_model(
    model: tf.keras.Model,
    clean_images: np.ndarray,
    noisy_images: np.ndarray,
) -> dict[str, float]:
    """Evaluate a trained model using MSE and PSNR on a dataset split."""
    denoised = np.clip(model.predict(noisy_images, batch_size=128, verbose=0), 0.0, 1.0)
    denoised_mse, denoised_psnr = compute_mse_psnr(clean_images, denoised)
    noisy_mse, noisy_psnr = compute_mse_psnr(clean_images, noisy_images)
    return {
        "denoised_mse": denoised_mse,
        "denoised_psnr": denoised_psnr,
        "noisy_mse": noisy_mse,
        "noisy_psnr": noisy_psnr,
        "test_samples": float(len(clean_images)),
    }


def train_and_save_model(
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
    epochs: int = 12,
    batch_size: int = 64,
    noise_std: float = DEFAULT_NOISE_STD,
    seed: int = 42,
) -> tuple[tf.keras.Model, dict[str, float]]:
    """Train the lightweight CNN on 5,000 MNIST images, evaluate on 1,000, and save."""
    tf.keras.utils.set_random_seed(seed)
    (x_train, _), (x_test, _) = load_mnist_data(TRAIN_SAMPLES, TEST_SAMPLES)

    noisy_train = add_gaussian_noise(x_train, noise_std=noise_std, seed=seed)
    noisy_test = add_gaussian_noise(x_test, noise_std=noise_std, seed=seed + 1)

    model = build_denoising_cnn()
    model.fit(
        noisy_train,
        x_train,
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        validation_data=(noisy_test, x_test),
        verbose=1,
    )

    metrics = evaluate_model(model, x_test, noisy_test)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return model, metrics


def load_or_train_model(
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
) -> tuple[tf.keras.Model, dict[str, float]]:
    """Load the saved denoising CNN if present; otherwise train and save it."""
    if model_path.exists():
        model = tf.keras.models.load_model(model_path)
        if metrics_path.exists():
            metrics: dict[str, Any] = json.loads(metrics_path.read_text(encoding="utf-8"))
            return model, {k: float(v) for k, v in metrics.items()}
        (_, _), (x_test, _) = load_mnist_data(TRAIN_SAMPLES, TEST_SAMPLES)
        noisy_test = add_gaussian_noise(x_test, noise_std=DEFAULT_NOISE_STD, seed=43)
        metrics = evaluate_model(model, x_test, noisy_test)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        return model, metrics

    return train_and_save_model(model_path=model_path, metrics_path=metrics_path)


def denoise_single_image(model: tf.keras.Model, noisy_image: np.ndarray) -> np.ndarray:
    """Denoise a single normalized (28, 28, 1) image and clip output to [0, 1]."""
    batch = np.expand_dims(noisy_image.astype(np.float32), axis=0)
    prediction = model.predict(batch, verbose=0)[0]
    return np.clip(prediction, 0.0, 1.0).astype(np.float32)


if __name__ == "__main__":
    trained_model, eval_metrics = train_and_save_model()
    print("Model saved to:", MODEL_PATH)
    print(
        f"Test Set Evaluation ({int(eval_metrics['test_samples'])} images) -> "
        f"Noisy MSE: {eval_metrics['noisy_mse']:.4f}, "
        f"Noisy PSNR: {eval_metrics['noisy_psnr']:.2f} dB | "
        f"Denoised MSE: {eval_metrics['denoised_mse']:.4f}, "
        f"Denoised PSNR: {eval_metrics['denoised_psnr']:.2f} dB"
    )
