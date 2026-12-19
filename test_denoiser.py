"""Verification tests for the CNN image denoising pipeline and Streamlit app."""

from __future__ import annotations

import numpy as np
from streamlit.testing.v1 import AppTest

from denoiser import (
    MODEL_PATH,
    TEST_SAMPLES,
    TRAIN_SAMPLES,
    add_gaussian_noise,
    compute_mse_psnr,
    denoise_single_image,
    load_mnist_data,
    load_or_train_model,
)


def test_mnist_shapes_and_normalization() -> None:
    (x_train, y_train), (x_test, y_test) = load_mnist_data()
    assert x_train.shape == (TRAIN_SAMPLES, 28, 28, 1)
    assert y_train.shape == (TRAIN_SAMPLES,)
    assert x_test.shape == (TEST_SAMPLES, 28, 28, 1)
    assert y_test.shape == (TEST_SAMPLES,)
    assert x_train.dtype == np.float32
    assert 0.0 <= float(x_train.min()) <= float(x_train.max()) <= 1.0
    assert 0.0 <= float(x_test.min()) <= float(x_test.max()) <= 1.0


def test_saved_model_denoises_effectively() -> None:
    assert MODEL_PATH.exists(), "Saved model file should exist."
    model, metrics = load_or_train_model()
    assert metrics["denoised_mse"] < metrics["noisy_mse"]
    assert metrics["denoised_psnr"] > metrics["noisy_psnr"]

    (_, _), (x_test, _) = load_mnist_data()
    clean = x_test[0]
    noisy = add_gaussian_noise(clean, seed=123)
    denoised = denoise_single_image(model, noisy)

    assert denoised.shape == (28, 28, 1)
    assert 0.0 <= float(denoised.min()) <= float(denoised.max()) <= 1.0

    noisy_mse, noisy_psnr = compute_mse_psnr(clean, noisy)
    denoised_mse, denoised_psnr = compute_mse_psnr(clean, denoised)
    assert denoised_mse < noisy_mse
    assert denoised_psnr > noisy_psnr


def test_streamlit_single_page_flow() -> None:
    at = AppTest.from_file("app.py", default_timeout=30).run()
    assert not at.exception

    button_labels = [btn.label for btn in at.button]
    assert button_labels == ["Generate Noise", "Denoise Image"]
    assert len(at.selectbox) == 1

    # Click Generate Noise
    at.button[0].click().run()
    assert not at.exception
    assert at.session_state["noisy_image"] is not None
    assert at.session_state["denoised_image"] is None

    # Click Denoise Image
    at.button[1].click().run()
    assert not at.exception
    assert at.session_state["denoised_image"] is not None

    rendered_markdown = "\n".join(m.value for m in at.markdown)
    assert "Image Denoising Using CNN" in rendered_markdown
    assert "Selected Image (Denoised):" in rendered_markdown
    assert "PSNR =" in rendered_markdown
    assert "MSE =" in rendered_markdown
