"""Single-page Streamlit application for Image Denoising Using CNN."""

from __future__ import annotations

import numpy as np
from PIL import Image
import streamlit as st

from denoiser import (
    TEST_SAMPLES,
    TRAIN_SAMPLES,
    add_gaussian_noise,
    compute_mse_psnr,
    denoise_single_image,
    load_mnist_data,
    load_or_train_model,
)

st.set_page_config(
    page_title="Image Denoising Using CNN",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        /* Enforce white background, black text, no gradients, no sidebar, no decorations */
        html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stHeader"] {
            background-color: #FFFFFF !important;
            color: #000000 !important;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif !important;
        }

        [data-testid="stSidebar"],
        [data-testid="collapsedControl"],
        [data-testid="stSidebarNav"],
        [data-testid="stDecoration"],
        [data-testid="stToolbar"],
        #MainMenu,
        footer {
            display: none !important;
        }

        .block-container {
            max-width: 780px !important;
            padding-top: 2.5rem !important;
            padding-bottom: 2.5rem !important;
        }

        h1, h2, h3, p, label, span, div {
            color: #000000;
        }

        .app-title {
            font-size: 2rem;
            font-weight: 700;
            line-height: 1.2;
            margin: 0 0 0.5rem 0;
            color: #000000;
        }

        .app-desc {
            font-size: 0.98rem;
            line-height: 1.55;
            margin: 0 0 1.75rem 0;
            color: #000000;
        }

        .col-heading {
            font-size: 0.95rem;
            font-weight: 600;
            margin: 0.25rem 0 0.6rem 0;
            color: #000000;
        }

        .placeholder-note {
            font-size: 0.88rem;
            line-height: 1.45;
            padding: 2.5rem 0.5rem;
            text-align: center;
            color: #000000;
            border: 1px solid #E5E7EB;
        }

        .metrics-heading {
            font-size: 1rem;
            font-weight: 600;
            margin: 1.5rem 0 0.5rem 0;
            color: #000000;
        }

        .metrics-line {
            font-size: 0.95rem;
            line-height: 1.7;
            margin: 0;
            color: #000000;
        }

        /* Selectbox styling on white background */
        div[data-baseweb="select"] > div {
            background-color: #FFFFFF !important;
            color: #000000 !important;
            border: 1px solid #D1D5DB !important;
            border-radius: 6px !important;
        }

        div[data-baseweb="popover"] ul {
            background-color: #FFFFFF !important;
            color: #000000 !important;
        }

        /* Solid blue buttons with white text and no gradients */
        div.stButton > button,
        div.stButton > button:focus,
        div.stButton > button:active {
            background-color: #2563EB !important;
            background-image: none !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 6px !important;
            padding: 0.55rem 1.2rem !important;
            font-size: 0.95rem !important;
            font-weight: 500 !important;
            box-shadow: none !important;
        }

        div.stButton > button:hover {
            background-color: #1D4ED8 !important;
            color: #FFFFFF !important;
        }

        div.stButton > button p,
        div.stButton > button span {
            color: #FFFFFF !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading denoising CNN model...")
def get_model_and_metrics():
    """Load the saved CNN model (or train it automatically on first run)."""
    return load_or_train_model()


@st.cache_data(show_spinner="Loading MNIST test samples...")
def get_test_samples() -> tuple[np.ndarray, np.ndarray]:
    """Load normalized MNIST test images and digit labels."""
    (_, _), (x_test, y_test) = load_mnist_data(TRAIN_SAMPLES, TEST_SAMPLES)
    return x_test, y_test


def to_display_image(image_array: np.ndarray, size: int = 224) -> Image.Image:
    """Convert a normalized (28, 28, 1) float array to a crisp grayscale PIL Image."""
    uint8_img = np.clip(image_array.squeeze() * 255.0, 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(uint8_img, mode="L")
    return pil_img.resize((size, size), Image.Resampling.NEAREST)


def main() -> None:
    """Render the single-page Image Denoising Using CNN interface."""
    st.markdown('<h1 class="app-title">Image Denoising Using CNN</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="app-desc">'
        "A lightweight Convolutional Neural Network trained on 5,000 normalized MNIST images "
        "to remove Gaussian noise and restore clean digits."
        "</p>",
        unsafe_allow_html=True,
    )

    model, test_metrics = get_model_and_metrics()
    x_test, y_test = get_test_samples()

    selected_idx = st.selectbox(
        "Select Sample Image",
        options=list(range(len(x_test))),
        format_func=lambda idx: f"Sample {idx + 1} (Digit {int(y_test[idx])})",
    )

    if st.session_state.get("last_idx") != selected_idx:
        st.session_state.last_idx = selected_idx
        st.session_state.noisy_image = None
        st.session_state.denoised_image = None

    original_image = x_test[selected_idx]

    btn_col1, btn_col2, _ = st.columns([1, 1, 2], gap="small")
    with btn_col1:
        generate_clicked = st.button("Generate Noise", width="stretch")
    with btn_col2:
        denoise_clicked = st.button("Denoise Image", width="stretch")

    if generate_clicked:
        st.session_state.noisy_image = add_gaussian_noise(original_image)
        st.session_state.denoised_image = None

    if denoise_clicked:
        if st.session_state.get("noisy_image") is None:
            st.session_state.noisy_image = add_gaussian_noise(original_image)
        st.session_state.denoised_image = denoise_single_image(
            model, st.session_state.noisy_image
        )

    noisy_image = st.session_state.get("noisy_image")
    denoised_image = st.session_state.get("denoised_image")

    st.write("")
    col_orig, col_noisy, col_denoised = st.columns(3, gap="large")

    with col_orig:
        st.markdown('<p class="col-heading">Original</p>', unsafe_allow_html=True)
        st.image(to_display_image(original_image), width="stretch")

    with col_noisy:
        st.markdown('<p class="col-heading">Noisy</p>', unsafe_allow_html=True)
        if noisy_image is not None:
            st.image(to_display_image(noisy_image), width="stretch")
        else:
            st.markdown(
                '<div class="placeholder-note">Click "Generate Noise" to add Gaussian noise.</div>',
                unsafe_allow_html=True,
            )

    with col_denoised:
        st.markdown('<p class="col-heading">Denoised</p>', unsafe_allow_html=True)
        if denoised_image is not None:
            st.image(to_display_image(denoised_image), width="stretch")
        else:
            st.markdown(
                '<div class="placeholder-note">Click "Denoise Image" to run the CNN.</div>',
                unsafe_allow_html=True,
            )

    st.markdown('<p class="metrics-heading">Evaluation Metrics</p>', unsafe_allow_html=True)
    if denoised_image is not None and noisy_image is not None:
        noisy_mse, noisy_psnr = compute_mse_psnr(original_image, noisy_image)
        denoised_mse, denoised_psnr = compute_mse_psnr(original_image, denoised_image)
        st.markdown(
            f'<p class="metrics-line">'
            f"<strong>Selected Image (Denoised):</strong> MSE = {denoised_mse:.4f} &nbsp;|&nbsp; PSNR = {denoised_psnr:.2f} dB<br>"
            f"<strong>Selected Image (Noisy Input):</strong> MSE = {noisy_mse:.4f} &nbsp;|&nbsp; PSNR = {noisy_psnr:.2f} dB"
            f"</p>",
            unsafe_allow_html=True,
        )
    elif noisy_image is not None:
        noisy_mse, noisy_psnr = compute_mse_psnr(original_image, noisy_image)
        st.markdown(
            f'<p class="metrics-line">'
            f"<strong>Selected Image (Noisy Input):</strong> MSE = {noisy_mse:.4f} &nbsp;|&nbsp; PSNR = {noisy_psnr:.2f} dB"
            f"</p>",
            unsafe_allow_html=True,
        )

    st.markdown(
        f'<p class="metrics-line">'
        f"<strong>Test Set (1,000 Images):</strong> "
        f"MSE = {test_metrics['denoised_mse']:.4f} &nbsp;|&nbsp; "
        f"PSNR = {test_metrics['denoised_psnr']:.2f} dB"
        f"</p>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
