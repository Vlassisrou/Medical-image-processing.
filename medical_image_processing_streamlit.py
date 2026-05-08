# -*- coding: utf-8 -*-
"""
Medical image processing - Streamlit web application

Requirements:
    pip install streamlit numpy matplotlib pillow scipy scikit-image pydicom streamlit-image-coordinates

Run:
    streamlit run medical_image_processing_streamlit.py

Notes:
    - Supports DICOM, BMP, JPG/JPEG, PNG, TIF/TIFF.
    - All displayed images are normalized/clipped to grayscale range 0-255.
    - Each displayed image/plot has its own download button.
    - The 50x50 zoom box is implemented as an interactive click-based zoom helper.
      Install streamlit-image-coordinates for image-coordinate capture.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, List
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image
from scipy import signal
from skimage import exposure
from skimage.transform import radon, iradon, iradon_sart
import cv2
try:
    import pydicom
except Exception:  # pragma: no cover
    pydicom = None

try:
    from streamlit_image_coordinates import streamlit_image_coordinates
except Exception:  # pragma: no cover
    streamlit_image_coordinates = None


TONES = 256
IMAGE_DEPTH = 255
SUPPORTED_TYPES = ["dcm", "dicom", "bmp", "jpg", "jpeg", "png", "tif", "tiff"]


# -----------------------------------------------------------------------------
# General utilities
# -----------------------------------------------------------------------------

@dataclass
class DisplayItem:
    title: str
    array: np.ndarray
    kind: str = "image"  # image or plot
    figure: Optional[plt.Figure] = None


def normalize_to_uint8(arr: np.ndarray) -> np.ndarray:
    """Normalize any numeric image to uint8 grayscale 0-255."""
    x = np.asarray(arr, dtype=np.float64)
    x = np.nan_to_num(x, nan=0.0, posinf=255.0, neginf=0.0)
    mn = float(np.min(x))
    mx = float(np.max(x))
    if mx <= mn:
        return np.zeros(x.shape, dtype=np.uint8)
    x = (x - mn) * 255.0 / (mx - mn)
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def clip_to_uint8(arr: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(np.asarray(arr, dtype=np.float64), nan=0.0, posinf=255.0, neginf=0.0)
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def rgb_to_gray(im: np.ndarray) -> np.ndarray:
    im = np.asarray(im, dtype=np.float64)
    if im.ndim == 3:
        if im.shape[-1] == 4:
            im = im[..., :3]
        return 0.2989 * im[..., 0] + 0.5870 * im[..., 1] + 0.1140 * im[..., 2]
    return im


def read_uploaded_image(uploaded_file) -> np.ndarray:
    name = uploaded_file.name.lower()
    ext = name.split(".")[-1]
    data = uploaded_file.getvalue()

    if ext in {"dcm", "dicom"}:
        if pydicom is None:
            raise RuntimeError("pydicom is not installed. Install it with: pip install pydicom")
        ds = pydicom.dcmread(io.BytesIO(data), force=True)
        im = ds.pixel_array.astype(np.float64)
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        im = im * slope + intercept
    else:
        pil = Image.open(io.BytesIO(data))
        im = np.asarray(pil)
        im = rgb_to_gray(im)
        # Many matplotlib/PIL paths may return 0-1 floats or uint16 tiffs.
        im = np.asarray(im, dtype=np.float64)

    return normalize_to_uint8(im)


def image_to_png_bytes(arr: np.ndarray) -> bytes:
    img = Image.fromarray(clip_to_uint8(arr), mode="L")
    bio = io.BytesIO()
    img.save(bio, format="PNG")
    return bio.getvalue()


def figure_to_png_bytes(fig: plt.Figure) -> bytes:
    bio = io.BytesIO()
    fig.savefig(bio, format="png", dpi=300, bbox_inches="tight")
    return bio.getvalue()


def make_plot_figure(
    x: np.ndarray,
    title: str,
    xlabel: str = "",
    ylabel: str = "",
    figsize=(5, 4)
    ) -> plt.Figure:

    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(x)

    ax.set_title(title)

    ax.grid(True)

    if xlabel:
        ax.set_xlabel(xlabel)

    if ylabel:
        ax.set_ylabel(ylabel)

    fig.tight_layout()

    return fig


def make_hist_figure(data: np.ndarray, title: str, normalized: bool = False, cdf: bool = False) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5, 4))
    hist, bins = np.histogram(clip_to_uint8(data).flatten(), bins=256, range=[0, 256])
    y = hist / max(hist.max(), 1) if normalized else hist
    ax.stem(np.arange(256), y, markerfmt=" ", basefmt=" ")
    if cdf:
        cdf_values = hist.cumsum()
        cdf_values = cdf_values * max(y.max(), 1) / max(cdf_values.max(), 1)
        ax.plot(cdf_values)
        ax.legend(["cdf", "histogram"], loc="best")
    ax.set_title(title)
    ax.grid(True)
    fig.tight_layout()
    return fig


def display_image_with_download(item: DisplayItem,key: str,enable_zoom: bool = True,use_plot_width: bool = True) -> None:
    st.markdown(f"**{item.title}**")

    # =========================================
    # PLOTS
    # =========================================

    if item.kind == "plot" and item.figure is not None:

        st.pyplot(
            item.figure,
            use_container_width=use_plot_width,
            clear_figure=True
        )

        st.download_button(
            label=f"Download {item.title}",
            data=figure_to_png_bytes(item.figure),
            file_name=f"{safe_filename(item.title)}.png",
            mime="image/png",
            key=f"download_plot_{key}",
        )

        return

    # =========================================
    # IMAGES
    # =========================================

    if item.array is None:
        st.error(f"Image '{item.title}' is empty.")
        return

    arr = clip_to_uint8(item.array)
    # safety check
    if arr.ndim == 0:
        st.error(f"Invalid image format for {item.title}")
        return

    # convert grayscale properly
    if arr.ndim == 2:
        pil_img = Image.fromarray(arr.astype(np.uint8), mode="L")

    # convert RGB properly
    elif arr.ndim == 3:
        pil_img = Image.fromarray(arr.astype(np.uint8))

    else:
        st.error(f"Unsupported image dimensions: {arr.shape}")
        return
    st.image(pil_img,width=400)


    st.download_button(
        label=f"Download {item.title}",
        data=image_to_png_bytes(arr),
        file_name=f"{safe_filename(item.title)}.png",
        mime="image/png",
        key=f"download_image_{key}",
    )

    if enable_zoom and False:
        with st.expander(f"50x50 zoom area - {item.title}", expanded=False):
            st.caption("Click on the image to move the 50x50 zoom area. The selected region is shown at 2x zoom.")
            if streamlit_image_coordinates is None:
                st.info("Install streamlit-image-coordinates to activate mouse-based zoom: pip install streamlit-image-coordinates")
            else:
                coords = streamlit_image_coordinates(Image.fromarray(arr), key=f"coords_{key}")
                h, w = arr.shape[:2]
                if coords is None:
                    cx, cy = w // 2, h // 2
                else:
                    cx, cy = int(coords["x"]), int(coords["y"])
                half = 25
                x1, x2 = max(0, cx - half), min(w, cx + half)
                y1, y2 = max(0, cy - half), min(h, cy + half)
                crop = arr[y1:y2, x1:x2]
                if crop.size:
                    zoom = Image.fromarray(crop).resize((crop.shape[1] * 2, crop.shape[0] * 2), Image.Resampling.NEAREST)
                    st.image(zoom, caption=f"2x zoom | x={cx}, y={cy}, area={x2-x1}x{y2-y1}")


def safe_filename(text: str) -> str:
    out = "".join(ch.lower() if ch.isalnum() else "_" for ch in text.strip())
    while "__" in out:
        out = out.replace("__", "_")
    return out.strip("_") or "image"


def image_info_box(uploaded_file, im: np.ndarray) -> None:
    rows, cols = im.shape[:2]
    with st.container(border=True):
        st.markdown("**Imported image information**")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("File name", uploaded_file.name)
        c2.metric("Image size", f"{cols} × {rows}")
        c3.metric("Minimum gray tone", int(np.min(im)))
        c4.metric("Maximum gray tone", int(np.max(im)))


# -----------------------------------------------------------------------------
# Window display functions
# -----------------------------------------------------------------------------

def optimal_display(im: np.ndarray) -> np.ndarray:
    return normalize_to_uint8(im)


def simple_window(im: np.ndarray, wc: float, ww: float, image_depth: int = 255, tones: int = 256) -> np.ndarray:
    ww = max(float(ww), 1.0)
    vb = min((2.0 * float(wc) + ww) / 2.0, image_depth)
    va = max(vb - ww, 0.0)
    if vb <= va:
        vb = va + 1.0
    out = np.where(im < va, 0, np.where(im > vb, tones - 1, ((tones - 1) * (im - va) / (vb - va))))
    return clip_to_uint8(out)


def broken_window(im: np.ndarray, image_depth: int, tones: int, gray_val: int, im_val: int) -> np.ndarray:
    im = np.asarray(im, dtype=np.float64)
    im_val = max(int(im_val), 1)
    left = (gray_val / im_val) * im
    denom = max(image_depth - (im_val + 1), 1)
    right = (((tones - 1) - (gray_val + 1)) / denom) * (im - (im_val + 1)) + (gray_val + 1)
    return clip_to_uint8(np.where(im <= im_val, left, right))


def double_window(im: np.ndarray, ww1: int, wl1: int, ww2: int, wl2: int, image_depth: int, tones: int) -> np.ndarray:
    im = np.asarray(im, dtype=np.float64)
    half = (tones / 2) - 1
    ve1 = round((2.0 * wl1 + ww1) / 2.0)
    vs1 = ve1 - ww1
    ve2 = round((2.0 * wl2 + ww2) / 2.0)
    vs2 = ve2 - ww2
    if vs2 < ve1:
        new_point = round((vs2 + ve1) / 2.0)
        ve1 = new_point
        vs2 = ve1
    vs1 = max(vs1, 0)
    ve2 = min(ve2, image_depth)
    out = np.zeros_like(im, dtype=np.float64)
    mask1 = (im >= vs1) & (im <= ve1)
    if ve1 != vs1:
        out[mask1] = ((half - 0) / (ve1 - vs1)) * (im[mask1] - vs1)
    out[(im > ve1) & (im < vs2)] = half + 1
    mask2 = (im >= vs2) & (im <= ve2)
    if ve2 != vs2:
        out[mask2] = (((tones - 1) - (half + 1)) / (ve2 - vs2)) * (im[mask2] - vs2) + (half + 1)
    out[im > ve2] = tones - 1
    return clip_to_uint8(out)


def form_plot_function(tones: int, choice: int) -> Tuple[np.ndarray, str]:
    w = np.zeros(tones, dtype=np.float64)
    text = "window"
    for i in range(tones):
        if choice == 5:
            w[i] = tones - i - 1
            text = "inverse"
        elif choice == 6:
            r = 0.05
            w[i] = math.log(1 + r * i)
            text = "logarithmic"
        elif choice == 7:
            c = 128
            w[i] = np.exp(i) ** (1 / c) - 1
            text = "inverse logarithmic"
        elif choice == 8:
            gamma = 0.55
            w[i] = i ** gamma
            text = "power"
        elif choice == 9:
            w[i] = np.sin(2 * np.pi * i / (4 * (tones - 1)))
            text = "sine-window"
        elif choice == 10:
            w[i] = 1 - np.exp(-i / 90)
            text = "exp-window"
        elif choice == 11:
            w[i] = np.cos(2 * np.pi * i / (4 * (tones - 1)))
            text = "cosine-window"
        elif choice == 12:
            w[i] = 1 / (i + 1) ** 0.5
            text = "1/x^2,window"
        elif choice == 13:
            w[i] = 1 / (1 + np.exp((-i + 1) / 70))
            text = "sigmoid,window"
    w = (tones - 1) * ((w - np.min(w)) / max(np.max(w) - np.min(w), 1e-12))
    return np.round(w).astype(np.uint8), text


def nonlinear_window(im: np.ndarray, choice: int) -> Tuple[np.ndarray, np.ndarray, str]:
    w, text = form_plot_function(256, choice)
    base = normalize_to_uint8(im)
    out = w[base]
    return out, w, text


# -----------------------------------------------------------------------------
# Histogram modification functions
# -----------------------------------------------------------------------------

def f_histogram(A: np.ndarray, tones: int = 256) -> np.ndarray:
    B = clip_to_uint8(A)
    h, _ = np.histogram(B.flatten(), bins=tones, range=(0, tones))
    return h.astype(np.float64)


def f_hequalization(A: np.ndarray, tones: int = 256) -> np.ndarray:
    B = clip_to_uint8(A)
    flat = B.flatten()
    order = np.argsort(flat)
    neq = max(int((flat.size) / tones + 0.5), 1)
    az = int(np.fix(flat.size / neq))
    remainder = int(np.remainder(flat.size, neq))
    D = np.zeros(flat.size, dtype=np.float64)
    k = -1
    for i in range(0, neq * az, neq):
        k += 1
        D[i:i + neq] = k
    if remainder > 0:
        D[neq * az:neq * az + remainder] = tones - 1
    L = np.zeros(flat.size, dtype=np.float64)
    L[order] = D[:flat.size]
    return normalize_to_uint8(L.reshape(B.shape))


def cdf_equalization(im: np.ndarray, tones: int = 256) -> np.ndarray:
    B = clip_to_uint8(im)
    hist = f_histogram(B, tones)
    cdf = hist.cumsum()
    cdf_masked = np.ma.masked_equal(cdf, 0)
    cdf_scaled = (cdf_masked - cdf_masked.min()) * (tones - 1) / (cdf_masked.max() - cdf_masked.min())
    cdf_final = np.ma.filled(cdf_scaled, 0).astype(np.uint8)
    return cdf_final[B]


# -----------------------------------------------------------------------------
# Time domain filtering functions
# -----------------------------------------------------------------------------

def salt_pepper_noise(im: np.ndarray) -> np.ndarray:
    r = np.random.ranf(im.shape) < 0.01
    im1 = (1 - r) * im + r * 200
    r = np.random.ranf(im.shape) < 0.1
    im1 = (1 - r) * im1 - r * 200
    return clip_to_uint8(im1)


def conv2(im: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return signal.convolve2d(im, mask, mode="same", boundary="symm")


def kernel_string(kernel: np.ndarray) -> str:
    k = np.asarray(kernel, dtype=int)
    return "(" + ",".join(str(list(row)).replace(" ", "") for row in k) + ")"


# -----------------------------------------------------------------------------
# Frequency domain filtering functions
# -----------------------------------------------------------------------------

def butterworth(N: int, ndegree: int, fco: float, filter_type: int, trans: float) -> Tuple[np.ndarray, str]:
    fh = np.zeros(int(N), dtype=np.float64)
    L = int(round(N / 2 + 1)) if N % 2 == 0 else int(round(N / 2 + 0.5))
    M = int(round(N / 2 + 2)) if N % 2 == 0 else int(round(N / 2 + 1.5))
    fco = max(float(fco), 1e-6)
    if filter_type == 1:
        for k in range(L):
            fh[k] = 1 / (1 + (k / fco) ** (2 * ndegree))
        text = "Butterworth LP"
    elif filter_type == 2:
        for k in range(L):
            fh[k] = 1 / (1 + (fco / (k + 1e-4)) ** (2 * ndegree))
        for k in range(L):
            fh[k] = fh[k + int(trans)] if k < int(N / 2 - trans) else fh[int(N / 2)]
        text = "Butterworth HP"
    elif filter_type == 3:
        d = trans
        for k in range(L):
            fh[k] = 1 / (1 + (fco / (k - d + 1e-4)) ** (2 * ndegree))
        text = "Butterworth BR"
    else:
        d = trans
        enh = 0.001
        fh[:] = enh
        for k in range(L):
            fh[k] = 1 / (1 + ((k - d) / fco) ** (2 * ndegree))
        text = "Butterworth BP"
    for k in range(M - 1, int(N)):
        fh[k] = fh[int(N - k)]
    return fh / max(np.max(fh), 1e-12), text


def exponential_filter(N: int, ndegree: int, fco: float, filter_type: int, trans: float) -> Tuple[np.ndarray, str]:
    fh = np.zeros(int(N), dtype=np.float64)
    L = int(round(N / 2 + 1)) if N % 2 == 0 else int(round(N / 2 + 0.5))
    M = int(round(N / 2 + 2)) if N % 2 == 0 else int(round(N / 2 + 1.5))
    fco = max(float(fco), 1e-6)
    if filter_type == 1:
        for k in range(L):
            fh[k] = np.exp((-np.log(2)) * (k / fco) ** ndegree)
        text = "Exponential LP"
    elif filter_type == 2:
        for k in range(L):
            fh[k] = np.exp((-np.log(2)) * (fco / (k + 1e-4)) ** ndegree)
        for k in range(L):
            fh[k] = fh[k + int(trans)] if k < int(N / 2 - trans) else fh[int(N / 2)]
        text = "Exponential HP"
    elif filter_type == 3:
        d = trans
        for k in range(L):
            fh[k] = np.exp((-np.log(2)) * (fco / (k - d + 1e-5)) ** ndegree)
        text = "Exponential BR"
    else:
        d = trans
        fh[:] = 0.001
        for k in range(L):
            fh[k] = np.exp((-np.log(2)) * ((k - d) / fco) ** ndegree)
        text = "Exponential BP"
    for k in range(M - 1, int(N)):
        fh[k] = fh[int(N - k)]
    return fh / max(np.max(fh), 1e-12), text


def gaussian_filter_1d(N: int, ndegree: int, fco: float, filter_type: int, trans: float) -> Tuple[np.ndarray, str]:
    fh = np.zeros(int(N), dtype=np.float64)
    L = int(round(N / 2 + 1)) if N % 2 == 0 else int(round(N / 2 + 0.5))
    M = int(round(N / 2 + 2)) if N % 2 == 0 else int(round(N / 2 + 1.5))
    fco = max(float(fco), 1e-6)
    if filter_type == 1:
        for k in range(L):
            fh[k] = np.exp(-(k**2 / (2 * fco**2)) ** ndegree)
        text = "Gaussian LP"
    elif filter_type == 2:
        for k in range(L):
            fh[k] = np.exp(-(2 * fco**2 / (k + 1e-4) ** 2) ** ndegree)
        for k in range(L):
            fh[k] = fh[k + int(trans)] if k < int(N / 2 - trans) else fh[int(N / 2)]
        text = "Gaussian HP"
    elif filter_type == 3:
        d = trans
        for k in range(L):
            fh[k] = np.exp(-(2 * fco**2 / (k - d + 1e-5) ** 2) ** ndegree)
        text = "Gaussian BR"
    else:
        d = trans
        fh[:] = 0.001
        for k in range(L):
            fh[k] = np.exp(-((k - d) ** 2 / (2 * fco**2)) ** ndegree)
        text = "Gaussian BP"
    for k in range(M - 1, int(N)):
        fh[k] = fh[int(N - k)]
    return fh / max(np.max(fh), 1e-12), text


def design_2d_filter(im: np.ndarray, fh: np.ndarray) -> np.ndarray:
    y, x = im.shape[:2]
    FH = np.zeros((y, x), dtype=np.float64)
    max_idx = len(fh) - 1
    for k in range(y):
        for m in range(x):
            K = y / 2 - k + 1
            M = x / 2 - m + 1
            ir = int(np.sqrt(K * K + M * M) + 0.5)
            ir = min(max(ir, 0), max_idx)
            FH[k, m] = fh[ir]
    return FH / max(np.max(FH), 1e-12)


def filter_image_frequency(im: np.ndarray, FH: np.ndarray) -> np.ndarray:
    Fim = np.fft.fft2(im)
    Fim1 = Fim * np.fft.fftshift(FH)
    return np.real(np.fft.ifft2(Fim1))


def gaussian_mtf(N: int) -> np.ndarray:
    N = int(N)
    fh = np.zeros(N, dtype=np.float64)
    L = int(round(N / 2 + 1)) if N % 2 == 0 else int(round(N / 2 + 0.5))
    M = int(round(N / 2 + 2)) if N % 2 == 0 else int(round(N / 2 + 1.5))
    sigma = max(L / 2 - 1, 1)
    for k in range(L):
        fh[k] = np.exp(-k**2 / (2 * sigma**2))
    for k in range(M - 1, N):
        fh[k] = fh[int(N - k)]
    return fh / max(np.max(fh), 1e-12)


def add_noise(im: np.ndarray, percent_noise: float = 0.05) -> np.ndarray:
    im1 = np.asarray(im, dtype=np.float64).copy()
    mean_val = np.mean(im1)
    im1 += percent_noise * mean_val * np.random.normal(size=im1.shape)
    return normalize_to_uint8(im1)


def generalized_wiener_filter(fh: np.ndarray, filt_type: int, sigma: float) -> Tuple[np.ndarray, str]:
    sigma = max(float(sigma), 1e-6)
    C = 0.1 / sigma
    if filt_type == 1:
        a, b, text = 1, 0, "Inverse Filter"
    elif filt_type == 2:
        a, b, text = 0, 1, "Wiener Filter"
    else:
        a, b, text = 0.5, 1, "Power Filter"
    fhh = np.zeros(len(fh), dtype=np.float64)
    for k in range(len(fh)):
        denom = max(fh[k], C)
        fhh[k] = (fh[k] ** 2 / ((fh[k] ** 2 + b * C))) ** (1 - a) / denom
    return fhh / max(np.max(fhh), 1e-12), text


# -----------------------------------------------------------------------------
# Rendering layouts
# -----------------------------------------------------------------------------

def render_two_images(items: List[DisplayItem], base_key: str) -> None:
    cols = st.columns(2)
    for i, item in enumerate(items[:2]):
        with cols[i]:
            display_image_with_download(item, f"{base_key}_{i}")
    for j, item in enumerate(items[2:], start=2):
        display_image_with_download(item, f"{base_key}_{j}", enable_zoom=False)


def render_three_images_with_window(
    original: np.ndarray,
    processed: np.ndarray,
    title: str,
    base_key: str,
    default_wc: int = 130,
    default_ww: int = 170) -> None:

    # windowed image
    wc = st.session_state.get(f"wc_{base_key}", default_wc)
    ww = st.session_state.get(f"ww_{base_key}", default_ww)

    windowed = simple_window(processed, wc, ww)

    # 3 στήλες με κενά ανάμεσα
    left_space, c1, mid_space1, c2, mid_space2, c3, right_space = st.columns(
        [0.2, 1, 0.15, 1, 0.15, 1, 0.2]
    )

    # Original
    with c1:
        display_image_with_download(
            DisplayItem("Original image", original),
            f"{base_key}_original"
        )

    # Processed
    with c2:
        display_image_with_download(
            DisplayItem(title, processed),
            f"{base_key}_processed"
        )

    # Windowed
    with c3:

        display_image_with_download(
            DisplayItem(
                "Processed image with simple window",
                windowed
            ),
            f"{base_key}_windowed"
        )

        # sliders ΚΑΤΩ από την εικόνα
        wc = st.slider(
            "WC",
            0,
            255,
            int(default_wc),
            key=f"wc_{base_key}"
        )

        ww = st.slider(
            "WW",
            1,
            255,
            int(default_ww),
            key=f"ww_{base_key}"
        )

def apply_window(image, center, width):

    img = image.astype(np.float32)

    low = center - width / 2
    high = center + width / 2

    img = (img - low) / (high - low)

    img = np.clip(img, 0, 1)

    return (img * 255).astype(np.uint8)
# -----------------------------------------------------------------------------
# Application
# -----------------------------------------------------------------------------

st.set_page_config(page_title="Medical image processing", layout="wide")

st.title("Medical image processing")
st.caption(
    "Medical image processing using window imaging, histogram modification, spatial and frequency filtering, "
    "as well as tomographic image reconstruction."
)

uploaded_file = st.file_uploader(
    "Upload an image",
    type=SUPPORTED_TYPES,
    help="Supported formats: DICOM, BMP, JPG, PNG, TIF.",
)

if uploaded_file is None:
    st.info("Upload a DICOM, BMP, JPG, PNG, or TIF image to begin.")
    st.stop()

im = None

try:
    im = read_uploaded_image(uploaded_file)

except Exception as exc:
    st.error(f"Could not read the uploaded image: {exc}")
    st.stop()

if im is None:
    st.error("Image could not be loaded.")
    st.stop()

if im is not None:
    image_info_box(uploaded_file, im)
else:
    st.error("Image could not be loaded.")
    st.stop()

with st.container(border=True):
    category = st.selectbox(
        "Image processing category",
        [
            "Window display",
            "Image histogram modification",
            "Time domain filtering",
            "Frequency domain filtering",
            "Tomographic image reconstruction",
        ],
    )

# 1. Window display
if category == "Window display":
    with st.container(border=True):
        window = st.selectbox(
            "Type of window",
            [
                "Optimal plot",
                "Simple window",
                "Broken window",
                "Double window",
                "Inverse",
                "Logarithmic",
                "Inverse logarithmic",
                "Power",
                "Sine-window",
                "Exponential",
                "Cosine-window",
                "1/x^2",
                "Sigmoid",
            ],
        )

    processed = im
    extra_items: List[DisplayItem] = []
    title = "Processed image"

    if window == "Optimal plot":
        processed = optimal_display(im)
        title = "Optimal display method"
    elif window == "Simple window":
        wc = st.slider("WC", 0, 255, 50, key="window_wc_main")
        ww = st.slider("WW", 1, 255, 250, key="window_ww_main")
        processed = simple_window(im, wc, ww)
        title = "Processed image, modified by simple window method"
    elif window == "Broken window":
        gray_val = st.slider("Gray value", 0, 255, 128)
        im_val = st.slider("Image value", 1, 255, 70)
        processed = broken_window(im, IMAGE_DEPTH, TONES, gray_val, im_val)
        title = "Processed image, modified by broken window method"
    elif window == "Double window":
        c1, c2 = st.columns(2)

        wl1 = c1.slider(
            "WL1",
            0,
            255,
            80
        )

        wl2_min = wl1 + 1

        wl2 = c2.slider(
            "WL2",
            wl2_min,
            255,
            150
        )

        # -------------------------------------------------
        # Υπολογισμός μέγιστου επιτρεπτού width
        # -------------------------------------------------

        max_total_width = 2 * (wl2 - wl1)

        st.info(
            f"Maximum combined widths without overlap: "
            f"WW1 + WW2 < {max_total_width}"
        )

        # -------------------------------------------------
        # WW1
        # -------------------------------------------------

        ww1_max = max_total_width - 1

        ww1 = st.slider(
            "WW1",
            1,
            max(1, ww1_max),
            min(80, ww1_max)
        )

        # -------------------------------------------------
        # WW2
        # -------------------------------------------------

        ww2_max = max_total_width - ww1 - 1

        ww2_max = max(1, ww2_max)

        ww2 = st.slider(
            "WW2",
            1,
            ww2_max,
            min(80, ww2_max)
        )

        processed = double_window(
            im,
            ww1,
            wl1,
            ww2,
            wl2,
            IMAGE_DEPTH,
            TONES
        )

        title = "Processed image, modified by double window method"
        st.write(
            f"Window 1 range: [{wl1 - ww1//2}, {wl1 + ww1//2}]"
        )

        st.write(
            f"Window 2 range: [{wl2 - ww2//2}, {wl2 + ww2//2}]"
        )
    else:
        choice_map = {
            "Inverse": 5,
            "Logarithmic": 6,
            "Inverse logarithmic": 7,
            "Power": 8,
            "Sine-window": 9,
            "Exponential": 10,
            "Cosine-window": 11,
            "1/x^2": 12,
            "Sigmoid": 13,
        }
        processed, w, s_text = nonlinear_window(im, choice_map[window])
        title = f"Display method: {s_text}"
        fig = make_plot_figure(w, f"Display method: {s_text}", "image-matrix values", "gray-tone values",figsize=(3, 2.2))
        extra_items.append(DisplayItem(f"Display function: {s_text}", w, kind="plot", figure=fig))

    show_windowed = (
    window != "Simple window"
    and st.checkbox(
        "Apply simple window to processed image",
        value=False
    )
)

# ---------------------------------------------------
# DISPLAY IMAGES
# ---------------------------------------------------

    if show_windowed:

        wc2 = st.slider(
            "WC for processed image",
            0, 255, 130,
            key="window_wc_processed_1"
        )

        ww2 = st.slider(
            "WW for processed image",
            1, 255, 170,
            key="window_ww_processed_1"
        )

        windowed_processed = simple_window(processed, wc2, ww2)

        c1, c2, c3 = st.columns([1,1,1], gap="large")

        with c1:
            display_image_with_download(
                DisplayItem("Original image", im),
                "window_original"
            )

        with c2:
            display_image_with_download(
                DisplayItem(title, processed),
                "window_processed"
            )

        with c3:
            display_image_with_download(
                DisplayItem(
                    "Processed image with simple window",
                    windowed_processed
                ),
                "window_processed_windowed"
            )

    else:

        c1, c2 = st.columns([1,1], gap="large")

        with c1:
            display_image_with_download(
                DisplayItem("Original image", im),
                "window_original"
            )

        with c2:
            display_image_with_download(
                DisplayItem(title, processed),
                "window_processed"
            )

    # ---------------------------------------------------
    # DISPLAY PLOTS BELOW IMAGES
    # ---------------------------------------------------

    if len(extra_items) > 0:

        st.markdown("---")

        for idx, item in enumerate(extra_items):

            display_image_with_download(
                item,
                f"window_extra_{idx}",
                enable_zoom=False,
                use_plot_width=False
            )

        # =========================
        # CASE 2: χωρίς διάγραμμα
        # =========================

# 2. Histogram modification
elif category == "Image histogram modification":
    with st.container(border=True):
        method = st.selectbox(
            "Method",
            [
                "Histogram Modification with Equalization (HM-HE)",
                "Histogram Modification with CDF (HM-CDF)",
                "CLAHE",
            ],
        )

    if method.startswith("Histogram Modification with Equalization"):
        processed = f_hequalization(im)
        title = "Processed image, modified by Hist Equalization method"
        h1 = make_hist_figure(im, "Initial image histogram")
        h2 = make_hist_figure(processed, "Equalized image histogram")
    elif method.startswith("Histogram Modification with CDF"):
        processed = cdf_equalization(im)
        title = "Processed image, modified by the CDF-Equalization method"
        h1 = make_hist_figure(im, "Initial image histogram", normalized=True)
        h2 = make_hist_figure(processed, "Histogram of CDF-equalized image", normalized=True)
    else:
        clip_limit = st.slider("CLAHE clip limit", 0.001, 0.100, 0.030, step=0.001)
        processed = exposure.equalize_adapthist(clip_to_uint8(im), clip_limit=clip_limit)
        processed = normalize_to_uint8(processed)
        title = "CLAHE-equalize"
        h1 = make_hist_figure(im, "Histogram of initial image", normalized=False, cdf=True)
        h2 = make_hist_figure(processed, "Histogram of CLAHE-equalized image", normalized=False, cdf=True)

    
    show_windowed = st.checkbox(
    "Apply simple window to processed image",
    value=False,
    key="hist_show_window")

    # =========================================
    # THREE IMAGES
    # =========================================

    if show_windowed:

        wc2 = st.slider(
            "WC for processed image",
            0,
            255,
            130,
            key="hist_wc"
        )

        ww2 = st.slider(
            "WW for processed image",
            1,
            255,
            170,
            key="hist_ww"
        )

        windowed_processed = simple_window(
            processed,
            wc2,
            ww2
        )

        c1, c2, c3 = st.columns(
            [1, 1, 1],
            gap="large"
        )

        with c1:
            display_image_with_download(
                DisplayItem(
                    "Original image",
                    im
                ),
                "hist_original"
            )

        with c2:
            display_image_with_download(
                DisplayItem(
                    title,
                    processed
                ),
                "hist_processed"
            )

        with c3:
            display_image_with_download(
                DisplayItem(
                    "Processed image with simple window",
                    windowed_processed
                ),
                "hist_windowed"
            )

    # =========================================
    # TWO IMAGES
    # =========================================

    else:

        c1, c2 = st.columns(
            [1, 1],
            gap="large"
        )

        with c1:
            display_image_with_download(
                DisplayItem(
                    "Original image",
                    im
                ),
                "hist_original"
            )

        with c2:
            display_image_with_download(
                DisplayItem(
                    title,
                    processed
                ),
                "hist_processed"
            )
    p1, p2 = st.columns(2)
    with p1:
        display_image_with_download(DisplayItem("Initial image histogram", np.zeros((1, 1)), kind="plot", figure=h1), "hist_plot_1", enable_zoom=False)
    with p2:
        display_image_with_download(DisplayItem("Processed image histogram", np.zeros((1, 1)), kind="plot", figure=h2), "hist_plot_2", enable_zoom=False)

# 3. Time domain filtering
elif category == "Time domain filtering":
    with st.container(border=True):
        filt = st.selectbox(
            "Method",
            ["Smoothing filter", "Median filter", "Laplacian masks", "High Emphasis masks"],
        )

    if filt == "Smoothing filter":
        kernel_original = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=int)
        kernel = kernel_original.astype(float) / np.sum(kernel_original)
        processed = normalize_to_uint8(conv2(im, kernel))
        title = f"Processed with smoothing filter {kernel_string(kernel_original)}"
    elif filt == "Median filter":
        noisy = salt_pepper_noise(im)
        processed = normalize_to_uint8(signal.medfilt2d(noisy, (5, 5))
        )
        title = "Processed with the median filter"
        st.caption("A salt-and-pepper noisy version is generated internally before the median filtering step.")
    elif filt == "Laplacian masks":
        kernel_original = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=int)
        raw = conv2(im, kernel_original)
        processed = normalize_to_uint8(raw)
        title = f"Processed with Laplacian filter {kernel_string(kernel_original)}"
    else:
        kernels: Dict[str, np.ndarray] = {
            "High Emphasis 1": np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=int),
            "High Emphasis 2": np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]], dtype=int),
            "High Emphasis 3": np.array([[-1, -2, -1], [-2, 13, -2], [-1, -2, -1]], dtype=int),
            "High Emphasis 4": np.array([[-1, -2, -1], [-2, 15, -2], [-1, -2, -1]], dtype=int),
        }
        kernel_name = st.selectbox("High emphasis kernel", list(kernels.keys()), index=2)
        kernel_original = kernels[kernel_name]
        processed = normalize_to_uint8(conv2(im, kernel_original))
        title = f"Processed with {kernel_name} filter {kernel_string(kernel_original)}"

    show_windowed = st.checkbox(
    "Apply simple window to processed image",
    value=False,
    key="time_show_window"
    )

    # =========================================
# SPECIAL LAYOUT FOR MEDIAN FILTER
# =========================================

    if filt == "Median filter":

        if show_windowed:

            wc2 = st.slider(
                "WC for processed image",
                0,
                255,
                130,
                key="time_wc"
            )

            ww2 = st.slider(
                "WW for processed image",
                1,
                255,
                170,
                key="time_ww"
            )

            windowed_processed = simple_window(
                processed,
                wc2,
                ww2
            )

            # 2x2 layout
            row1_col1, row1_col2 = st.columns(2)
            row2_col1, row2_col2 = st.columns(2)

            # TOP LEFT → original
            with row1_col1:
                display_image_with_download(
                    DisplayItem(
                        "Original image",
                        im
                    ),
                    "median_original"
                )

            # TOP RIGHT → noisy
            with row1_col2:
                display_image_with_download(
                    DisplayItem(
                        "Image with salt & pepper noise",
                        noisy
                    ),
                    "median_noisy"
                )

            # BOTTOM LEFT → processed
            with row2_col1:
                display_image_with_download(
                    DisplayItem(
                        title,
                        processed
                    ),
                    "median_processed"
                )

            # BOTTOM RIGHT → windowed
            with row2_col2:
                display_image_with_download(
                    DisplayItem(
                        "Processed image with simple window",
                        windowed_processed
                    ),
                    "median_windowed"
                )

        else:

            c1, c2, c3 = st.columns(3)

            with c1:
                display_image_with_download(
                    DisplayItem(
                        "Original image",
                        im
                    ),
                    "median_original"
                )

            with c2:
                display_image_with_download(
                    DisplayItem(
                        "Image with salt & pepper noise",
                        noisy
                    ),
                    "median_noisy"
                )

            with c3:
                display_image_with_download(
                    DisplayItem(
                        title,
                        processed
                    ),
                    "median_processed"
                )
    # =========================================
    # THREE IMAGES
    # =========================================
    else:
        if show_windowed:

            wc2 = st.slider(
                "WC for processed image",
                0,
                255,
                130,
                key="time_wc"
            )

            ww2 = st.slider(
                "WW for processed image",
                1,
                255,
                170,
                key="time_ww"
            )

            windowed_processed = simple_window(
                processed,
                wc2,
                ww2
            )

            c1, c2, c3 = st.columns(
                [1, 1, 1],
                gap="large"
            )

            # ORIGINAL
            with c1:

                display_image_with_download(
                    DisplayItem(
                        "Original image",
                        im
                    ),
                    "time_original"
                )

            # PROCESSED
            with c2:

                display_image_with_download(
                    DisplayItem(
                        title,
                        processed
                    ),
                    "time_processed"
                )

            # WINDOWED
            with c3:

                display_image_with_download(
                    DisplayItem(
                        "Processed image with simple window",
                        windowed_processed
                    ),
                    "time_windowed"
                )

        # =========================================
        # TWO IMAGES
        # =========================================

        else:

            c1, c2 = st.columns(
                [1, 1],
                gap="large"
            )

            with c1:

                display_image_with_download(
                    DisplayItem(
                        "Original image",
                        im
                    ),
                    "time_original"
                )

            with c2:

                display_image_with_download(
                    DisplayItem(
                        title,
                        processed
                    ),
                    "time_processed"
                )

# 4. Frequency domain filtering
elif category == "Frequency domain filtering":

    mode = st.radio(
        "Frequency domain operation",
        ["Filtering", "Restoration"],
        horizontal=True
    )

    M, N = im.shape[:2]
    flength = int(round(np.sqrt(M * M + N * N)))

    # =====================================================
    # FILTERING
    # =====================================================

    if mode == "Filtering":

        with st.container(border=True):

            filter_family = st.selectbox(
                "Filter family",
                ["Butterworth", "Exponential", "Gaussian"]
            )

        filter_type_name = st.selectbox(
            "Filter type",
            ["Low Pass", "High Pass", "Band Reject", "Band Pass"]
        )

        filter_type = {
            "Low Pass": 1,
            "High Pass": 2,
            "Band Reject": 3,
            "Band Pass": 4
        }[filter_type_name]

        ndegree = st.slider("Filter order", 1, 10, 2)

        fco = st.slider(
            "Cutoff frequency",
            1,
            max(flength // 2, 2),
            max(flength // 8, 1)
        )

        trans = st.slider(
            "Transition / Band position",
            1,
            max(flength // 2, 2),
            max(flength // 4, 1)
        )

        # ------------------------------------------------
        # CREATE 1D FILTER
        # ------------------------------------------------

        if filter_family == "Butterworth":

            fh, s_text = butterworth(
                flength,
                ndegree,
                fco,
                filter_type,
                trans
            )

        elif filter_family == "Exponential":

            fh, s_text = exponential_filter(
                flength,
                ndegree,
                fco,
                filter_type,
                trans
            )

        else:

            fh, s_text = gaussian_filter_1d(
                flength,
                ndegree,
                fco,
                filter_type,
                trans
            )
                # =====================================================
        # CREATE 2D FILTER
        # =====================================================

        FH = design_2d_filter(im, fh)

        # =====================================================
        # FILTER IMAGE
        # =====================================================

        processed = normalize_to_uint8(
            filter_image_frequency(im, FH)
        )
        # =====================================================
        # WINDOWING
        # =====================================================

        apply_window_filter = st.checkbox(
            "Apply simple window to filtered image",
            key="window_filtering"
        )

        windowed_processed = processed

        if apply_window_filter:

            wc = st.slider(
                "Window Center",
                0,
                255,
                128,
                key="wc_filter"
            )

            ww = st.slider(
                "Window Width",
                1,
                255,
                128,
                key="ww_filter"
            )

            windowed_processed = apply_window(
                windowed_processed,
                wc,
                ww
            )

        # =====================================================
        # FILTER PLOT
        # =====================================================
        import matplotlib.pyplot as plt

        N = len(fh)

        # μετατόπιση κατά N/2
        fh_shifted = np.roll(fh, N // 2)

        x = np.arange(N)

        fig_filter, ax = plt.subplots(figsize=(5, 3))

        # αρχικό φίλτρο
        ax.plot(
            x,
            fh,
            'b-',
            linewidth=2,
            label='filter'
        )

        # shifted κατά N/2
        ax.plot(
            x,
            fh_shifted,
            'r--',
            linewidth=2,
            label='filter shifted to N/2'
        )

        ax.set_title(f"1-d filter: {s_text}")
        ax.set_xlabel("Spatial frequencies")
        ax.set_ylabel("Amplitude")

        ax.grid(True, alpha=0.3)

        ax.legend(loc="upper right", fontsize=8, fancybox=True,framealpha=0.8)

        fig_filter.tight_layout()
        # =====================================================
        # TOP ROW
        # =====================================================

        if apply_window_filter:

            c1, c2, c3 = st.columns(3)

            with c1:

                display_image_with_download(
                    DisplayItem(
                        "Original image",
                        im
                    ),
                    "freq_original"
                )

            with c2:

                display_image_with_download(
                    DisplayItem(
                        f"Filtered image by: {s_text}",
                        processed
                    ),
                    "freq_processed"
                )

            with c3:

                display_image_with_download(
                    DisplayItem(
                        "Filtered image with simple window",
                        windowed_processed
                    ),
                    "freq_windowed"
                )

        else:

            c1, c2 = st.columns(2)

            with c1:

                display_image_with_download(
                    DisplayItem(
                        "Original image",
                        im
                    ),
                    "freq_original"
                )

            with c2:

                display_image_with_download(
                    DisplayItem(
                        f"Filtered image by: {s_text}",
                        processed
                    ),
                    "freq_processed"
                )
        # =====================================================
        # BOTTOM ROW
        # =====================================================

        b1, b2 = st.columns(2)

        # -----------------------------------------------------
        # FILTER PLOT
        # -----------------------------------------------------

        with b1:

            display_image_with_download(
                DisplayItem(
                    f"{s_text} filter plot",
                    np.zeros((1, 1)),
                    kind="plot",
                    figure=fig_filter
                ),
                "freq_plot",
                enable_zoom=False
            )

        # -----------------------------------------------------
        # 2D FILTER
        # -----------------------------------------------------

        with b2:

            display_image_with_download(
                DisplayItem(
                    f"2D filter: {s_text}",
                    normalize_to_uint8(FH)
                ),
                "freq_2d_filter"
            )
    # =====================================================
    # RESTORATION
    # =====================================================

    else:

        percent_noise = st.slider(
            "Noise percentage",
            0.00,
            0.20,
            0.05,
            step=0.01
        )

        restoration_type_name = st.selectbox(
            "Choose type",
            ["Inverse", "Wiener", "Power filtered"]
        )

        restoration_type = {
        "Inverse": 1,
        "Wiener": 2,
        "Power filtered": 3
        }[restoration_type_name]

        fh = gaussian_mtf(flength)

        FH = design_2d_filter(im, fh)

        degraded = normalize_to_uint8(
        filter_image_frequency(im, FH))

        degraded_noisy = add_noise(
            degraded,
            percent_noise
        )
        fhh, s_text = generalized_wiener_filter(
            fh,
            restoration_type,
            np.std(degraded_noisy)
        )

        FHH = design_2d_filter(
            degraded_noisy,
            fhh
        )

        restored = normalize_to_uint8(
            filter_image_frequency(
                degraded_noisy,
                FHH
            )
        )
        # =====================================================
        # WINDOWING
        # =====================================================

        apply_window_rest = st.checkbox(
            "Apply simple window to restored image",
            key="window_restoration"
        )

        windowed_restored = restored

        if apply_window_rest:

            wc_rest = st.slider(
                "Window Center",
                0,
                255,
                128,
                key="wc_rest"
            )

            ww_rest = st.slider(
                "Window Width",
                1,
                255,
                128,
                key="ww_rest"
            )

            windowed_restored = apply_window(
                windowed_restored,
                wc_rest,
                ww_rest
            )

        # =====================================================
        # FILTER PLOT
        # =====================================================
        import matplotlib.pyplot as plt

        N = len(fhh)

        # shifted κατά N/2
        fhh_shifted = np.roll(fhh, N // 2)

        x = np.arange(N)

        fig_filter, ax = plt.subplots(figsize=(5, 3))

        # αρχικό restoration filter
        ax.plot(
            x,
            fhh,
            'b-',
            linewidth=2,
            label='filter'
        )

        # shifted restoration filter
        ax.plot(
            x,
            fhh_shifted,
            'r--',
            linewidth=2,
            label='filter shifted to N/2'
        )

        ax.set_title(f"1-d restoration filter: {s_text}")

        ax.set_xlabel("Spatial frequencies")

        ax.set_ylabel("Amplitude")

        ax.grid(True, alpha=0.3)

        ax.legend(loc="upper right",fontsize=8,fancybox=True,framealpha=0.8)

        fig_filter.tight_layout()

        # =====================================================
        # TOP ROW
        # =====================================================
        if apply_window_rest:

            c1, c2, c3 = st.columns(3)

            with c1:

                display_image_with_download(
                    DisplayItem(
                        "Original image",
                        im
                    ),
                    "rest_original"
                )

            with c2:

                display_image_with_download(
                    DisplayItem(
                        f"Restored image by: {s_text}",
                        restored
                    ),
                    "rest_restored"
                )

            with c3:

                display_image_with_download(
                    DisplayItem(
                        "Restored image with simple window",
                        windowed_restored
                    ),
                    "rest_windowed"
                )

        else:

            c1, c2 = st.columns(2)

            with c1:

                display_image_with_download(
                    DisplayItem(
                        "Original image",
                        im
                    ),
                    "rest_original"
                )

            with c2:

                display_image_with_download(
                    DisplayItem(
                        f"Restored image by: {s_text}",
                        restored
                    ),
                    "rest_restored"
                )
        # =====================================================
        # BOTTOM ROW
        # =====================================================

        b1, b2, b3 = st.columns(3)

        # -----------------------------------------------------
        # DEGRADED IMAGE
        # -----------------------------------------------------

        with b1:

            display_image_with_download(
                DisplayItem( "Degraded image",
                    degraded_noisy
                ),
                "rest_degraded"
            )

        # -----------------------------------------------------
        # FILTER PLOT
        # -----------------------------------------------------

        with b2:

            display_image_with_download(
                DisplayItem(
                    f"{s_text} filter plot",
                    np.zeros((1, 1)),
                    kind="plot",
                    figure=fig_filter
                ),
                "rest_plot",
                enable_zoom=False
            )

        # -----------------------------------------------------
        # 2D FILTER
        # -----------------------------------------------------

        with b3:

            display_image_with_download(
                DisplayItem(
                    f"2D filter: {s_text}",
                    normalize_to_uint8(FHH)
                ),
                "rest_2d_filter"
            )
# 5. Tomographic image reconstruction
elif category == "Tomographic image reconstruction":
    with st.container(border=True):
        n_proj = st.slider("Number of projections", 30, 360, 180)
        method = st.selectbox("Reconstruction method", ["FBP", "ART"])

    theta = np.arange(0, n_proj)
    A = normalize_to_uint8(im)
    sinogram = radon(A, theta=theta, circle=False)

    if method == "FBP":
        filter_choice = st.selectbox("Filter", ["ramp", "shepp-logan", "cosine", "hamming", "hann", "None"])
        filter_name = None if filter_choice == "None" else filter_choice
        reconstructed = iradon(sinogram, theta=theta, filter_name=filter_name, circle = False)
        title = f"Reconstructed Image by the FBP-method using filter: {filter_choice}"
    else:
        iterations = st.slider("Iterations", 1, 20, 3)
        reconstructed = iradon_sart(
            sinogram, 
            theta=theta,
        )
        for _ in range(iterations):
            reconstructed = iradon_sart(sinogram, theta=theta, image=reconstructed)
        title = f"Reconstructed Image by the ART-method, iterations={iterations}"

    reconstructed = np.asarray(reconstructed, dtype=np.float32)

    # Normalize safely
    reconstructed -= reconstructed.min()

    if reconstructed.max() > 0:
        reconstructed /= reconstructed.max()

    # Circular mask to remove black border
    h, w = reconstructed.shape

    Y, X = np.ogrid[:h, :w]

    center = (h // 2, w // 2)
    radius = min(center)

    dist = (X - center[1])**2 + (Y - center[0])**2

    mask = dist <= radius**2

    reconstructed = reconstructed * mask
    processed = normalize_to_uint8(reconstructed)

    show_windowed = st.checkbox(
    "Apply simple window to reconstructed image",
    value=False,
    key="tomo_show_window"
    )

    # =========================================
    # THREE IMAGES
    # =========================================

    if show_windowed:

        wc2 = st.slider(
        "WC for processed image",
        0, 255, 130,
        key="window_wc_processed_bottom"
        )

        ww2 = st.slider(
        "WW for processed image",
        1, 255, 170,
        key="window_ww_processed_bottom"
        )

        windowed_processed = simple_window(
            processed,
            wc2,
            ww2
        )

        c1, c2, c3 = st.columns(
            [1, 1, 1],
            gap="large"
        )

        with c1:
            display_image_with_download(
                DisplayItem(
                    "Original image",
                    im
                ),
                "tomo_original"
            )

        with c2:
            display_image_with_download(
                DisplayItem(
                    title,
                    processed
                ),
                "tomo_processed"
            )

        with c3:
            display_image_with_download(
                DisplayItem(
                    "Reconstructed image with simple window",
                    windowed_processed
                ),
                "tomo_windowed"
            )

    # =========================================
    # TWO IMAGES
    # =========================================

    else:

        c1, c2 = st.columns(
            [1, 1],
            gap="large"
        )

        with c1:
            display_image_with_download(
                DisplayItem(
                    "Original image",
                    im
                ),
                "tomo_original"
            )

        with c2:
            display_image_with_download(
                DisplayItem(
                    title,
                    processed
                ),
                "tomo_processed"
            )
    fig_sino, ax = plt.subplots(figsize=(4.0, 2.3))
    ax.imshow(sinogram, cmap="gray", extent=(0, n_proj, 0, sinogram.shape[0]), aspect="auto")
    ax.set_title("Display of Sinograms")
    ax.set_xlabel("Angle of projection")
    ax.set_ylabel("Tomo-projections")
    fig_sino.tight_layout()
    display_image_with_download(DisplayItem("Display of Sinograms", np.zeros((1, 1)), kind="plot", figure=fig_sino), "sinogram", enable_zoom=False,use_plot_width=False)
