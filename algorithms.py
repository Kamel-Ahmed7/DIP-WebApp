"""
Digital Image Processing (DIP) Algorithms Module
================================================
All image processing operations in this module are implemented strictly from
scratch using pure Python control flow and NumPy array mathematics.

NO pre-built OpenCV, SciPy, or scikit-image filtering/segmentation functions
are used anywhere in this file.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Internal Array & Color Space Helpers
# ---------------------------------------------------------------------------

def _validate_image(img: np.ndarray) -> np.ndarray:
    """Validate and normalize an input image array to uint8 (H, W) or (H, W, 3)."""
    arr = np.asarray(img)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    elif arr.ndim == 3 and arr.shape[2] >= 4:
        arr = arr[:, :, :3]
    elif arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D grayscale or 3D RGB image, got shape {arr.shape}")

    if arr.dtype != np.uint8:
        arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    else:
        arr = arr.copy()
    return arr


def _apply_channelwise(img: np.ndarray, fn_2d, *args, **kwargs) -> np.ndarray:
    """Apply a 2D single-channel function to either grayscale or each RGB channel."""
    arr = _validate_image(img)
    if arr.ndim == 2:
        return fn_2d(arr, *args, **kwargs)

    channels = [fn_2d(arr[:, :, c], *args, **kwargs) for c in range(3)]
    return np.stack(channels, axis=2)


def _convolve2d(channel: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """
    2D spatial correlation/convolution from scratch using replicate edge padding
    and explicit kernel-offset loops over NumPy slices.
    """
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2
    h, w = channel.shape

    padded = np.pad(
        channel.astype(np.float64),
        ((pad_h, pad_h), (pad_w, pad_w)),
        mode="edge",
    )
    output = np.zeros((h, w), dtype=np.float64)

    for i in range(kh):
        for j in range(kw):
            weight = float(kernel[i, j])
            if weight != 0.0:
                output += weight * padded[i : i + h, j : j + w]

    return output


def _rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB image to float64 YCbCr using ITU-R BT.601 equations."""
    f = rgb.astype(np.float64)
    r, g, b = f[:, :, 0], f[:, :, 1], f[:, :, 2]

    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0
    return np.stack([y, cb, cr], axis=2)


def _ycbcr_to_rgb(ycbcr: np.ndarray) -> np.ndarray:
    """Convert float64 YCbCr image back to uint8 RGB."""
    y = ycbcr[:, :, 0]
    cb = ycbcr[:, :, 1] - 128.0
    cr = ycbcr[:, :, 2] - 128.0

    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb

    rgb = np.stack([r, g, b], axis=2)
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def _frequency_distance_grid(rows: int, cols: int) -> np.ndarray:
    """Compute Euclidean distance D(u, v) from the centered frequency origin."""
    u = np.arange(rows, dtype=np.float64) - (rows / 2.0)
    v = np.arange(cols, dtype=np.float64) - (cols / 2.0)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    return np.sqrt(uu ** 2 + vv ** 2)


def _apply_frequency_filter_2d(
    channel: np.ndarray,
    transfer_fn,
    take_abs: bool = False,
) -> np.ndarray:
    """
    Execute a 2D frequency-domain filter from scratch using np.fft.fft2 / fftshift.
    Uses edge padding to suppress circular wraparound artifacts while scaling
    radial distance metrics consistently.
    """
    h, w = channel.shape
    pad_h, pad_w = h // 2, w // 2
    padded = np.pad(
        channel.astype(np.float64),
        ((pad_h, pad_h), (pad_w, pad_w)),
        mode="edge",
    )
    ph, pw = padded.shape
    scale = ph / float(max(1, h))

    spectrum = np.fft.fft2(padded)
    shifted = np.fft.fftshift(spectrum)

    dist = _frequency_distance_grid(ph, pw)
    h_uv = transfer_fn(dist, scale)

    filtered_shifted = shifted * h_uv
    filtered_ishift = np.fft.ifftshift(filtered_shifted)
    spatial = np.fft.ifft2(filtered_ishift).real

    cropped = spatial[pad_h : pad_h + h, pad_w : pad_w + w]
    if take_abs:
        cropped = np.abs(cropped)
    return np.clip(np.rint(cropped), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 1. Convert to Grayscale
# ---------------------------------------------------------------------------

def to_grayscale(img: np.ndarray) -> np.ndarray:
    """
    Convert an RGB image to 8-bit grayscale using luminance weights:
        Y = 0.299 * R + 0.587 * G + 0.114 * B
    If already 2D grayscale, returns a uint8 copy.
    """
    arr = _validate_image(img)
    if arr.ndim == 2:
        return arr

    r = arr[:, :, 0].astype(np.float64)
    g = arr[:, :, 1].astype(np.float64)
    b = arr[:, :, 2].astype(np.float64)
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    return np.clip(np.rint(gray), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 2. Black & White (Binary Thresholding)
# ---------------------------------------------------------------------------

def threshold_binary(img: np.ndarray, threshold: int = 128) -> np.ndarray:
    """
    Convert image to binary Black & White using global thresholding at T.
    Pixels >= T become 255; pixels < T become 0.
    Automatically converts RGB inputs to grayscale first.
    """
    gray = to_grayscale(img)
    t = int(np.clip(threshold, 0, 255))
    binary = np.where(gray >= t, 255, 0).astype(np.uint8)
    return binary


# ---------------------------------------------------------------------------
# 3. Brighter / Darker (Brightness Adjustment)
# ---------------------------------------------------------------------------

def adjust_brightness(img: np.ndarray, bias: int = 30) -> np.ndarray:
    """
    Adjust image brightness by adding an integer bias (-100 to +100)
    and clipping pixel intensities strictly to [0, 255].
    """
    arr = _validate_image(img)
    clamped_bias = int(np.clip(bias, -100, 100))
    shifted = arr.astype(np.int16) + clamped_bias
    return np.clip(shifted, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 4. Improve Contrast (Contrast Stretching & Histogram Equalization)
# ---------------------------------------------------------------------------

def contrast_stretching(img: np.ndarray) -> np.ndarray:
    """
    Linear min-max contrast stretching mapping [r_min, r_max] -> [0, 255].
    Uses global min/max across channels on RGB images to preserve color balance.
    """
    arr = _validate_image(img).astype(np.float64)
    r_min = float(np.min(arr))
    r_max = float(np.max(arr))

    if r_max <= r_min:
        return arr.astype(np.uint8)

    stretched = (arr - r_min) * (255.0 / (r_max - r_min))
    return np.clip(np.rint(stretched), 0, 255).astype(np.uint8)


def _equalize_histogram_2d(channel: np.ndarray) -> np.ndarray:
    """
    Perform histogram equalization on a single 2D uint8 channel from scratch:
      1. Compute 256-bin histogram
      2. Compute Probability Density Function (PDF)
      3. Compute Cumulative Distribution Function (CDF)
      4. Map pixel intensities using round(255 * CDF)
    """
    flat = channel.ravel()
    total_pixels = flat.size
    if total_pixels == 0:
        return channel.copy()

    hist = np.zeros(256, dtype=np.int64)
    for val in range(256):
        hist[val] = int(np.count_nonzero(flat == val))

    pdf = hist.astype(np.float64) / float(total_pixels)
    cdf = np.cumsum(pdf)

    # Normalize CDF from first non-zero bin for stronger dynamic range utilization
    non_zero = cdf[hist > 0]
    cdf_min = float(non_zero[0]) if non_zero.size > 0 else 0.0
    if 1.0 - cdf_min > 1e-12:
        lut = np.clip(np.rint(((cdf - cdf_min) / (1.0 - cdf_min)) * 255.0), 0, 255).astype(np.uint8)
    else:
        lut = np.clip(np.rint(cdf * 255.0), 0, 255).astype(np.uint8)

    return lut[channel]


def histogram_equalization(img: np.ndarray) -> np.ndarray:
    """
    Enhance global contrast via Histogram Equalization from scratch.
    For grayscale images, equalizes intensity directly.
    For RGB images, converts to YCbCr, equalizes the luminance (Y) channel,
    and converts back to RGB to preserve natural color tones.
    """
    arr = _validate_image(img)
    if arr.ndim == 2:
        return _equalize_histogram_2d(arr)

    ycbcr = _rgb_to_ycbcr(arr)
    y_uint8 = np.clip(np.rint(ycbcr[:, :, 0]), 0, 255).astype(np.uint8)
    y_eq = _equalize_histogram_2d(y_uint8)
    ycbcr[:, :, 0] = y_eq.astype(np.float64)
    return _ycbcr_to_rgb(ycbcr)


# ---------------------------------------------------------------------------
# 5. Fix Dark / Bright Image (Gamma Correction)
# ---------------------------------------------------------------------------

def gamma_correction(img: np.ndarray, gamma: float = 0.6) -> np.ndarray:
    """
    Apply power-law (gamma) transformation:
        s = 255 * (r / 255) ** gamma
    gamma < 1.0 brightens dark shadows; gamma > 1.0 darkens overexposed regions.
    """
    arr = _validate_image(img)
    g = float(np.clip(gamma, 0.1, 3.0))
    levels = np.arange(256, dtype=np.float64) / 255.0
    lut = np.clip(np.rint(255.0 * (levels ** g)), 0, 255).astype(np.uint8)
    return lut[arr]


# ---------------------------------------------------------------------------
# 6. Remove Noise & 7. Blur / Smooth (Spatial Domain Filters)
# ---------------------------------------------------------------------------

def _median_filter_2d(channel: np.ndarray, ksize: int) -> np.ndarray:
    """2D Median filter from scratch via padded sliding neighborhoods and sorting."""
    pad = ksize // 2
    h, w = channel.shape
    padded = np.pad(channel, ((pad, pad), (pad, pad)), mode="edge")

    windows = []
    for i in range(ksize):
        for j in range(ksize):
            windows.append(padded[i : i + h, j : j + w])

    stacked = np.stack(windows, axis=2)
    sorted_windows = np.sort(stacked, axis=2)
    mid = (ksize * ksize) // 2
    return sorted_windows[:, :, mid].astype(np.uint8)


def median_filter(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """
    Non-linear Median Filter for removing Salt & Pepper impulse noise.
    Supports odd kernel sizes (3x3 or 5x5).
    """
    k = 5 if int(ksize) >= 5 else 3
    return _apply_channelwise(img, _median_filter_2d, k)


def _average_filter_2d(channel: np.ndarray, ksize: int) -> np.ndarray:
    """2D Mean (Box) smoothing filter from scratch."""
    kernel = np.ones((ksize, ksize), dtype=np.float64) / float(ksize * ksize)
    result = _convolve2d(channel, kernel)
    return np.clip(np.rint(result), 0, 255).astype(np.uint8)


def average_filter(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """
    Spatial Average (Mean) Filter using a uniform ksize x ksize box kernel.
    Supports kernel sizes 3x3 or 5x5.
    """
    k = 5 if int(ksize) >= 5 else 3
    return _apply_channelwise(img, _average_filter_2d, k)


# ---------------------------------------------------------------------------
# 8. Detect Edges (Sobel & Laplacian Operators)
# ---------------------------------------------------------------------------

def sobel_edges(img: np.ndarray) -> np.ndarray:
    """
    Detect edges using the Sobel gradient operator:
        Gx = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
        Gy = [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]
        |G| = sqrt(Gx^2 + Gy^2)
    Automatically converts RGB inputs to grayscale first.
    """
    gray = to_grayscale(img)
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)

    gx = _convolve2d(gray, kx)
    gy = _convolve2d(gray, ky)
    magnitude = np.sqrt(gx ** 2 + gy ** 2)
    return np.clip(np.rint(magnitude), 0, 255).astype(np.uint8)


def laplacian_edges(img: np.ndarray, variant: str = "4-connected") -> np.ndarray:
    """
    Detect edges using a 3x3 discrete Laplacian second-derivative kernel.
    Supports '4-connected' or '8-connected' kernels.
    Automatically converts RGB inputs to grayscale first.
    """
    gray = to_grayscale(img)
    if variant == "8-connected":
        kernel = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=np.float64)
    else:
        kernel = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float64)

    response = np.abs(_convolve2d(gray, kernel))
    return np.clip(np.rint(response), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 9. Sharpen & 10. Frequency-Domain Filters (FFT)
# ---------------------------------------------------------------------------

def ideal_low_pass(img: np.ndarray, d0: float = 35.0) -> np.ndarray:
    """
    Ideal Low-Pass Filter (ILPF) in the frequency domain:
        H(u, v) = 1 if D(u, v) <= D0 else 0
    """
    cutoff = max(1.0, float(d0))

    def _transfer(dist: np.ndarray, scale: float) -> np.ndarray:
        return (dist <= (cutoff * scale)).astype(np.float64)

    return _apply_channelwise(img, _apply_frequency_filter_2d, _transfer, take_abs=False)


def ideal_high_pass(img: np.ndarray, d0: float = 35.0) -> np.ndarray:
    """
    Ideal High-Pass Filter (IHPF) in the frequency domain:
        H(u, v) = 0 if D(u, v) <= D0 else 1
    """
    cutoff = max(1.0, float(d0))

    def _transfer(dist: np.ndarray, scale: float) -> np.ndarray:
        return (dist > (cutoff * scale)).astype(np.float64)

    return _apply_channelwise(img, _apply_frequency_filter_2d, _transfer, take_abs=True)


def gaussian_low_pass(img: np.ndarray, d0: float = 35.0) -> np.ndarray:
    """
    Gaussian Low-Pass Filter (GLPF) in the frequency domain:
        H(u, v) = exp(-D(u, v)^2 / (2 * D0^2))
    """
    cutoff = max(1.0, float(d0))

    def _transfer(dist: np.ndarray, scale: float) -> np.ndarray:
        d0_eff = cutoff * scale
        return np.exp(-(dist ** 2) / (2.0 * (d0_eff ** 2)))

    return _apply_channelwise(img, _apply_frequency_filter_2d, _transfer, take_abs=False)


def gaussian_high_pass(img: np.ndarray, d0: float = 35.0) -> np.ndarray:
    """
    Gaussian High-Pass Filter (GHPF) in the frequency domain:
        H(u, v) = 1 - exp(-D(u, v)^2 / (2 * D0^2))
    """
    cutoff = max(1.0, float(d0))

    def _transfer(dist: np.ndarray, scale: float) -> np.ndarray:
        d0_eff = cutoff * scale
        return 1.0 - np.exp(-(dist ** 2) / (2.0 * (d0_eff ** 2)))

    return _apply_channelwise(img, _apply_frequency_filter_2d, _transfer, take_abs=True)


def butterworth_low_pass(img: np.ndarray, d0: float = 35.0, order: int = 2) -> np.ndarray:
    """
    Butterworth Low-Pass Filter (BLPF) in the frequency domain:
        H(u, v) = 1 / (1 + (D(u, v) / D0)^(2n))
    """
    cutoff = max(1.0, float(d0))
    n = max(1, int(order))

    def _transfer(dist: np.ndarray, scale: float) -> np.ndarray:
        d0_eff = cutoff * scale
        return 1.0 / (1.0 + (dist / d0_eff) ** (2 * n))

    return _apply_channelwise(img, _apply_frequency_filter_2d, _transfer, take_abs=False)


def butterworth_sharpen(
    img: np.ndarray,
    d0: float = 35.0,
    order: int = 2,
    boost: float = 1.5,
) -> np.ndarray:
    """
    Frequency-domain Butterworth High-Pass Sharpening (High-Boost):
        H_hp(u, v) = 1 / (1 + (D0 / D(u, v))^(2n))
        H_sharp(u, v) = 1 + k * H_hp(u, v)
    Preserves the DC component (1.0) while amplifying high-frequency detail.
    """
    cutoff = max(1.0, float(d0))
    n = max(1, int(order))
    k = max(0.1, float(boost))

    def _transfer(dist: np.ndarray, scale: float) -> np.ndarray:
        d0_eff = cutoff * scale
        safe_dist = np.where(dist == 0.0, 1e-9, dist)
        h_hp = 1.0 / (1.0 + (d0_eff / safe_dist) ** (2 * n))
        h_hp[dist == 0.0] = 0.0
        return 1.0 + k * h_hp

    return _apply_channelwise(img, _apply_frequency_filter_2d, _transfer, take_abs=False)


# ---------------------------------------------------------------------------
# 11. Separate Objects (Segmentation)
# ---------------------------------------------------------------------------

def _binary_dilate_8(mask: np.ndarray) -> np.ndarray:
    """3x3 8-connected binary dilation from scratch."""
    h, w = mask.shape
    padded = np.pad(mask, ((1, 1), (1, 1)), mode="constant", constant_values=False)
    out = np.zeros((h, w), dtype=bool)
    for dy in range(3):
        for dx in range(3):
            out |= padded[dy : dy + h, dx : dx + w]
    return out


def _binary_erode_8(mask: np.ndarray) -> np.ndarray:
    """3x3 8-connected binary erosion from scratch."""
    h, w = mask.shape
    padded = np.pad(mask, ((1, 1), (1, 1)), mode="constant", constant_values=False)
    out = np.ones((h, w), dtype=bool)
    for dy in range(3):
        for dx in range(3):
            out &= padded[dy : dy + h, dx : dx + w]
    return out


def _binary_dilate_4(mask: np.ndarray) -> np.ndarray:
    """4-connected binary dilation from scratch."""
    h, w = mask.shape
    padded = np.pad(mask, ((1, 1), (1, 1)), mode="constant", constant_values=False)
    return (
        padded[1 : 1 + h, 1 : 1 + w]
        | padded[0:h, 1 : 1 + w]
        | padded[2 : 2 + h, 1 : 1 + w]
        | padded[1 : 1 + h, 0:w]
        | padded[1 : 1 + h, 2 : 2 + w]
    )


def segment_edges_morphology(img: np.ndarray, edge_threshold: int = 35) -> np.ndarray:
    """
    Edge-Based Segmentation + Morphological Hole Filling from scratch:
      1. Convert to grayscale and lightly smooth (3x3 binomial kernel)
      2. Compute Sobel edge magnitude and threshold into binary boundary mask
      3. Perform 3x3 morphological closing (dilation -> erosion) to seal small boundary gaps
      4. Flood external background via iterative geodesic dilation:
            X_k = (X_{k-1} (+) B_4) & (~edges)
         seeded from a 1-pixel exterior border
      5. Invert external background to obtain solid filled object masks (0 / 255)
    """
    gray = to_grayscale(img)

    # Mild 3x3 Gaussian-like smoothing to suppress isolated pixel noise before edges
    smooth_kernel = np.array(
        [[1, 2, 1], [2, 4, 2], [1, 2, 1]],
        dtype=np.float64,
    ) / 16.0
    smoothed = np.clip(np.rint(_convolve2d(gray, smooth_kernel)), 0, 255).astype(np.uint8)

    edges_mag = sobel_edges(smoothed)
    thresh = int(np.clip(edge_threshold, 5, 250))
    edge_mask = edges_mag >= thresh

    # Morphological closing seals 1-2px gaps in object contours
    closed_edges = _binary_erode_8(_binary_dilate_8(edge_mask))

    # Pad by 1px of non-edge border so background flood reaches all 4 sides cleanly
    padded_edges = np.pad(closed_edges, ((1, 1), (1, 1)), mode="constant", constant_values=False)
    complement = ~padded_edges

    marker = np.zeros_like(padded_edges, dtype=bool)
    marker[0, :] = True
    marker[-1, :] = True
    marker[:, 0] = True
    marker[:, -1] = True
    marker &= complement

    max_iters = padded_edges.shape[0] + padded_edges.shape[1] + 10
    for _ in range(max_iters):
        next_marker = _binary_dilate_4(marker) & complement
        if np.array_equal(next_marker, marker):
            break
        marker = next_marker

    external_bg = marker[1:-1, 1:-1]
    filled_objects = closed_edges | (~external_bg)
    return (filled_objects.astype(np.uint8)) * 255


def knn_color_segmentation(
    img: np.ndarray,
    k: int = 4,
    max_iter: int = 15,
) -> np.ndarray:
    """
    Segment image into K color clusters from scratch using Euclidean distance
    in 3D RGB color space (iterative nearest-centroid color clustering).
    """
    arr = _validate_image(img)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=2)

    h, w, _ = arr.shape
    num_clusters = int(np.clip(k, 2, 12))
    pixels = arr.reshape(-1, 3).astype(np.float64)
    n_pixels = pixels.shape[0]

    if n_pixels <= num_clusters:
        return arr

    # Deterministic farthest-point seeding on a uniform subsample for stable colors
    sample_step = max(1, n_pixels // 4096)
    sample = pixels[::sample_step]
    centroids = np.zeros((num_clusters, 3), dtype=np.float64)

    # Start with pixel nearest to mean brightness/color
    mean_color = np.mean(sample, axis=0)
    first_idx = int(np.argmin(np.sum((sample - mean_color) ** 2, axis=1)))
    centroids[0] = sample[first_idx]

    min_sq_dist = np.sum((sample - centroids[0]) ** 2, axis=1)
    for c_idx in range(1, num_clusters):
        next_idx = int(np.argmax(min_sq_dist))
        centroids[c_idx] = sample[next_idx]
        d_new = np.sum((sample - centroids[c_idx]) ** 2, axis=1)
        min_sq_dist = np.minimum(min_sq_dist, d_new)

    labels = np.zeros(n_pixels, dtype=np.int32)
    chunk_size = 100_000

    for _ in range(max_iter):
        # Assign each pixel to closest centroid by Euclidean distance in RGB space
        for start in range(0, n_pixels, chunk_size):
            end = min(start + chunk_size, n_pixels)
            batch = pixels[start:end]
            diff = batch[:, None, :] - centroids[None, :, :]
            sq_dists = np.sum(diff ** 2, axis=2)
            labels[start:end] = np.argmin(sq_dists, axis=1)

        new_centroids = np.zeros_like(centroids)
        for c_idx in range(num_clusters):
            mask = labels == c_idx
            if np.any(mask):
                new_centroids[c_idx] = np.mean(pixels[mask], axis=0)
            else:
                # Re-seed empty cluster to a high-error pixel
                assigned_c = centroids[labels]
                err = np.sum((pixels - assigned_c) ** 2, axis=1)
                new_centroids[c_idx] = pixels[int(np.argmax(err))]

        shift = float(np.max(np.sqrt(np.sum((new_centroids - centroids) ** 2, axis=1))))
        centroids = new_centroids
        if shift < 0.5:
            break

    segmented = centroids[labels].reshape(h, w, 3)
    return np.clip(np.rint(segmented), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Bonus: Synthetic Test Noise Generators (From Scratch in NumPy)
# ---------------------------------------------------------------------------

def add_salt_and_pepper_noise(img: np.ndarray, density: float = 0.06) -> np.ndarray:
    """
    Inject synthetic Salt (255) and Pepper (0) impulse noise onto an image
    using pure NumPy uniform sampling.
    """
    arr = _validate_image(img)
    p = float(np.clip(density, 0.01, 0.4))
    rng = np.random.default_rng()

    noisy = arr.copy()
    h, w = arr.shape[:2]
    probs = rng.random((h, w))

    salt_mask = probs < (p / 2.0)
    pepper_mask = (probs >= (p / 2.0)) & (probs < p)

    if arr.ndim == 2:
        noisy[salt_mask] = 255
        noisy[pepper_mask] = 0
    else:
        noisy[salt_mask] = [255, 255, 255]
        noisy[pepper_mask] = [0, 0, 0]

    return noisy


def add_gaussian_noise(img: np.ndarray, sigma: float = 25.0) -> np.ndarray:
    """
    Inject additive zero-mean Gaussian noise N(0, sigma^2) and clip to [0, 255].
    """
    arr = _validate_image(img)
    std = float(np.clip(sigma, 1.0, 100.0))
    rng = np.random.default_rng()
    noise = rng.normal(0.0, std, size=arr.shape)
    noisy = arr.astype(np.float64) + noise
    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
