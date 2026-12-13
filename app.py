"""
Flask Backend for the Digital Image Processing (DIP) Studio Web Application.
Handles image decoding/encoding via Pillow, dispatches operations to the
from-scratch algorithms in `algorithms.py`, and serves sample test images.
"""

from __future__ import annotations

import base64
import io
import time
from typing import Callable, Dict, Tuple

import numpy as np
from flask import Flask, Response, jsonify, render_template, request
from PIL import Image, ImageOps

import algorithms

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload limit


# ---------------------------------------------------------------------------
# Image Encoding / Decoding Helpers (Pillow used strictly for I/O)
# ---------------------------------------------------------------------------

def _decode_uploaded_image(file_storage) -> np.ndarray:
    """Decode an uploaded JPG/PNG file into a uint8 NumPy array (2D or 3D RGB)."""
    raw_bytes = file_storage.read()
    if not raw_bytes:
        raise ValueError("Uploaded image file is empty.")

    with Image.open(io.BytesIO(raw_bytes)) as pil_img:
        pil_img = ImageOps.exif_transpose(pil_img)
        if pil_img.mode == "L":
            return np.array(pil_img, dtype=np.uint8)
        if pil_img.mode == "RGBA":
            # Composite transparent PNGs onto warm alabaster background
            bg = Image.new("RGB", pil_img.size, (250, 247, 242))
            bg.paste(pil_img, mask=pil_img.split()[3])
            return np.array(bg, dtype=np.uint8)
        return np.array(pil_img.convert("RGB"), dtype=np.uint8)


def _encode_png_base64(arr: np.ndarray) -> Tuple[str, int, int, str]:
    """Encode a uint8 NumPy array (2D or 3D RGB) into a base64 PNG data URL."""
    if arr.ndim == 2:
        pil_out = Image.fromarray(arr, mode="L")
        color_mode = "Grayscale"
    else:
        pil_out = Image.fromarray(arr, mode="RGB")
        color_mode = "RGB"

    buffer = io.BytesIO()
    pil_out.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    height, width = arr.shape[:2]
    return f"data:image/png;base64,{encoded}", width, height, color_mode


def _parse_int(form, key: str, default: int) -> int:
    try:
        return int(float(form.get(key, default)))
    except (TypeError, ValueError):
        return default


def _parse_float(form, key: str, default: float) -> float:
    try:
        return float(form.get(key, default))
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# Operation Dispatch Table
# ---------------------------------------------------------------------------

OperationHandler = Callable[[np.ndarray, dict], Tuple[np.ndarray, str]]


def _build_operations() -> Dict[str, OperationHandler]:
    return {
        "grayscale": lambda img, f: (
            algorithms.to_grayscale(img),
            "Convert to Grayscale",
        ),
        "binary": lambda img, f: (
            algorithms.threshold_binary(img, threshold=_parse_int(f, "threshold", 128)),
            f"Binary Threshold (T={_parse_int(f, 'threshold', 128)})",
        ),
        "brightness": lambda img, f: (
            algorithms.adjust_brightness(img, bias=_parse_int(f, "bias", 30)),
            f"Brightness ({_parse_int(f, 'bias', 30):+d})",
        ),
        "contrast_stretch": lambda img, f: (
            algorithms.contrast_stretching(img),
            "Contrast Stretching",
        ),
        "hist_eq": lambda img, f: (
            algorithms.histogram_equalization(img),
            "Histogram Equalization",
        ),
        "gamma": lambda img, f: (
            algorithms.gamma_correction(img, gamma=_parse_float(f, "gamma", 0.6)),
            f"Gamma Correction (\u03b3={_parse_float(f, 'gamma', 0.6):.2f})",
        ),
        "median": lambda img, f: (
            algorithms.median_filter(img, ksize=_parse_int(f, "ksize", 3)),
            f"Median Filter ({_parse_int(f, 'ksize', 3)}x{_parse_int(f, 'ksize', 3)})",
        ),
        "average": lambda img, f: (
            algorithms.average_filter(img, ksize=_parse_int(f, "ksize", 3)),
            f"Average Filter ({_parse_int(f, 'ksize', 3)}x{_parse_int(f, 'ksize', 3)})",
        ),
        "glpf": lambda img, f: (
            algorithms.gaussian_low_pass(img, d0=_parse_float(f, "d0", 35.0)),
            f"Gaussian Low-Pass (D0={_parse_float(f, 'd0', 35.0):.0f})",
        ),
        "blpf": lambda img, f: (
            algorithms.butterworth_low_pass(
                img,
                d0=_parse_float(f, "d0", 35.0),
                order=_parse_int(f, "order", 2),
            ),
            f"Butterworth Low-Pass (D0={_parse_float(f, 'd0', 35.0):.0f}, n={_parse_int(f, 'order', 2)})",
        ),
        "sobel": lambda img, f: (
            algorithms.sobel_edges(img),
            "Sobel Edge Detection",
        ),
        "laplacian": lambda img, f: (
            algorithms.laplacian_edges(
                img,
                variant=f.get("variant", "4-connected"),
            ),
            f"Laplacian Edges ({f.get('variant', '4-connected')})",
        ),
        "butterworth_sharpen": lambda img, f: (
            algorithms.butterworth_sharpen(
                img,
                d0=_parse_float(f, "d0", 35.0),
                order=_parse_int(f, "order", 2),
                boost=_parse_float(f, "boost", 1.5),
            ),
            f"Butterworth Sharpen (D0={_parse_float(f, 'd0', 35.0):.0f}, k={_parse_float(f, 'boost', 1.5):.1f})",
        ),
        "ilpf": lambda img, f: (
            algorithms.ideal_low_pass(img, d0=_parse_float(f, "d0", 35.0)),
            f"Ideal Low-Pass (D0={_parse_float(f, 'd0', 35.0):.0f})",
        ),
        "ihpf": lambda img, f: (
            algorithms.ideal_high_pass(img, d0=_parse_float(f, "d0", 35.0)),
            f"Ideal High-Pass (D0={_parse_float(f, 'd0', 35.0):.0f})",
        ),
        "ghpf": lambda img, f: (
            algorithms.gaussian_high_pass(img, d0=_parse_float(f, "d0", 35.0)),
            f"Gaussian High-Pass (D0={_parse_float(f, 'd0', 35.0):.0f})",
        ),
        "edge_morphology": lambda img, f: (
            algorithms.segment_edges_morphology(
                img,
                edge_threshold=_parse_int(f, "edge_threshold", 35),
            ),
            f"Edge Segmentation + Hole Fill (T={_parse_int(f, 'edge_threshold', 35)})",
        ),
        "knn_color": lambda img, f: (
            algorithms.knn_color_segmentation(img, k=_parse_int(f, "k", 4)),
            f"KNN Color Segmentation (K={_parse_int(f, 'k', 4)})",
        ),
    }


OPERATIONS = _build_operations()


# ---------------------------------------------------------------------------
# Built-in Synthetic Sample Generators (Pure NumPy)
# ---------------------------------------------------------------------------

def _generate_sample_image(name: str) -> np.ndarray:
    """Create deterministic 480x360 test images in pure NumPy for testing filters."""
    h, w = 360, 480
    yy, xx = np.mgrid[0:h, 0:w]

    if name == "shapes":
        # Warm stone canvas with high-contrast shapes for edge/segmentation tests
        canvas = np.full((h, w, 3), [239, 232, 220], dtype=np.uint8)
        # Terracotta circle
        circle1 = (xx - 145) ** 2 + (yy - 160) ** 2 <= 68 ** 2
        canvas[circle1] = [139, 90, 43]
        # Deep espresso rectangle
        rect = (xx >= 255) & (xx <= 405) & (yy >= 75) & (yy <= 205)
        canvas[rect] = [44, 34, 30]
        # Inner cutout ring inside rectangle to demonstrate hole filling
        inner_hole = (xx >= 295) & (xx <= 365) & (yy >= 115) & (yy <= 165)
        canvas[inner_hole] = [239, 232, 220]
        # Olive triangle-like diamond at bottom
        diamond = (np.abs(xx - 240) + np.abs(yy - 275)) <= 52
        canvas[diamond] = [107, 118, 86]
        return canvas

    if name == "low_contrast":
        # Dim, low-dynamic-range scene [35..105] ideal for contrast & gamma tests
        sky = 42.0 + 38.0 * (1.0 - yy / float(h))
        hills = 55.0 + 18.0 * np.sin(xx / 45.0)
        horizon_mask = yy > (185 + 22 * np.sin(xx / 55.0))
        sun_dist = np.sqrt((xx - 340) ** 2 + (yy - 105) ** 2)
        sun = np.clip(35.0 * np.exp(-(sun_dist ** 2) / (2 * 38.0 ** 2)), 0, 35)

        lum = np.where(horizon_mask, hills * 0.72, sky + sun)
        # Subtle building silhouettes
        b1 = (xx >= 80) & (xx <= 145) & (yy >= 145) & (yy <= 265)
        b2 = (xx >= 155) & (xx <= 215) & (yy >= 120) & (yy <= 265)
        lum[b1] = 36.0
        lum[b2] = 44.0

        r = np.clip(lum * 1.06, 0, 255)
        g = np.clip(lum * 0.98, 0, 255)
        b = np.clip(lum * 0.88, 0, 255)
        return np.stack([r, g, b], axis=2).astype(np.uint8)

    if name == "palette":
        # Rich studio composition with textures & distinct colors for KNN & FFT tests
        canvas = np.zeros((h, w, 3), dtype=np.float64)
        # Smooth sky/paper background gradient
        grad_x = xx / float(w)
        grad_y = yy / float(h)
        canvas[:, :, 0] = 235 - 35 * grad_y
        canvas[:, :, 1] = 222 - 38 * grad_x
        canvas[:, :, 2] = 202 - 42 * grad_y

        # Fine high-frequency stripe patch (top-right) for FFT / sharpen visibility
        stripes = (xx >= 300) & (xx <= 440) & (yy >= 40) & (yy <= 150)
        wave = 128.0 + 95.0 * np.sin(xx * 0.45) * np.cos(yy * 0.2)
        canvas[stripes, 0] = wave[stripes] * 0.9
        canvas[stripes, 1] = wave[stripes] * 0.75
        canvas[stripes, 2] = wave[stripes] * 0.6

        # Overlapping color shapes
        c_terra = (xx - 135) ** 2 + (yy - 135) ** 2 <= 75 ** 2
        canvas[c_terra] = [168, 84, 52]

        c_sage = (xx - 225) ** 2 + (yy - 225) ** 2 <= 82 ** 2
        canvas[c_sage] = [92, 122, 96]

        c_ochre = (xx - 345) ** 2 + (yy - 245) ** 2 <= 65 ** 2
        canvas[c_ochre] = [204, 152, 68]

        c_espresso = (xx >= 55) & (xx <= 165) & (yy >= 245) & (yy <= 325)
        canvas[c_espresso] = [52, 38, 32]

        return np.clip(np.rint(canvas), 0, 255).astype(np.uint8)

    raise KeyError(f"Unknown sample image: {name}")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/sample/<sample_name>", methods=["GET"])
def get_sample(sample_name: str):
    try:
        arr = _generate_sample_image(sample_name)
    except KeyError:
        return jsonify({"error": "Sample not found."}), 404

    pil_out = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    pil_out.save(buf, format="PNG")
    return Response(buf.getvalue(), mimetype="image/png")


@app.route("/process", methods=["POST"])
def process_image():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided."}), 400

    op_name = request.form.get("operation", "").strip()
    if op_name not in OPERATIONS:
        return jsonify({"error": f"Unsupported operation: {op_name}"}), 400

    try:
        img_arr = _decode_uploaded_image(request.files["image"])
    except Exception as exc:
        return jsonify({"error": f"Could not decode image: {exc}"}), 400

    t0 = time.perf_counter()
    try:
        result_arr, op_label = OPERATIONS[op_name](img_arr, request.form)
    except Exception as exc:
        return jsonify({"error": f"Processing failed: {exc}"}), 500
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    data_url, width, height, color_mode = _encode_png_base64(result_arr)
    return jsonify(
        {
            "image": data_url,
            "width": width,
            "height": height,
            "mode": color_mode,
            "operation_label": op_label,
            "elapsed_ms": elapsed_ms,
        }
    )


@app.route("/add-noise", methods=["POST"])
def add_noise():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided."}), 400

    noise_type = request.form.get("noise_type", "salt_pepper").strip()
    try:
        img_arr = _decode_uploaded_image(request.files["image"])
    except Exception as exc:
        return jsonify({"error": f"Could not decode image: {exc}"}), 400

    t0 = time.perf_counter()
    if noise_type == "gaussian":
        sigma = _parse_float(request.form, "sigma", 25.0)
        noisy_arr = algorithms.add_gaussian_noise(img_arr, sigma=sigma)
        label = f"Gaussian Noise (\u03c3={sigma:.0f})"
    else:
        density = _parse_float(request.form, "density", 0.06)
        noisy_arr = algorithms.add_salt_and_pepper_noise(img_arr, density=density)
        label = f"Salt & Pepper Noise ({int(density * 100)}%)"
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    data_url, width, height, color_mode = _encode_png_base64(noisy_arr)
    return jsonify(
        {
            "image": data_url,
            "width": width,
            "height": height,
            "mode": color_mode,
            "operation_label": label,
            "elapsed_ms": elapsed_ms,
        }
    )


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
