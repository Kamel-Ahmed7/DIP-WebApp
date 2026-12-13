# Atelier DIP — Digital Image Processing Web Application

A production-ready, goal-driven Digital Image Processing (DIP) web studio built with **Python (Flask)** and **HTML5 / CSS3 / Vanilla JavaScript**, featuring a warm editorial UI and **100% from-scratch NumPy & Python** implementations of every spatial, frequency-domain, and morphological algorithm.

## Algorithmic Principles

- **Zero Pre-built Filter Libraries:** No `cv2`, `scipy`, or `scikit-image` filter calls are used anywhere.
- **Pure NumPy & Python Loops:** All convolutions, sorting windows, histograms/CDFs, 2D FFT filters, morphological dilations/erosions, and RGB color clusterings are implemented directly in [`algorithms.py`](algorithms.py).
- **Pillow Used Strictly for I/O:** `PIL.Image` is used only in [`app.py`](app.py) to decode uploaded JPG/PNG images into NumPy arrays and encode processed arrays back to PNG.
- **Automatic RGB / Grayscale Handling:** Grayscale-required operations (e.g., Binary Thresholding, Sobel, Laplacian, Edge Segmentation + Hole Filling) automatically convert RGB inputs internally using `0.299*R + 0.587*G + 0.114*B`.

## Implemented Operations (`algorithms.py`)

| Goal | Algorithms | Adjustable Parameters |
| --- | --- | --- |
| **Convert to Grayscale** | ITU-R BT.601 Luminance (`0.299R + 0.587G + 0.114B`) | — |
| **Black & White (Binary)** | Global Thresholding | Threshold `T` (`0–255`) |
| **Brighter / Darker** | Linear Bias Shift + Clipping `[0, 255]` | Bias (`-100` to `+100`) |
| **Improve Contrast** | Contrast Stretching; Histogram Equalization (PDF/CDF) | Method selector |
| **Fix Dark / Bright Image** | Power-Law Gamma Correction | Gamma `0.1–3.0` |
| **Remove Noise** | Median Filter; Average (Mean) Filter | Kernel Size `3x3` or `5x5` |
| **Blur / Smooth** | Average Filter; Gaussian LPF (FFT); Butterworth LPF (FFT) | Kernel Size / Cutoff `D0` / Order `n` |
| **Detect Edges** | Sobel Operator (`Gx`, `Gy`); Laplacian Filter | 4-connected / 8-connected |
| **Sharpen** | Butterworth High-Pass Sharpening (`1 + k * H_hp`) | `D0`, Order `n`, Boost `k` |
| **Frequency Filters** | Ideal LPF/HPF & Gaussian LPF/HPF (`fft2` / `fftshift`) | Cutoff `D0` |
| **Separate Objects** | Edge Segmentation + Morphological Hole Filling; KNN Color Segmentation | Edge Threshold `T` / Clusters `K` |

## Bonus Studio Features

- **Dynamic Parameter Sliders & Toggles:** Automatically adapt to the selected operation.
- **Synthetic Noise Lab (`/add-noise`):** Inject Salt & Pepper or Gaussian noise onto the active image to evaluate denoising filters immediately.
- **Sequential Pipeline / Chaining:** Toggle **Apply to Current Result** to stack multiple filters step-by-step, with a live breadcrumb trail and **Reset to Original**.
- **Built-in Test Plates:** Three pure-NumPy sample images served from `/sample/<name>` for instant experimentation.

## Project Structure

```text
.
├── algorithms.py          # All 11 DIP categories implemented from scratch in NumPy/Python
├── app.py                 # Flask server (/, /process, /add-noise, /sample/<name>)
├── requirements.txt       # flask, numpy, pillow
├── README.md
├── templates/
│   └── index.html         # Semantic HTML5 workspace
└── static/
    ├── css/
    │   └── style.css      # Warm beige & espresso editorial styling
    └── js/
        └── main.js        # Upload, dynamic sliders, Fetch API, chaining & download
```

## Setup & Running Locally

### 1. Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Start the Flask Server

```bash
python app.py
```

### 4. Open the Application

Visit `http://127.0.0.1:5000` in your browser, drop a JPG/PNG image (or select one of the built-in test plates), pick a goal, tune any sliders, and click **Apply Operation**.
