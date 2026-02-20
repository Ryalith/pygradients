"""
pygradients.gradients

Create modern-looking color gradients from a list of colored 2D points and add texture.
Provides several interpolation/blending methods and texture options.

Usage:
  - Define seed points as (x, y, color) where x,y in [0,1], color is (r,g,b) 0..1 or 0..255.
  - Call generate_gradient(points, size=(W,H), method=..., **kwargs)
  - Optionally call add_grain / add_value_noise / add_vignette

Implemented interpolation / blend methods (choose via method argument):
  - 'rbf' : radial-basis weighting (Gaussian or multiquadric kernel)
  - 'idw' : inverse-distance-weighted interpolation (power parameter)
  - 'voronoi' : hard nearest-seed Voronoi (blocky)
  - 'softvoronoi' : smooth blend of nearest seeds via softmax over -distance
  - 'worley' : Worley / cellular distances -> produces cell-like gradients (optionally return distances)
  - 'linear' : linear gradient between two points (only meaningful for 2 seeds)
  - 'radial' : radial gradient from a single seed
  - 'angular' : angle-based hue blend around a center

Texture / postprocessing options:
  - add_grain(image, amount, mode)
  - add_value_noise(image, scale, octaves, amount)
  - add_vignette(image, strength)

Color interpolation spaces:
  - 'rgb' (fast, default)
  - 'hsv' (interpolates hue; uses python colorsys and is slower)

Notes:
  - Coordinates are normalized to [0,1]. Output image is float32 in [0,1] by default.
  - The implementation tries to be dependency-light (numpy + Pillow recommended for saving).
"""

from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import numpy as np

# optional: for saving/display
try:
    from PIL import Image
except Exception:
    Image = None

import colorsys
import math

# Helper types
Color = Tuple[float, float, float]
Point = Tuple[float, float, Union[Color, Tuple[int, int, int]]]


def _normalize_color(c: Union[Color, Tuple[int, int, int]]) -> np.ndarray:
    """Return color as float3 in [0,1]. Accepts 0..1 or 0..255."""
    arr = np.array(c, dtype=float)
    if arr.max() > 1.01:
        arr = arr / 255.0
    return arr.clip(0.0, 1.0)


def _points_to_arrays(points: Sequence[Point]):
    """Return xs, ys, colors (N,), colors RGB float in [0,1]."""
    pts = np.array([(p[0], p[1]) for p in points], dtype=float)
    cols = np.array([_normalize_color(p[2]) for p in points], dtype=float)
    xs = pts[:, 0]
    ys = pts[:, 1]
    return xs, ys, cols


def _grid_coords(width: int, height: int):
    xs = np.linspace(0.0, 1.0, width, endpoint=True)
    ys = np.linspace(0.0, 1.0, height, endpoint=True)
    gx, gy = np.meshgrid(xs, ys)  # gy is along rows (height)
    return gx, gy


def _as_image(arr: np.ndarray) -> np.ndarray:
    """Clamp and return float image in [0,1] shape (H,W,3)."""
    return np.clip(arr, 0.0, 1.0)


def generate_gradient(
    points: Sequence[Point],
    size: Tuple[int, int] = (1024, 1024),
    method: str = "rbf",
    kernel: str = "gaussian",
    sigma: float = 0.2,
    power: float = 2.0,
    blend_k: float = 8.0,
    voronoi_kth: int = 1,
    return_dist: bool = False,
    color_space: str = "rgb",
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """
    Generate a gradient image from seed points.

    Arguments:
      points: list of (x,y,color). x,y in [0,1]. color either 0..1 floats or 0..255 ints.
      size: (width, height)
      method: 'rbf'|'idw'|'voronoi'|'softvoronoi'|'worley'|'linear'|'radial'|'angular'
      kernel: 'gaussian'|'multiquadric' (used by rbf)
      sigma: kernel scale relative to diagonal (for gaussian), or softness in softvoronoi
      power: IDW power
      blend_k: softmax sharpness (higher -> crisper)
      voronoi_kth: for worley/voronoi k-th nearest
      return_dist: for worley return distance map as second return
      color_space: 'rgb'|'hsv' (interpolation space)

    Returns:
      image as float32 (H,W,3) in [0,1]. If return_dist=True and method=='worley', returns (img, distmap).
    """
    width, height = size
    gx, gy = _grid_coords(width, height)
    xs, ys, cols = _points_to_arrays(points)
    N = len(xs)
    # Flatten grid for vectorized distance computations
    px = gx[..., None]  # shape (H,W,1)
    py = gy[..., None]
    sx = xs.reshape((1, 1, N))
    sy = ys.reshape((1, 1, N))
    dx = px - sx
    dy = py - sy
    d2 = dx * dx + dy * dy  # squared distances (H,W,N)
    d = np.sqrt(d2 + 1e-12)

    if method == "voronoi":
        idx = np.argmin(d, axis=2)  # (H,W)
        img = cols[idx]  # fancy indexing -> (H,W,3)
        return _as_image(img)

    if method == "worley":
        # compute k-th nearest distance or distances
        # we can sort along seed axis; for k=1 it's nearest dist
        d_sorted = np.sort(d, axis=2)
        kidx = min(max(1, voronoi_kth), N) - 1
        d_k = d_sorted[..., kidx]
        # optionally produce a color blend based on distance or nearest seed
        idx = np.argmin(d, axis=2)
        base = cols[idx]
        # map distance to intensity
        # normalize distances by sqrt(2) (max diagonal)
        dnorm = d_k / math.sqrt(2.0)
        # produce a cell-like effect by modulating base color with dnorm
        img = base * (1.0 - dnorm[..., None])
        img = _as_image(img)
        if return_dist:
            return img, d_k
        return img

    if method in ("softvoronoi", "rbf", "idw"):
        # compute weights
        if method == "idw":
            with np.errstate(divide="ignore"):
                w = 1.0 / (d**power + 1e-12)
            w = w / (w.sum(axis=2, keepdims=True) + 1e-12)
        elif method == "rbf":
            if kernel == "gaussian":
                # sigma specified relative to diagonal; convert to absolute
                # d / sigma where sigma in [0,1] proportion of diag; scale factor:
                w = np.exp(-((d / (sigma + 1e-12)) ** 2))
            elif kernel == "multiquadric":
                w = np.sqrt((d**2) + (sigma**2))
                w = 1.0 / (w + 1e-12)
            else:
                raise ValueError("unknown kernel")
            w = w / (w.sum(axis=2, keepdims=True) + 1e-12)
        else:  # softvoronoi
            # use softmax on negative distances
            logits = -d / (sigma + 1e-12)
            # numeric stable softmax
            mx = logits.max(axis=2, keepdims=True)
            exp = np.exp((logits - mx) * blend_k)
            w = exp / (exp.sum(axis=2, keepdims=True) + 1e-12)

        # blend colors using weights
        # cols shape (N,3) -> broadcast to (H,W,N,3)
        cols_shaped = cols.reshape((1, 1, N, 3))
        w4 = w[..., None]  # (H,W,N,1)
        img = (w4 * cols_shaped).sum(axis=2)  # sum over seeds -> (H,W,3)

        if color_space == "hsv":
            img = _blend_in_hsv(cols, w)  # override using hsv blending
        return _as_image(img)

    if method == "linear":
        # Expect exactly 2 seeds: linear interpolation along line between them
        if N != 2:
            raise ValueError("linear method expects exactly 2 seed points")
        # Parameterize grid points onto the vector between seed0 and seed1
        sx0, sy0 = xs[0], ys[0]
        sx1, sy1 = xs[1], ys[1]
        vx, vy = sx1 - sx0, sy1 - sy0
        # projection t = ((p - s0) dot v) / dot(v,v)
        denom = (vx * vx + vy * vy) + 1e-12
        t = ((gx - sx0) * vx + (gy - sy0) * vy) / denom
        t = np.clip(t, 0.0, 1.0)[..., None]
        c0 = cols[0].reshape((1, 1, 3))
        c1 = cols[1].reshape((1, 1, 3))
        img = c0 * (1 - t) + c1 * t
        return _as_image(img)

    if method == "radial":
        if N < 1:
            raise ValueError("radial needs at least 1 seed (center)")
        # Use first seed as center and optionally use second as outer color
        center_col = cols[0]
        outer_col = cols[1] if N > 1 else np.array([0.0, 0.0, 0.0])
        # distance from center normalized
        cx, cy = xs[0], ys[0]
        dist = np.sqrt((gx - cx) ** 2 + (gy - cy) ** 2)
        t = np.clip(dist / (sigma + 1e-12), 0.0, 1.0)[..., None]
        img = center_col.reshape((1, 1, 3)) * (1 - t) + outer_col.reshape((1, 1, 3)) * t
        return _as_image(img)

    if method == "angular":
        if N < 2:
            raise ValueError("angular needs at least 2 seeds (colors around circle)")
        # Map angle from center (defaults to middle or optionally first point)
        cx, cy = (0.5, 0.5)
        if N >= 1:
            # if first point used as center override
            cx, cy = xs[0], ys[0]
        ang = np.arctan2(gy - cy, gx - cx)  # [-pi, pi]
        # map angle to [0,1)
        u = (ang + np.pi) / (2 * np.pi)
        # transform seed colors to positions by sorting by provided seed angle (or evenly spaced)
        # If user passed seed positions, use their x coordinate as angle, else evenly distribute
        seed_angles = np.mod(np.arctan2(ys - cy, xs - cx) + np.pi, 2 * np.pi) / (
            2 * np.pi
        )
        # For simplicity do circular IDW in angle domain
        seed_angles = seed_angles.reshape((1, 1, N))
        du = np.minimum(
            np.abs(u[..., None] - seed_angles), 1.0 - np.abs(u[..., None] - seed_angles)
        )
        with np.errstate(divide="ignore"):
            w = 1.0 / (du**power + 1e-12)
        w = w / (w.sum(axis=2, keepdims=True) + 1e-12)
        cols_shaped = cols.reshape((1, 1, N, 3))
        img = (w[..., None] * cols_shaped).sum(axis=2)
        return _as_image(img)

    raise ValueError(f"unknown method: {method}")


def _blend_in_hsv(cols_rgb: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """
    Convert seed colors to HSV and blend by weights (weights shape H,W,N).
    Return RGB image.
    Note: uses Python's colorsys per-seed which is slower for many seeds; acceptable for moderate sizes.
    """
    H, W, N = weights.shape
    # convert seed colors to HSV
    seed_hsv = np.array([colorsys.rgb_to_hsv(*tuple(c)) for c in cols_rgb])  # (N,3)
    # Expand and compute weighted average for hue via vector on unit circle
    hs = seed_hsv[:, 0]
    ss = seed_hsv[:, 1]
    vs = seed_hsv[:, 2]
    # Weighted sum for saturation and value
    s_img = (weights * ss.reshape((1, 1, N))).sum(axis=2)
    v_img = (weights * vs.reshape((1, 1, N))).sum(axis=2)
    # For hue circular mean:
    hx = (weights * np.cos(2 * np.pi * hs).reshape((1, 1, N))).sum(axis=2)
    hy = (weights * np.sin(2 * np.pi * hs).reshape((1, 1, N))).sum(axis=2)
    h_img = (np.arctan2(hy, hx) / (2 * np.pi)) % 1.0
    # compose hsv -> rgb
    out = np.empty((H, W, 3), dtype=float)
    for i in range(H):
        for j in range(W):
            out[i, j, :] = colorsys.hsv_to_rgb(h_img[i, j], s_img[i, j], v_img[i, j])
    return out


# ----------------------------
# Texture / noise utilities
# ----------------------------
def add_grain(
    image: np.ndarray,
    amount: float = 0.05,
    mode: str = "gaussian",
    monochrome: bool = True,
) -> np.ndarray:
    """
    Add film-like grain/noise to an image.
    amount: standard deviation for gaussian or amplitude for uniform, relative to 0..1 scale.
    mode: 'gaussian' or 'uniform'
    monochrome: if True same noise across RGB channels (grain); else separate per-channel noise.
    """
    H, W, C = image.shape
    if monochrome:
        if mode == "gaussian":
            n = np.random.normal(loc=0.0, scale=amount, size=(H, W))
        else:
            n = np.random.uniform(low=-amount, high=amount, size=(H, W))
        noise = np.repeat(n[:, :, None], 3, axis=2)
    else:
        if mode == "gaussian":
            noise = np.random.normal(loc=0.0, scale=amount, size=(H, W, 3))
        else:
            noise = np.random.uniform(low=-amount, high=amount, size=(H, W, 3))
    return _as_image(image + noise)


def _value_noise(shape: Tuple[int, int], scale: int = 8) -> np.ndarray:
    """
    Produce a single-channel value noise by generating a coarse grid of random values and bilinear interpolating.
    scale: number of cells along larger dimension (coarser -> smaller scale).
    """
    H, W = shape
    # choose grid size
    gx = max(2, int(W / scale))
    gy = max(2, int(H / scale))
    grid = np.random.rand(gy + 1, gx + 1)
    # coordinate arrays for interpolation
    xs = np.linspace(0, gx, W, endpoint=False)
    ys = np.linspace(0, gy, H, endpoint=False)
    xf = xs % 1.0
    yf = ys % 1.0
    ix = xs.astype(int)
    iy = ys.astype(int)
    # bilinear interpolation
    out = np.empty((H, W), dtype=float)
    for j in range(H):
        j0 = iy[j]
        v0 = grid[j0, ix] * (1 - xf) + grid[j0, ix + 1] * xf
        v1 = grid[j0 + 1, ix] * (1 - xf) + grid[j0 + 1, ix + 1] * xf
        out[j, :] = v0 * (1 - yf[j]) + v1 * yf[j]
    return out


def add_value_noise(
    image: np.ndarray,
    scale: int = 32,
    octaves: int = 3,
    persistence: float = 0.5,
    amount: float = 0.15,
) -> np.ndarray:
    """
    Add fractal value noise (fBm) to the image.
      scale: base scale for noise
      octaves: number of frequencies to sum
      persistence: amplitude multiplier per octave
      amount: final blending amount (0..1)
    """
    H, W, C = image.shape
    noise = np.zeros((H, W), dtype=float)
    amp = 1.0
    freq = 1.0
    max_amp = 0.0
    for _ in range(octaves):
        n = _value_noise((H, W), scale=int(max(2, scale / freq)))
        noise += n * amp
        max_amp += amp
        amp *= persistence
        freq *= 2.0
    noise = noise / (max_amp + 1e-12)
    noise = (noise - 0.5) * 2.0  # range approx [-1,1]
    return _as_image(image + (noise[..., None] * amount))


def add_vignette(
    image: np.ndarray,
    strength: float = 0.5,
    center: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    """
    Apply a vignette darkening effect. center in normalized coords (0..1). strength 0..1.
    """
    H, W, C = image.shape
    if center is None:
        cx, cy = 0.5, 0.5
    else:
        cx, cy = center
    gx, gy = _grid_coords(W, H)
    dx = gx - cx
    dy = gy - cy
    d = np.sqrt(dx * dx + dy * dy)
    # normalize by sqrt(0.5^2 + 0.5^2) = sqrt(0.5)
    dnorm = d / math.sqrt(0.5)
    mask = 1.0 - np.clip(dnorm * strength, 0.0, 1.0)
    return _as_image(image * mask[..., None])


def save_image(img: np.ndarray, path: str | Path):
    """Save float [0,1] image as PNG using Pillow if available."""
    if Image is None:
        raise RuntimeError("Pillow not installed; cannot save image.")
    arr = (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
    im = Image.fromarray(arr)
    im.save(path)


# ----------------------------
# Example convenience function
# ----------------------------
def example_modern_gradient(
    out_dir: Optional[str | Path] = None, size=(1200, 800), seed: Optional[int] = None
):
    """
    Produce a series of example gradients from a single set of seeds.
    For each method we vary a small number of method-specific parameters (kernel/sigma/power/etc)
    and produce a few texture variants (base, +grain, +value+grain+vignette). One image is saved
    per example using a filename that encodes method, kernel/params and texture.

    Arguments:
      out_dir: directory to save images (if None uses current working directory)
      size: output size (W,H)
      seed: RNG seed to reproduce seed positions
    Returns:
      list of saved file paths
    """
    import os

    if out_dir is None:
        out_dir = Path(os.getcwd()) / "examples"
    os.makedirs(out_dir, exist_ok=True)

    # Pride color codes (9 colors) to use with a single set of random positions
    pride_colors = [
        (213, 45, 0),
        (239, 118, 39),
        (255, 154, 86),
        (209, 98, 164),
        (181, 86, 144),
        (163, 2, 98),
        (91, 206, 250),
        (245, 169, 184),
        (255, 255, 255),
    ]

    rng = np.random.RandomState(seed)
    pts = rng.rand(len(pride_colors), 2)  # same seed positions used for all examples
    seeds_all = [
        (float(x), float(y), (int(c[0]), int(c[1]), int(c[2])))
        for (x, y), c in zip(pts, pride_colors)
    ]

    saved = []

    # texture presets: name -> dict of flags
    texture_presets = [
        ("base", {"value": False, "grain": False, "vignette": False}),
        ("grain", {"value": False, "grain": True, "vignette": False}),
        ("value_grain_vignette", {"value": True, "grain": True, "vignette": True}),
    ]

    # Methods and small param sweeps
    examples = []

    # RBF: vary kernel & sigma
    for kernel in ("gaussian", "multiquadric"):
        for sigma in (0.18, 0.32):
            examples.append(
                {"method": "rbf", "kernel": kernel, "sigma": sigma, "extra": {}}
            )

    # IDW: vary power
    for power in (1.5, 3.0):
        examples.append({"method": "idw", "power": power, "extra": {}})

    # softvoronoi: vary softness (sigma) and blend_k
    for sigma in (0.08, 0.25):
        for blend_k in (6.0, 12.0):
            examples.append(
                {
                    "method": "softvoronoi",
                    "sigma": sigma,
                    "blend_k": blend_k,
                    "extra": {},
                }
            )

    # Voronoi (hard)
    examples.append({"method": "voronoi", "extra": {}})

    # Worley: k-th nearest
    for kth in (1, 2):
        examples.append({"method": "worley", "voronoi_kth": kth, "extra": {}})

    # Linear: use first 2 seeds only (keeps 'single set' concept but method requirement)
    examples.append({"method": "linear", "extra": {}})

    # Radial: use first seed as center; vary sigma to control falloff
    for sigma in (0.12, 0.35):
        examples.append({"method": "radial", "sigma": sigma, "extra": {}})

    # Angular: color by angle (uses whole seed set)
    examples.append({"method": "angular", "extra": {}})

    # Iterate and generate/save
    W, H = size
    for ex in examples:
        method = ex["method"]
        # choose seed subset if method requires fewer seeds
        if method == "linear":
            seeds = seeds_all[:2]
        elif method == "radial":
            seeds = seeds_all[:2]  # center + outer
        else:
            seeds = seeds_all

        # build param kwargs for generate_gradient
        gen_kwargs = {"method": method, "size": (W, H)}
        if "kernel" in ex:
            gen_kwargs["kernel"] = ex["kernel"]
        if "sigma" in ex:
            gen_kwargs["sigma"] = ex["sigma"]
        if "power" in ex:
            gen_kwargs["power"] = ex["power"]
        if "blend_k" in ex:
            gen_kwargs["blend_k"] = ex["blend_k"]
        if "voronoi_kth" in ex:
            gen_kwargs["voronoi_kth"] = ex["voronoi_kth"]

        # generate base gradient
        try:
            img = generate_gradient(seeds, **gen_kwargs)
        except Exception as e:
            # skip invalid combinations (defensive)
            print(f"skip {method} params {gen_kwargs}: {e}")
            continue

        # apply texture presets and save each variant
        for _, flags in texture_presets:
            out = img.copy()
            applied = []
            if flags.get("value"):
                out = add_value_noise(
                    out, scale=64, octaves=3, persistence=0.5, amount=0.06
                )
                applied.append("value")
            if flags.get("grain"):
                out = add_grain(out, amount=0.03, mode="gaussian", monochrome=True)
                applied.append("grain")
            if flags.get("vignette"):
                out = add_vignette(out, strength=0.35)
                applied.append("vignette")

            # construct filename
            parts = ["modern", method]
            if "kernel" in ex:
                parts.append(ex["kernel"])
            if "sigma" in ex:
                parts.append(f"s{ex['sigma']:.2f}")
            if "power" in ex:
                parts.append(f"p{ex['power']:.2f}")
            if "blend_k" in ex:
                parts.append(f"k{ex['blend_k']:.0f}")
            if "voronoi_kth" in ex:
                parts.append(f"kth{ex['voronoi_kth']}")
            if applied:
                parts.append("_".join(applied))
            else:
                parts.append("base")
            fname = "_".join(parts) + ".png"
            fpath = os.path.join(out_dir, fname)
            try:
                save_image(out, fpath)
                saved.append(fpath)
            except Exception as e:
                print(f"failed saving {fpath}: {e}")

    return saved


# If executed as a script, produce an example image (useful for quick tests)
if __name__ == "__main__":
    demo = example_modern_gradient()
