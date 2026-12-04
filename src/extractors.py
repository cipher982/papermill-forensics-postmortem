"""
Forensic & Control Feature Extractors for Hardware-Noise Fingerprinting.

Implements six complementary families:
  1. Classical Wavelet PRNU (Lukas-Fridrich-Goljan db4 Wiener denoiser + zero_mean_total + wiener_dft)
     - Produces both 2D spatial residual map (for aligned NCC and shift-invariant 2D FFT PCE)
     - And shift-invariant 2D FFT spectral descriptor (for FAISS/cosine ANN search)
  2. Macro-Hardware & Sensor Banding:
     - fpn_spectral: 1D row/column median fixed-pattern noise FFT power spectrum (crop/shift-invariant)
     - macro_flatfield: low-frequency 2D polynomial illumination surface + coarse flat-field & noise-floor grid
  3. Pretrained Noiseprint++ (GRIP-UNINA 17-layer DnCNN):
     - Raw 2D residual map (for aligned NCC & shift-invariant 2D FFT PCE)
     - Shift-invariant spectral + local autocorrelation + FPN + moment descriptor (for ANN retrieval)
  4. SRM Rich Model 30-Filter High-Pass Residual Bank (PyTorch/MPS):
     - Shift-invariant moments & cross-filter Gram statistics capturing PSF/ISP/demosaicing/read-noise
  5. Pretrained DINOv2 ViT-B/14+reg4 (timm, MPS):
     - Explicit biological/visual content semantic ceiling for leakage audits & duplicate filtering
  6. Container / Compression / EXIF Metadata Forensics (for Track B real-world PMC audit)
"""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pywt
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ExifTags
from scipy.ndimage import uniform_filter


# ---------------------------------------------------------------------------
# Device helper
# ---------------------------------------------------------------------------
def get_device(prefer: str = "auto") -> torch.device:
    if prefer != "auto":
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def l2_norm(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    v = np.nan_to_num(v.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    n = float(np.linalg.norm(v))
    return v / max(n, eps)


def to_luma(rgb_f32: np.ndarray) -> np.ndarray:
    if rgb_f32.ndim == 2:
        return rgb_f32.astype(np.float32)
    return (
        0.2989 * rgb_f32[:, :, 0]
        + 0.5870 * rgb_f32[:, :, 1]
        + 0.1140 * rgb_f32[:, :, 2]
    ).astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Classical Wavelet PRNU (Lukas-Fridrich-Goljan) + Zero-Mean + Wiener DFT
# ---------------------------------------------------------------------------
def _wiener_shrink_subband(subband: np.ndarray, noise_var: float) -> np.ndarray:
    """Adaptive multi-window (3, 5, 7, 9) minimum-variance Wiener shrinkage."""
    sq = subband * subband
    min_var = np.full_like(sq, np.inf)
    for win in (3, 5, 7, 9):
        loc_mean_sq = uniform_filter(sq, size=win, mode="reflect")
        loc_var = np.maximum(loc_mean_sq - noise_var, 0.0)
        min_var = np.minimum(min_var, loc_var)
    # Denoised coefficient = subband * min_var / (min_var + noise_var)
    # Residual noise coefficient = subband * noise_var / (min_var + noise_var)
    return subband * (noise_var / (min_var + noise_var + 1e-12))


def zero_mean_total(w: np.ndarray) -> np.ndarray:
    """Remove row and column means (even/odd separated for Bayer CFA safety)."""
    out = w.astype(np.float32, copy=True)
    for r0 in (0, 1):
        for c0 in (0, 1):
            sub = out[r0::2, c0::2]
            sub -= sub.mean(axis=0, keepdims=True)
            sub -= sub.mean(axis=1, keepdims=True)
            out[r0::2, c0::2] = sub
    return out


def wiener_dft(w: np.ndarray, sigma: float | None = None) -> np.ndarray:
    """2D DFT Wiener filter to suppress periodic artifacts (JPEG 8x8 grid, banding)."""
    f = np.fft.fft2(w.astype(np.float32))
    f_mag = np.abs(f)
    if sigma is None:
        sigma = float(np.std(w)) + 1e-8
    noise_var = (sigma * sigma) * w.size
    mag_sq = f_mag * f_mag
    min_var = np.full_like(mag_sq, np.inf)
    for win in (3, 5, 7, 9):
        loc = uniform_filter(mag_sq, size=win, mode="wrap")
        min_var = np.minimum(min_var, np.maximum(loc - noise_var, 0.0))
    # Suppress periodic spikes (high local spectral energy) -> keep flat white noise floor
    gain = noise_var / (min_var + noise_var + 1e-12)
    out = np.fft.ifft2(f * gain).real.astype(np.float32)
    return out


def extract_prnu_map(rgb_f32: np.ndarray, sigma_u8: float = 3.0) -> np.ndarray:
    """
    Extract classical wavelet PRNU noise residual map W (H, W) in float32.
    """
    y = to_luma(rgb_f32) * 255.0
    noise_var = sigma_u8 * sigma_u8
    max_level = min(4, pywt.dwt_max_level(min(y.shape), "db4"))
    coeffs = pywt.wavedec2(y, "db4", mode="symmetric", level=max(1, max_level))
    # Zero out approximation (low-frequency image content)
    new_coeffs: list[Any] = [np.zeros_like(coeffs[0])]
    for cH, cV, cD in coeffs[1:]:
        new_coeffs.append(
            (
                _wiener_shrink_subband(cH, noise_var),
                _wiener_shrink_subband(cV, noise_var),
                _wiener_shrink_subband(cD, noise_var),
            )
        )
    w = pywt.waverec2(new_coeffs, "db4", mode="symmetric")
    w = w[: y.shape[0], : y.shape[1]].astype(np.float32)
    w = zero_mean_total(w)
    w = wiener_dft(w)
    # Normalize to zero mean, unit std
    w = w - float(w.mean())
    std = float(w.std())
    if std > 1e-8:
        w = w / std
    return w


def spectral_radial_azimuthal_descriptor(residual_2d: np.ndarray, n_rad: int = 32, n_azi: int = 32) -> np.ndarray:
    """
    Shift-invariant 2D FFT log-magnitude radial + azimuthal spectrum + local autocorrelation lags.
    Captures periodic sensor/ISP/resampling/PSF signatures independent of spatial crop offset.
    """
    r = residual_2d.astype(np.float32)
    r = r - float(r.mean())
    std = float(r.std())
    if std > 1e-8:
        r = r / std

    h, w = r.shape
    win_y = np.hanning(h).astype(np.float32)
    win_x = np.hanning(w).astype(np.float32)
    rw = r * (win_y[:, None] * win_x[None, :])

    spec = np.fft.fftshift(np.abs(np.fft.fft2(rw)))
    log_spec = np.log1p(spec)

    cy, cx = h / 2.0, w / 2.0
    yy, xx = np.ogrid[:h, :w]
    dy = (yy - cy) / max(cy, 1.0)
    dx = (xx - cx) / max(cx, 1.0)
    rad = np.sqrt(dy * dy + dx * dx)
    ang = (np.arctan2(dy, dx) + np.pi) / (2.0 * np.pi)  # [0, 1)

    rad_bins = np.linspace(0.02, 1.0, n_rad + 1)
    rad_feat = np.zeros(n_rad, dtype=np.float32)
    for i in range(n_rad):
        m = (rad >= rad_bins[i]) & (rad < rad_bins[i + 1])
        if np.any(m):
            rad_feat[i] = float(log_spec[m].mean())

    azi_bins = np.linspace(0.0, 1.0, n_azi + 1)
    mid_mask = (rad >= 0.08) & (rad <= 0.95)
    azi_feat = np.zeros(n_azi, dtype=np.float32)
    for i in range(n_azi):
        m = mid_mask & (ang >= azi_bins[i]) & (ang < azi_bins[i + 1])
        if np.any(m):
            azi_feat[i] = float(log_spec[m].mean())

    # Local 2D spatial autocorrelation lags (-3..3 x -3..3, excluding (0,0)) -> 48 dims
    # Captures demosaicing, resampling kernels, and sensor cross-talk shift-invariantly!
    ac_vals: list[float] = []
    for dy_lag in range(-3, 4):
        for dx_lag in range(-3, 4):
            if dy_lag == 0 and dx_lag == 0:
                continue
            y0a, y1a = max(0, dy_lag), h + min(0, dy_lag)
            x0a, x1a = max(0, dx_lag), w + min(0, dx_lag)
            y0b, y1b = max(0, -dy_lag), h + min(0, -dy_lag)
            x0b, x1b = max(0, -dx_lag), w + min(0, -dx_lag)
            a = r[y0a:y1a, x0a:x1a]
            b = r[y0b:y1b, x0b:x1b]
            ac_vals.append(float(np.mean(a * b)))

    # Robust marginal moments (6 dims)
    q = np.percentile(r, [1, 5, 25, 75, 95, 99]).astype(np.float32)
    kurt = float(np.mean(r**4))
    skew = float(np.mean(r**3))

    # Normalize radial & azimuthal profiles to zero-mean so global energy doesn't dominate
    rad_feat = rad_feat - rad_feat.mean()
    azi_feat = azi_feat - azi_feat.mean()
    feat = np.concatenate(
        [
            l2_norm(rad_feat),
            l2_norm(azi_feat),
            l2_norm(np.array(ac_vals, dtype=np.float32)),
            l2_norm(np.concatenate([q, np.array([skew, kurt], dtype=np.float32)])),
        ]
    )
    return l2_norm(feat)


# ---------------------------------------------------------------------------
# 2. Macro-Hardware: 1D FPN Banding (Shift-Invariant) + Flat-Field Surface (Full-Frame)
# ---------------------------------------------------------------------------
def extract_fpn_spectral(rgb_f32: np.ndarray, n_bins: int = 64) -> np.ndarray:
    """
    Shift- & crop-invariant 1D sCMOS/CCD row & column fixed-pattern banding spectrum.
    Uses median aggregation across rows/cols after high-pass background removal to reject
    biological objects (cells, nuclei, blot bands).
    """
    y = to_luma(rgb_f32)
    bg = cv2.GaussianBlur(y, (0, 0), sigmaX=12.0)
    hp = y - bg

    col_prof = np.median(hp, axis=0).astype(np.float32)
    row_prof = np.median(hp, axis=1).astype(np.float32)

    def _spec1d(p: np.ndarray) -> np.ndarray:
        p = p - float(p.mean())
        std = float(p.std())
        if std > 1e-8:
            p = p / std
        pw = p * np.hanning(len(p)).astype(np.float32)
        mag = np.log1p(np.abs(np.fft.rfft(pw)))
        # Drop DC, interpolate onto fixed n_bins grid (normalized frequency 0..Nyquist)
        mag = mag[1:]
        if len(mag) < 2:
            return np.zeros(n_bins, dtype=np.float32)
        x_old = np.linspace(0.0, 1.0, len(mag))
        x_new = np.linspace(0.0, 1.0, n_bins)
        interp = np.interp(x_new, x_old, mag).astype(np.float32)
        interp -= interp.mean()
        return l2_norm(interp)

    # Also compute ratio of col-FPN energy to row-FPN energy (sCMOS column readout asymmetry!)
    c_std = float(np.std(col_prof))
    r_std = float(np.std(row_prof))
    hp_std = float(np.std(hp)) + 1e-8
    asym = np.array(
        [
            c_std / hp_std,
            r_std / hp_std,
            (c_std - r_std) / (c_std + r_std + 1e-8),
            float(np.mean(np.abs(np.diff(col_prof)))) / (c_std + 1e-8),
            float(np.mean(np.abs(np.diff(row_prof)))) / (r_std + 1e-8),
        ],
        dtype=np.float32,
    )
    return l2_norm(np.concatenate([_spec1d(col_prof), _spec1d(row_prof), l2_norm(asym) * 0.5]))


def extract_macro_flatfield(rgb_f32: np.ndarray) -> np.ndarray:
    """
    Full-frame low-frequency illumination surface (2D degree-3 polynomial vignetting)
    + coarse 8x8 illumination map + coarse 8x8 spatial noise-floor variance map.
    Spatially anchored: strong on uncropped full-frame captures, expected to degrade under random T1 crop.
    """
    y = to_luma(rgb_f32)
    h, w = y.shape
    # Heavy smoothing to isolate lamp/lens illumination surface
    smooth = cv2.GaussianBlur(y, (0, 0), sigmaX=max(8.0, min(h, w) / 20.0))
    smooth_norm = (smooth - float(smooth.mean())) / (float(smooth.std()) + 1e-8)

    # Fit 2D degree-3 polynomial on 32x32 grid (10 basis terms)
    g = cv2.resize(smooth_norm, (32, 32), interpolation=cv2.INTER_AREA)
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, 32), np.linspace(-1.0, 1.0, 32), indexing="ij")
    basis = np.stack(
        [
            np.ones_like(xx),
            xx,
            yy,
            xx * xx,
            xx * yy,
            yy * yy,
            xx**3,
            (xx**2) * yy,
            xx * (yy**2),
            yy**3,
        ],
        axis=-1,
    ).reshape(-1, 10)
    coeffs, _, _, _ = np.linalg.lstsq(basis, g.reshape(-1), rcond=None)
    poly_feat = l2_norm(coeffs[1:].astype(np.float32))  # drop DC

    # Coarse 8x8 flat-field illumination grid
    grid8 = cv2.resize(smooth_norm, (8, 8), interpolation=cv2.INTER_AREA).reshape(-1)
    grid8 = l2_norm(grid8 - grid8.mean())

    # Coarse 8x8 spatial high-pass noise floor (sensor gain / vignetting noise variation)
    hp = y - cv2.GaussianBlur(y, (0, 0), sigmaX=2.0)
    hp_abs = cv2.resize(np.abs(hp), (8, 8), interpolation=cv2.INTER_AREA).reshape(-1)
    hp_abs = l2_norm(hp_abs - hp_abs.mean())

    return l2_norm(np.concatenate([poly_feat, grid8, hp_abs]))


# ---------------------------------------------------------------------------
# 3. Pretrained Noiseprint++ (GRIP-UNINA 17-layer DnCNN)
# ---------------------------------------------------------------------------
class NoiseprintPPExtractor:
    def __init__(self, weights_path: Path, dncnn_py_path: Path, device: torch.device):
        spec = importlib.util.spec_from_file_location("trufor_dncnn", str(dncnn_py_path))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        num_levels = 17
        self.net: nn.Module = mod.make_net(
            3,
            kernels=[3] * num_levels,
            features=[64] * (num_levels - 1) + [1],
            bns=[False] + [True] * (num_levels - 2) + [False],
            acts=["relu"] * (num_levels - 1) + ["linear"],
            dilats=[1] * num_levels,
            bn_momentum=0.1,
            padding=1,
        )
        dat = torch.load(str(weights_path), map_location="cpu", weights_only=False)
        sd = dat["network"] if isinstance(dat, dict) and "network" in dat else dat
        self.net.load_state_dict(sd, strict=True)
        self.net.eval().to(device)
        self.device = device

    @torch.no_grad()
    def extract_map(self, rgb_f32: np.ndarray) -> np.ndarray:
        """Return 2D Noiseprint++ residual map (H, W) in float32, zero-mean unit-std."""
        x = torch.from_numpy(rgb_f32).permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=torch.float32)
        out = self.net(x)[0, 0].detach().cpu().numpy().astype(np.float32)
        out -= float(out.mean())
        std = float(out.std())
        if std > 1e-8:
            out /= std
        return out

    def extract_descriptor(self, np_map: np.ndarray) -> np.ndarray:
        """Shift-invariant descriptor from Noiseprint++ residual map (spectral + autocorr + FPN)."""
        spec_desc = spectral_radial_azimuthal_descriptor(np_map, n_rad=32, n_azi=32)
        # Also 1D FPN spectrum of Noiseprint++ residual (captures line-wise camera traces)
        col_p = np.median(np_map, axis=0)
        row_p = np.median(np_map, axis=1)

        def _s1(p: np.ndarray, nb: int = 32) -> np.ndarray:
            p = p - float(p.mean())
            mag = np.log1p(np.abs(np.fft.rfft(p * np.hanning(len(p)))))[1:]
            if len(mag) < 2:
                return np.zeros(nb, dtype=np.float32)
            v = np.interp(np.linspace(0, 1, nb), np.linspace(0, 1, len(mag)), mag).astype(np.float32)
            return l2_norm(v - v.mean())

        return l2_norm(np.concatenate([spec_desc, _s1(col_p) * 0.7, _s1(row_p) * 0.7]))


# ---------------------------------------------------------------------------
# 4. SRM 30-Filter Steganalysis Rich Model High-Pass Bank (PyTorch/MPS)
# ---------------------------------------------------------------------------
def _build_srm_kernels() -> np.ndarray:
    """Build 30 canonical zero-sum SRM high-pass filters padded to 5x5."""
    kernels: list[np.ndarray] = []

    def pad5(k: np.ndarray) -> np.ndarray:
        out = np.zeros((5, 5), dtype=np.float32)
        kh, kw = k.shape
        y0 = (5 - kh) // 2
        x0 = (5 - kw) // 2
        out[y0 : y0 + kh, x0 : x0 + kw] = k
        return out

    # 1st order (4 directions)
    for k in [
        np.array([[0, 0, 0], [0, -1, 1], [0, 0, 0]], np.float32),
        np.array([[0, 0, 0], [0, -1, 0], [0, 1, 0]], np.float32),
        np.array([[0, 0, 0], [0, -1, 0], [0, 0, 1]], np.float32),
        np.array([[0, 0, 0], [0, -1, 0], [1, 0, 0]], np.float32),
    ]:
        kernels.append(pad5(k))

    # 2nd order (4 directions)
    for k in [
        np.array([[0, 0, 0], [1, -2, 1], [0, 0, 0]], np.float32) / 2.0,
        np.array([[0, 1, 0], [0, -2, 0], [0, 1, 0]], np.float32) / 2.0,
        np.array([[1, 0, 0], [0, -2, 0], [0, 0, 1]], np.float32) / 2.0,
        np.array([[0, 0, 1], [0, -2, 0], [1, 0, 0]], np.float32) / 2.0,
    ]:
        kernels.append(pad5(k))

    # 3rd order (4 directions)
    k3h = np.array([[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 1, -3, 3, -1], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]], np.float32) / 3.0
    kernels.append(k3h)
    kernels.append(k3h.T)
    k3d = np.zeros((5, 5), np.float32)
    k3d[0, 0], k3d[1, 1], k3d[2, 2], k3d[3, 3] = 1, -3, 3, -1
    kernels.append(k3d / 3.0)
    kernels.append(np.fliplr(k3d) / 3.0)

    # Square 3x3 (KB kernel) & Laplacian variants
    kb = np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], np.float32) / 4.0
    kernels.append(pad5(kb))
    lap4 = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32) / 4.0
    kernels.append(pad5(lap4))
    lap8 = np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], np.float32) / 8.0
    kernels.append(pad5(lap8))

    # 3x3 Edge kernels (4 orientations)
    e3 = np.array([[-1, 2, -1], [2, -4, 2], [0, 0, 0]], np.float32) / 4.0
    for rot in range(4):
        kernels.append(pad5(np.rot90(e3, rot)))

    # 5x5 Square kernel
    sq5 = np.array(
        [
            [-1, 2, -2, 2, -1],
            [2, -6, 8, -6, 2],
            [-2, 8, -12, 8, -2],
            [2, -6, 8, -6, 2],
            [-1, 2, -2, 2, -1],
        ],
        np.float32,
    ) / 12.0
    kernels.append(sq5)

    # 5x5 Edge kernels (4 orientations)
    e5 = sq5.copy()
    e5[3:, :] = 0.0
    e5[2, :] = np.array([-2, 8, -12, 8, -2], np.float32) / 24.0
    e5 -= e5.mean()
    for rot in range(4):
        kernels.append(np.rot90(e5, rot))

    # Bayer CFA / checkerboard / 2x2 difference kernels (6 kernels)
    for k in [
        np.array([[1, -1], [-1, 1]], np.float32) / 2.0,
        np.array([[1, 0, -1], [0, 0, 0], [-1, 0, 1]], np.float32) / 2.0,
        np.array([[0, 1, 0], [-1, 0, -1], [0, 1, 0]], np.float32) / 2.0,
        np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32) / 4.0,
        np.array([[-1, 0, 2, 0, -1]], np.float32) / 2.0,
        np.array([[-1], [0], [2], [0], [-1]], np.float32) / 2.0,
    ]:
        kernels.append(pad5(k))

    arr = np.stack(kernels[:30], axis=0)[:, None, :, :]  # (30, 1, 5, 5)
    return arr


class SRMRichExtractor:
    """Shift-invariant 30-filter SRM high-pass residual moment + cross-filter correlation descriptor."""

    def __init__(self, device: torch.device):
        self.device = device
        w = torch.from_numpy(_build_srm_kernels()).to(device)
        self.weight = w  # (30, 1, 5, 5)

    @torch.no_grad()
    def extract(self, rgb_f32: np.ndarray) -> np.ndarray:
        y = to_luma(rgb_f32)
        t = torch.from_numpy(y).unsqueeze(0).unsqueeze(0).to(self.device)
        resp = F.conv2d(t, self.weight, padding=2)[0]  # (30, H, W)
        # Drop 4px border artifacts
        if resp.shape[1] > 16 and resp.shape[2] > 16:
            resp = resp[:, 4:-4, 4:-4]
        flat = resp.reshape(30, -1)
        # Robustly truncate extreme foreground biological edges at +/- 3*MAD
        med = flat.median(dim=1, keepdim=True).values
        mad = (flat - med).abs().median(dim=1, keepdim=True).values.clamp_min(1e-5)
        z = ((flat - med) / (1.4826 * mad)).clamp(-4.0, 4.0)

        # Per-filter stats: log-scale MAD, mean|z|, std(z), kurtosis(z) -> 120 dims
        log_mad = torch.log1p(mad[:, 0] * 100.0)
        mean_abs = z.abs().mean(dim=1)
        std_z = z.std(dim=1)
        kurt_z = (z**4).mean(dim=1) / (std_z**4 + 1e-6)

        # Normalized cross-filter correlation matrix upper triangle (subsample pixels for speed)
        step = max(1, z.shape[1] // 16384)
        zs = z[:, ::step]
        zs = zs - zs.mean(dim=1, keepdim=True)
        zs = zs / (zs.norm(dim=1, keepdim=True).clamp_min(1e-6))
        corr = (zs @ zs.T).cpu().numpy()
        tri = corr[np.triu_indices(30, k=1)]  # 435 dims

        # Also RGB cross-channel residual correlation (captures Bayer CFA & color-camera demosaicing!)
        if rgb_f32.ndim == 3 and rgb_f32.shape[2] == 3:
            c_t = torch.from_numpy(rgb_f32).permute(2, 0, 1).unsqueeze(1).to(self.device)  # (3, 1, H, W)
            kb = self.weight[12:13]  # KB 3x3 high-pass kernel
            ch_hp = F.conv2d(c_t, kb, padding=2)[:, 0, 4:-4, 4:-4].reshape(3, -1)
            ch_hp = ch_hp - ch_hp.mean(dim=1, keepdim=True)
            ch_hp = ch_hp / ch_hp.norm(dim=1, keepdim=True).clamp_min(1e-6)
            cc = (ch_hp @ ch_hp.T).cpu().numpy()
            rgb_corr = np.array([cc[0, 1], cc[0, 2], cc[1, 2]], dtype=np.float32)
        else:
            rgb_corr = np.ones(3, dtype=np.float32)

        stats_vec = np.concatenate(
            [
                l2_norm(log_mad.cpu().numpy() - float(log_mad.mean())),
                l2_norm(mean_abs.cpu().numpy() - float(mean_abs.mean())),
                l2_norm(kurt_z.cpu().numpy() - float(kurt_z.mean())),
                l2_norm(tri) * 1.5,
                rgb_corr * 0.3,
            ]
        )
        return l2_norm(stats_vec)


# ---------------------------------------------------------------------------
# 5. Pretrained DINOv2 ViT-B/14+reg4 (Semantic Content-Leakage Ceiling)
# ---------------------------------------------------------------------------
class DINOv2Extractor:
    def __init__(self, device: torch.device, model_name: str = "vit_base_patch14_reg4_dinov2.lvd142m"):
        import timm

        self.device = device
        self.model = timm.create_model(model_name, pretrained=True, num_classes=0).eval().to(device)
        cfg = timm.data.resolve_model_data_config(self.model)
        self.img_size = cfg["input_size"][-1]
        self.mean = torch.tensor(cfg["mean"], device=device, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(cfg["std"], device=device, dtype=torch.float32).view(1, 3, 1, 1)

    @torch.no_grad()
    def extract(self, rgb_f32: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(rgb_f32).permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=torch.float32)
        x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        x = (x - self.mean) / self.std
        feat = self.model(x)[0].detach().cpu().numpy().astype(np.float32)
        return l2_norm(feat)


# ---------------------------------------------------------------------------
# 6. Batched 2D Spatial Correlation: Zero-Shift NCC & Full-Shift 2D FFT PCE
# ---------------------------------------------------------------------------
def compute_aligned_ncc_matrix(maps: list[np.ndarray]) -> np.ndarray:
    """
    Fast exact zero-shift Normalized Cross-Correlation matrix for equal-size residual maps.
    """
    n = len(maps)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float32)
    h = min(m.shape[0] for m in maps)
    w = min(m.shape[1] for m in maps)
    mat = np.empty((n, h * w), dtype=np.float32)
    for i, m in enumerate(maps):
        # Center-crop to common (h, w) if minor mismatch
        y0 = (m.shape[0] - h) // 2
        x0 = (m.shape[1] - w) // 2
        v = m[y0 : y0 + h, x0 : x0 + w].reshape(-1).astype(np.float32)
        v = v - float(v.mean())
        norm = float(np.linalg.norm(v))
        mat[i] = v / max(norm, 1e-8)
    sim = mat @ mat.T
    np.clip(sim, -1.0, 1.0, out=sim)
    return sim


@torch.no_grad()
def compute_fft_pce_pairs(
    maps: list[np.ndarray],
    pair_indices: np.ndarray,
    device: torch.device,
    max_side: int = 512,
    neigh_radius: int = 5,
    batch_size: int = 256,
) -> np.ndarray:
    """
    Compute exact Peak-to-Correlation Energy (PCE) across ALL 2D cyclic shifts for specified
    (i, j) pairs using batched GPU/MPS 2D FFT cross-correlation.
    NOTE: On MPS, torch.fft can have float32 precision quirks on odd sizes; we pad/crop to even max_side.
    """
    if len(pair_indices) == 0:
        return np.zeros(0, dtype=np.float32)

    h = min(max_side, min(m.shape[0] for m in maps))
    w = min(max_side, min(m.shape[1] for m in maps))
    h = h - (h % 2)
    w = w - (w % 2)

    # Precompute rfft2 of all maps on CPU/device (using CPU if MPS complex FFT unsupported)
    fft_dev = device if device.type == "cuda" else torch.device("cpu")
    stack = np.empty((len(maps), h, w), dtype=np.float32)
    for idx, m in enumerate(maps):
        y0 = (m.shape[0] - h) // 2
        x0 = (m.shape[1] - w) // 2
        c = m[y0 : y0 + h, x0 : x0 + w].astype(np.float32)
        c = c - float(c.mean())
        std = float(c.std())
        if std > 1e-8:
            c = c / std
        stack[idx] = c

    t_stack = torch.from_numpy(stack).to(fft_dev)
    f_all = torch.fft.rfft2(t_stack)  # (N, h, w//2 + 1)

    pce_out = np.empty(len(pair_indices), dtype=np.float32)
    for start in range(0, len(pair_indices), batch_size):
        chunk = pair_indices[start : start + batch_size]
        ii = torch.from_numpy(chunk[:, 0]).to(fft_dev, dtype=torch.long)
        jj = torch.from_numpy(chunk[:, 1]).to(fft_dev, dtype=torch.long)
        cc = torch.fft.irfft2(f_all[ii] * torch.conj(f_all[jj]), s=(h, w))  # (B, h, w)

        # Find peak magnitude and location per pair
        flat = cc.reshape(cc.shape[0], -1)
        abs_flat = flat.abs()
        peak_idx = abs_flat.argmax(dim=1)
        peak_val = flat.gather(1, peak_idx.unsqueeze(1)).squeeze(1)
        py = peak_idx // w
        px = peak_idx % w

        # Compute floor energy excluding (2*neigh_radius+1)^2 box around peak (cyclic)
        total_sq = (flat * flat).sum(dim=1)
        B = cc.shape[0]
        box_sq = torch.zeros(B, device=fft_dev, dtype=torch.float32)
        for dy in range(-neigh_radius, neigh_radius + 1):
            yy = (py + dy) % h
            for dx in range(-neigh_radius, neigh_radius + 1):
                xx = (px + dx) % w
                v = cc[torch.arange(B, device=fft_dev), yy, xx]
                box_sq += v * v
        n_floor = float(h * w - (2 * neigh_radius + 1) ** 2)
        floor_energy = ((total_sq - box_sq).clamp_min(1e-8)) / max(n_floor, 1.0)
        pce = (peak_val * peak_val / floor_energy) * torch.sign(peak_val)
        pce_out[start : start + len(chunk)] = pce.cpu().numpy()

    return pce_out


# ---------------------------------------------------------------------------
# 7. Container, EXIF, ICC Profile, and JPEG Quantization Forensics (Track B)
# ---------------------------------------------------------------------------
def extract_container_metadata(path: str | Path) -> dict[str, Any]:
    """Extract forensic container metadata from published/supplementary figure files."""
    p = Path(path)
    meta: dict[str, Any] = {
        "file_ext": p.suffix.lower(),
        "file_size_bytes": p.stat().st_size if p.exists() else 0,
        "width": 0,
        "height": 0,
        "mode": "",
        "format": "",
        "dpi": "",
        "icc_sha256": "",
        "qtable_sha256": "",
        "qtable_luma_mean": -1.0,
        "exif_software": "",
        "exif_make": "",
        "exif_model": "",
        "exif_datetime": "",
        "subsampling": "",
    }
    try:
        with Image.open(p) as im:
            meta["width"], meta["height"] = im.size
            meta["mode"] = str(im.mode)
            meta["format"] = str(im.format or "")
            if "dpi" in im.info:
                meta["dpi"] = str(im.info["dpi"])
            if "icc_profile" in im.info and im.info["icc_profile"]:
                meta["icc_sha256"] = hashlib.sha256(im.info["icc_profile"]).hexdigest()[:16]
            qt = getattr(im, "quantization", None)
            if qt:
                qt_bytes = b"".join(bytes(qt[k]) for k in sorted(qt.keys()))
                meta["qtable_sha256"] = hashlib.sha256(qt_bytes).hexdigest()[:16]
                if 0 in qt:
                    meta["qtable_luma_mean"] = float(np.mean(qt[0]))
            # EXIF / TIFF tags
            exif = im.getexif()
            if exif:
                tag_map = {ExifTags.TAGS.get(k, str(k)): str(v) for k, v in exif.items()}
                meta["exif_software"] = tag_map.get("Software", "")[:80]
                meta["exif_make"] = tag_map.get("Make", "")[:80]
                meta["exif_model"] = tag_map.get("Model", "")[:80]
                meta["exif_datetime"] = tag_map.get("DateTime", "")[:40]
            # PNG text chunks (e.g., ImageJ / Photoshop / matplotlib / GraphPad)
            for k in ("Software", "software", "Creator", "Author", "Description"):
                if k in im.info and not meta["exif_software"]:
                    meta["exif_software"] = str(im.info[k])[:80]
    except Exception:
        pass
    return meta
