# 🧱 Anisotropy Analysis in 3D Gaussian Splatting — LEGO 2×2 Brick

**STA306 Statistical Computing Project**

---

## Overview

This project applies **3D Gaussian Splatting** to 16 rendered views of a real LEGO 2×2 brick (from the Kaggle LEGO Brick Images dataset) and analyses whether the fitted 3D Gaussians capture the **anisotropic correlation** present in the scene.

---

## Input: 16 Multi-View Images

16 camera views uniformly distributed around the LEGO brick (22.5° azimuth steps):

![Input Views](plots/01_input_vs_render.png)

---

## Project Structure

```
lego_3dgs/
├── images/                     # 16 rendered LEGO views (0001.png – 0016.png)
├── plots/
│   ├── 01_input_vs_render.png  # All 16 views: input vs render
│   ├── 02_loss_curve.png       # Training loss over iterations
│   ├── 03_anisotropy_hist.png  # Anisotropy ratio distribution
│   ├── 04_sigma_scatter.png    # Major vs minor axis scatter
│   ├── 05_positions_3d.png     # 3D Gaussian positions
│   ├── 06_scale_distributions.png  # σ_x, σ_y, σ_z histograms
│   └── 07_aniso_vs_height.png  # Anisotropy vs vertical position
├── results/
│   ├── losses.npy              # Training loss per iteration
│   └── params.npy              # Final Gaussian parameters
├── gaussian_splat_3d.py        # Main pipeline
├── report.md                   # Full written report
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
pip install -r requirements.txt
python gaussian_splat_3d.py
```

---

## Key Results

| Metric | Value |
|--------|-------|
| Number of 3D Gaussians | 100 |
| Number of views | 16 |
| Mean anisotropy ratio (σ_major/σ_minor) | **1.662** |
| Median anisotropy ratio | **1.580** |
| Gaussians with ratio > 1.5 | **59%** |
| Gaussians with ratio > 2.0 | **19%** |

### Anisotropy Distribution
![Anisotropy Hist](plots/03_anisotropy_hist.png)

### Major vs Minor Scale
![Sigma Scatter](plots/04_sigma_scatter.png)

### Scale per Axis (σ_x, σ_y, σ_z)
![Scale Dist](plots/06_scale_distributions.png)

### Anisotropy vs Height
![Aniso Height](plots/07_aniso_vs_height.png)

---

## Key Finding

The 3D Gaussians exhibit a **mean anisotropy ratio of 1.66**, with **59% of splats having ratio > 1.5**. Gaussians are vertically compressed (smaller σ_y) and horizontally extended (larger σ_x, σ_z), matching the flat top/bottom and wider sides of the LEGO brick. Gaussians near the stud region show lower anisotropy (studs are cylindrical), while those on flat faces show higher anisotropy. This confirms that 3D Gaussian Splatting successfully captures real anisotropic structure from multi-view images.

---

## References

1. Kerbl et al. (2023). *3D Gaussian Splatting for Real-Time Radiance Field Rendering.* SIGGRAPH.
2. Hazelzet, J. (2019). *LEGO Brick Images Dataset.* Kaggle.
3. Zwicker et al. (2001). *EWA Splatting.* IEEE TVCG.
