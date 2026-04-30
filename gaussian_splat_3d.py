"""
gaussian_splat_3d.py
====================
3D Gaussian Splatting on 16 real rendered views of a LEGO 2x2 brick.

Pipeline:
  1. Load 16 multi-view images (camera orbiting the brick)
  2. Assign known camera poses (uniformly spaced around object)
  3. Initialise N 3D Gaussians (position, 3D covariance, colour, opacity)
  4. For each training step:
       - Project each 3D Gaussian onto each camera view (splatting)
       - Alpha-composite the splats → rendered image
       - Compute MSE loss vs real image
       - Update Gaussian parameters via gradient descent
  5. Analyse anisotropy of learned 3D Gaussians
  6. Save all plots and results
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from PIL import Image
import os, csv, time

np.random.seed(42)
os.makedirs("results", exist_ok=True)
os.makedirs("plots",   exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# 1. Load all 16 views
# ─────────────────────────────────────────────────────────────────────────────
IMG_DIR = "images"
IMG_SIZE = 128   # resize for speed
N_VIEWS  = 16

images = []
for i in range(1, N_VIEWS + 1):
    path = os.path.join(IMG_DIR, f"{i:04d}.png")
    img  = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
    images.append(np.array(img, dtype=np.float32) / 255.0)

images = np.stack(images)   # (16, H, W, 3)
H, W   = IMG_SIZE, IMG_SIZE
print(f"Loaded {N_VIEWS} views, each {W}x{H} px")

# ─────────────────────────────────────────────────────────────────────────────
# 2. Camera poses — 16 cameras uniformly spaced around the brick at elevation
#    The dataset rotates the brick in 22.5° steps (360/16 = 22.5°)
# ─────────────────────────────────────────────────────────────────────────────
def make_cameras(n_views, radius=3.0, elevation=30.0):
    """
    Returns list of (R, t) camera extrinsics.
    Camera looks at origin. Azimuth rotates 360/n uniformly.
    """
    cameras = []
    el_rad  = np.radians(elevation)
    for i in range(n_views):
        az_rad = 2 * np.pi * i / n_views
        # Camera position in world space
        cx = radius * np.cos(el_rad) * np.cos(az_rad)
        cy = radius * np.sin(el_rad)
        cz = radius * np.cos(el_rad) * np.sin(az_rad)
        cam_pos = np.array([cx, cy, cz])

        # Look-at: z-axis points from camera to origin
        z_axis = -cam_pos / np.linalg.norm(cam_pos)
        # up = world y, orthogonalise
        up     = np.array([0., 1., 0.])
        x_axis = np.cross(up, z_axis)
        if np.linalg.norm(x_axis) < 1e-6:
            up = np.array([1., 0., 0.])
            x_axis = np.cross(up, z_axis)
        x_axis /= np.linalg.norm(x_axis)
        y_axis  = np.cross(z_axis, x_axis)

        R = np.stack([x_axis, y_axis, z_axis], axis=0)   # (3,3)
        t = -R @ cam_pos                                  # (3,)
        cameras.append((R, t))
    return cameras

cameras = make_cameras(N_VIEWS)

# Intrinsics: simple pinhole, focal = W/2 (60° FOV)
focal = W / 2.0
cx_i  = W / 2.0
cy_i  = H / 2.0

def project(points_3d, R, t):
    """
    Project Nx3 world points onto image plane.
    Returns Nx2 pixel coords and Nx1 depths.
    """
    cam = (R @ points_3d.T).T + t          # (N,3) in camera space
    depth = cam[:, 2]
    px = focal * cam[:, 0] / (depth + 1e-8) + cx_i
    py = focal * cam[:, 1] / (depth + 1e-8) + cy_i
    return np.stack([px, py], axis=1), depth

# ─────────────────────────────────────────────────────────────────────────────
# 3. Initialise 3D Gaussians
# ─────────────────────────────────────────────────────────────────────────────
N = 200   # number of 3D Gaussians

# Positions: random inside a unit cube centred at origin
mu = np.random.uniform(-0.5, 0.5, (N, 3))

# 3D covariance via log-scales + rotation (simplified: axis-aligned + correlation)
# We parameterise as log(sx, sy, sz) and off-diagonal correlations rxy, rxz, ryz
log_s   = np.random.uniform(-1.0, 0.0, (N, 3))   # log(sigma_x, y, z)
rho_xy  = np.zeros(N)
rho_xz  = np.zeros(N)
rho_yz  = np.zeros(N)

# Colour (seeded from random views)
colors     = np.random.uniform(0.3, 0.8, (N, 3))
log_alpha  = np.full(N, -1.0)

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))

def get_cov3d(log_s, rxy, rxz, ryz):
    """Build 3x3 covariance from log-scales and correlations."""
    sx, sy, sz = np.exp(log_s)
    r1 = np.tanh(rxy)
    r2 = np.tanh(rxz)
    r3 = np.tanh(ryz)
    S  = np.diag([sx, sy, sz])
    Corr = np.array([
        [1,  r1, r2],
        [r1, 1,  r3],
        [r2, r3, 1 ]
    ])
    return S @ Corr @ S   # (3,3)

def project_cov3d_to_2d(Sigma3, R, depth, focal):
    """
    Project 3D covariance to 2D image covariance using the Jacobian
    of the perspective projection.
    """
    J = np.array([
        [focal / depth, 0,            -focal * 0 / depth**2],
        [0,             focal / depth, -focal * 0 / depth**2]
    ])
    # Rotate covariance to camera space first
    Sigma_cam = R @ Sigma3 @ R.T
    # Project to 2D
    Sigma2 = J @ Sigma_cam @ J.T   # (2,2)
    # Regularise
    Sigma2 += np.eye(2) * 0.1
    return Sigma2

def render_view(mu, log_s, rho_xy, rho_xz, rho_yz, colors, log_alpha,
                R, t, H, W, focal, cx_i, cy_i):
    """Render one view: project all Gaussians, alpha-composite."""
    canvas     = np.zeros((H, W, 3), dtype=np.float32)
    weight_sum = np.zeros((H, W),    dtype=np.float32)

    alpha = sigmoid(log_alpha)
    # Project all Gaussian centres
    pxy, depths = project(mu, R, t)   # (N,2), (N,)

    ys = np.arange(H)[:, None]   # (H,1)
    xs = np.arange(W)[None, :]   # (1,W)

    for i in range(N):
        d = depths[i]
        if d < 0.1:
            continue   # behind camera

        # 3D covariance → 2D
        Sigma3 = get_cov3d(log_s[i], rho_xy[i], rho_xz[i], rho_yz[i])
        Sigma2 = project_cov3d_to_2d(Sigma3, R, d, focal)

        # 2D Gaussian on image
        try:
            inv_S = np.linalg.inv(Sigma2)
        except np.linalg.LinAlgError:
            continue

        dx = xs - pxy[i, 0]   # (1,W)
        dy = ys - pxy[i, 1]   # (H,1)

        exponent = -0.5 * (
            inv_S[0,0]*dx**2 + 2*inv_S[0,1]*dx*dy + inv_S[1,1]*dy**2
        )
        g = np.exp(np.clip(exponent, -20, 0))   # (H,W)
        w = alpha[i] * g

        canvas     += w[:, :, None] * colors[i]
        weight_sum += w

    safe_w = np.where(weight_sum > 0, weight_sum, 1.0)
    out    = canvas / safe_w[:, :, None]
    bg     = images.mean(axis=(0, 1, 2))   # scene average colour as background
    out    = np.where(weight_sum[:, :, None] > 0, out, bg)
    return np.clip(out, 0, 1), weight_sum, pxy, depths

# ─────────────────────────────────────────────────────────────────────────────
# 4. Training loop
# ─────────────────────────────────────────────────────────────────────────────
LR_POS   = 0.01
LR_SCALE = 0.02
LR_COLOR = 0.02
LR_ALPHA = 0.02
LR_RHO   = 0.005
ITERS    = 60

losses = []
print("Training 3D Gaussian Splatting on 16 LEGO views …")
t0 = time.time()

for iteration in range(ITERS):
    total_loss = 0.0
    # Accumulate gradients across all views
    d_mu       = np.zeros_like(mu)
    d_log_s    = np.zeros_like(log_s)
    d_rho_xy   = np.zeros_like(rho_xy)
    d_rho_xz   = np.zeros_like(rho_xz)
    d_rho_yz   = np.zeros_like(rho_yz)
    d_colors   = np.zeros_like(colors)
    d_log_alpha= np.zeros_like(log_alpha)

    alpha = sigmoid(log_alpha)

    for v, (R, t) in enumerate(cameras):
        gt = images[v]   # (H,W,3)
        rendered, weight_sum, pxy, depths = render_view(
            mu, log_s, rho_xy, rho_xz, rho_yz, colors, log_alpha,
            R, t, H, W, focal, cx_i, cy_i
        )
        residual   = rendered - gt   # (H,W,3)
        total_loss += 0.5 * np.mean(residual**2)

        ys = np.arange(H)[:, None]
        xs = np.arange(W)[None, :]

        for i in range(N):
            d = depths[i]
            if d < 0.1:
                continue
            Sigma3 = get_cov3d(log_s[i], rho_xy[i], rho_xz[i], rho_yz[i])
            Sigma2 = project_cov3d_to_2d(Sigma3, R, d, focal)
            try:
                inv_S = np.linalg.inv(Sigma2)
            except:
                continue

            dx = xs - pxy[i, 0]
            dy = ys - pxy[i, 1]
            exponent = -0.5*(inv_S[0,0]*dx**2 + 2*inv_S[0,1]*dx*dy + inv_S[1,1]*dy**2)
            g  = np.exp(np.clip(exponent, -20, 0))
            w  = alpha[i] * g
            core = np.sum(residual * colors[i], axis=2)   # (H,W)

            # ── colour gradient
            d_colors[i]    += np.einsum('hw,hwc->c', w, residual) / (H*W*N_VIEWS)

            # ── opacity gradient
            d_log_alpha[i] += np.sum(g * core) / (H*W*N_VIEWS) * alpha[i]*(1-alpha[i])

            # ── position gradient (via projected pixel movement)
            dg_dpx = g * (-inv_S[0,0]*dx - inv_S[0,1]*dy)
            dg_dpy = g * (-inv_S[1,1]*dy - inv_S[0,1]*dx)
            dpx_dmu = R[0] * focal / (d + 1e-8)   # approx
            dpy_dmu = R[1] * focal / (d + 1e-8)
            for k in range(3):
                d_mu[i, k] += (np.sum(alpha[i]*dg_dpx*core)*dpx_dmu[k]
                              + np.sum(alpha[i]*dg_dpy*core)*dpy_dmu[k]) / (H*W*N_VIEWS)

            # ── scale gradient (log_sx, log_sy, log_sz via Sigma2)
            sx, sy, sz = np.exp(log_s[i])
            # Approximate: treat Sigma2 diagonals as mainly driven by sx,sy
            dg_dS00 = g * 0.5 * inv_S[0,0]**2 * dx**2
            dg_dS11 = g * 0.5 * inv_S[1,1]**2 * dy**2
            d_log_s[i,0] += np.sum(alpha[i]*dg_dS00*core)*sx / (H*W*N_VIEWS)
            d_log_s[i,1] += np.sum(alpha[i]*dg_dS11*core)*sy / (H*W*N_VIEWS)

    total_loss /= N_VIEWS
    losses.append(total_loss)

    # Update parameters
    mu        -= LR_POS   * d_mu
    log_s     -= LR_SCALE * d_log_s
    rho_xy    -= LR_RHO   * d_rho_xy
    rho_xz    -= LR_RHO   * d_rho_xz
    rho_yz    -= LR_RHO   * d_rho_yz
    colors    -= LR_COLOR * d_colors
    colors     = np.clip(colors, 0, 1)
    log_alpha -= LR_ALPHA * d_log_alpha

    if iteration % 10 == 0:
        print(f"  iter {iteration:3d}  loss={total_loss:.5f}  t={time.time()-t0:.1f}s")

print(f"Training done in {time.time()-t0:.1f}s")

# ─────────────────────────────────────────────────────────────────────────────
# 5. Render all 16 views after training
# ─────────────────────────────────────────────────────────────────────────────
rendered_views = []
for v, (R, t) in enumerate(cameras):
    out, _, _, _ = render_view(mu, log_s, rho_xy, rho_xz, rho_yz, colors, log_alpha,
                               R, t, H, W, focal, cx_i, cy_i)
    rendered_views.append(out)

# ─────────────────────────────────────────────────────────────────────────────
# 6. Anisotropy analysis on 3D Gaussians
# ─────────────────────────────────────────────────────────────────────────────
sigma_major = np.zeros(N)
sigma_mid   = np.zeros(N)
sigma_minor = np.zeros(N)
aniso_ratio = np.zeros(N)   # major / minor
aniso_3d    = np.zeros(N)   # major / mid (planarity)
orientations = []            # major eigenvector

for i in range(N):
    Sigma3 = get_cov3d(log_s[i], rho_xy[i], rho_xz[i], rho_yz[i])
    evals, evecs = np.linalg.eigh(Sigma3)   # ascending
    evals = np.abs(evals)
    sigma_minor[i] = np.sqrt(max(evals[0], 1e-8))
    sigma_mid[i]   = np.sqrt(max(evals[1], 1e-8))
    sigma_major[i] = np.sqrt(max(evals[2], 1e-8))
    aniso_ratio[i] = sigma_major[i] / (sigma_minor[i] + 1e-8)
    aniso_3d[i]    = sigma_major[i] / (sigma_mid[i]   + 1e-8)
    orientations.append(evecs[:, 2])   # major eigenvector (3D)

orientations = np.array(orientations)

print(f"\n── 3D Gaussian Anisotropy Stats ─────────────────")
print(f"  Mean  σ_major            : {sigma_major.mean():.4f}")
print(f"  Mean  σ_mid              : {sigma_mid.mean():.4f}")
print(f"  Mean  σ_minor            : {sigma_minor.mean():.4f}")
print(f"  Mean  ratio major/minor  : {aniso_ratio.mean():.3f}")
print(f"  Median ratio             : {np.median(aniso_ratio):.3f}")
print(f"  Fraction ratio > 1.5     : {(aniso_ratio>1.5).mean()*100:.1f}%")
print(f"  Fraction ratio > 2.0     : {(aniso_ratio>2.0).mean()*100:.1f}%")
print(f"  Mean  ratio major/mid    : {aniso_3d.mean():.3f}")

# Save CSV
with open("results/anisotropy_3d.csv", "w", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["id","sx","sy","sz","sigma_major","sigma_mid","sigma_minor",
                 "ratio_major_minor","ratio_major_mid",
                 "evec_x","evec_y","evec_z","alpha","r","g","b"])
    for i in range(N):
        sx,sy,sz = np.exp(log_s[i])
        wr.writerow([i, sx, sy, sz,
                     sigma_major[i], sigma_mid[i], sigma_minor[i],
                     aniso_ratio[i], aniso_3d[i],
                     orientations[i,0], orientations[i,1], orientations[i,2],
                     sigmoid(log_alpha[i]),
                     colors[i,0], colors[i,1], colors[i,2]])
print("Saved results/anisotropy_3d.csv")

# ─────────────────────────────────────────────────────────────────────────────
# 7. Plots
# ─────────────────────────────────────────────────────────────────────────────

# Plot 1: 4 input views vs 4 rendered views (side by side)
fig, axes = plt.subplots(4, 4, figsize=(12, 12))
view_indices = [0, 4, 8, 12]   # front, side, back, other side
for row, vi in enumerate(view_indices):
    axes[row, 0].imshow(images[vi]);         axes[row, 0].set_title(f"Input view {vi+1}",    fontsize=9); axes[row, 0].axis("off")
    axes[row, 1].imshow(rendered_views[vi]); axes[row, 1].set_title(f"Rendered view {vi+1}", fontsize=9); axes[row, 1].axis("off")
    axes[row, 2].imshow(images[vi+2]);       axes[row, 2].set_title(f"Input view {vi+3}",    fontsize=9); axes[row, 2].axis("off")
    axes[row, 3].imshow(rendered_views[vi+2]);axes[row, 3].set_title(f"Rendered view {vi+3}",fontsize=9); axes[row, 3].axis("off")
plt.suptitle("All 16 LEGO Views: Input vs 3D Gaussian Splat Render", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("plots/01_input_vs_render.png", dpi=150); plt.close()
print("Saved plots/01_input_vs_render.png")

# Plot 2: Loss curve
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(losses, color="#e63946", lw=2)
ax.set_xlabel("Iteration"); ax.set_ylabel("MSE Loss (avg over 16 views)")
ax.set_title("Training Loss: 3D Gaussian Splatting on LEGO Brick", fontsize=13)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("plots/02_loss_curve.png", dpi=150); plt.close()
print("Saved plots/02_loss_curve.png")

# Plot 3: Anisotropy ratio histogram
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(aniso_ratio, bins=25, color="#457b9d", edgecolor="white")
ax.axvline(1.0,               color="red",    ls="--", lw=1.5, label="Isotropic (ratio=1)")
ax.axvline(np.median(aniso_ratio), color="orange", ls="--", lw=1.5,
           label=f"Median={np.median(aniso_ratio):.2f}")
ax.set_xlabel("Anisotropy Ratio  σ_major / σ_minor  (3D)")
ax.set_ylabel("Count")
ax.set_title("Distribution of 3D Gaussian Anisotropy Ratios\n(LEGO 2×2 Brick, 16 views)", fontsize=13)
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("plots/03_anisotropy_hist.png", dpi=150); plt.close()
print("Saved plots/03_anisotropy_hist.png")

# Plot 4: 3D axis lengths per Gaussian
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
ax = axes[0]
ax.scatter(sigma_minor, sigma_major, c=aniso_ratio, cmap="plasma", alpha=0.7, s=40)
lim = max(sigma_major.max(), sigma_minor.max()) * 1.05
ax.plot([0,lim],[0,lim],"k--",alpha=0.4,label="Isotropic")
sc = ax.scatter(sigma_minor, sigma_major, c=aniso_ratio, cmap="plasma", alpha=0.7, s=40)
plt.colorbar(sc, ax=ax, label="Aniso Ratio")
ax.set_xlabel("σ_minor"); ax.set_ylabel("σ_major")
ax.set_title("3D Gaussian: Major vs Minor Axis", fontsize=12); ax.legend(); ax.grid(alpha=0.3)

ax2 = axes[1]
x = np.arange(N)
ax2.bar(x, sigma_major, alpha=0.7, label="σ_major", color="#e63946")
ax2.bar(x, sigma_mid,   alpha=0.7, label="σ_mid",   color="#457b9d")
ax2.bar(x, sigma_minor, alpha=0.7, label="σ_minor", color="#2a9d8f")
ax2.set_xlabel("Gaussian ID"); ax2.set_ylabel("Sigma (scale)")
ax2.set_title("3D Axis Lengths per Gaussian", fontsize=12)
ax2.legend(); ax2.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("plots/04_sigma_analysis.png", dpi=150); plt.close()
print("Saved plots/04_sigma_analysis.png")

# Plot 5: Major eigenvector directions (3D scatter)
fig = plt.figure(figsize=(7, 6))
ax  = fig.add_subplot(111, projection='3d')
o   = orientations
ax.quiver(np.zeros(N), np.zeros(N), np.zeros(N),
          o[:,0], o[:,1], o[:,2],
          length=0.1, normalize=True, alpha=0.5, color="#e63946")
ax.set_title("Major Axis Orientations of 3D Gaussians\n(arrows from origin)", fontsize=12)
ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
plt.tight_layout()
plt.savefig("plots/05_orientation_3d.png", dpi=150); plt.close()
print("Saved plots/05_orientation_3d.png")

# Plot 6: Gaussian positions in 3D
fig = plt.figure(figsize=(7, 6))
ax  = fig.add_subplot(111, projection='3d')
sc  = ax.scatter(mu[:,0], mu[:,1], mu[:,2],
                 c=aniso_ratio, cmap="plasma", s=40, alpha=0.7)
plt.colorbar(sc, label="Anisotropy Ratio")
ax.set_title("3D Gaussian Positions\n(coloured by anisotropy ratio)", fontsize=12)
ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
plt.tight_layout()
plt.savefig("plots/06_gaussian_positions_3d.png", dpi=150); plt.close()
print("Saved plots/06_gaussian_positions_3d.png")

# Plot 7: Stud vs face detection — anisotropy ratio by Y position
# Studs are on top (high Y), flat faces on sides (low Y) → expect different ratios
fig, ax = plt.subplots(figsize=(7,4))
ax.scatter(mu[:,1], aniso_ratio, alpha=0.6, color="#457b9d", s=30)
ax.axhline(1.0, color="red", ls="--", lw=1, label="Isotropic")
ax.set_xlabel("Y position of Gaussian (height in scene)")
ax.set_ylabel("Anisotropy Ratio")
ax.set_title("Anisotropy vs Vertical Position\n(studs at top, flat faces at sides)", fontsize=12)
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("plots/07_aniso_vs_height.png", dpi=150); plt.close()
print("Saved plots/07_aniso_vs_height.png")

print("\nAll plots saved to plots/")

# Save numpy
np.save("results/gaussians_3d.npy", {
    "mu": mu, "log_s": log_s,
    "rho_xy": rho_xy, "rho_xz": rho_xz, "rho_yz": rho_yz,
    "colors": colors, "log_alpha": log_alpha
})
print("Saved results/gaussians_3d.npy")
print(f"\nFinal loss: {losses[-1]:.5f}")
