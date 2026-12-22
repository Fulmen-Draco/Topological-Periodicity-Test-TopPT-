"""Minimal numerical verification of the Vietoris-Rips radius vs. diameter stability constant.

In Appendix B (Definition B.2) of arXiv:2512.06324v4:
  VR_rad(r) = {sigma subset X : d(x_i, x_j) < 2r for all x_i, x_j in sigma}
Under this radius indexing, an edge (x_i, x_j) enters at filtration value d(x_i, x_j) / 2,
and the Stability Theorem holds with constant 1:
  d_B(P_k(VR_rad(X)), P_k(VR_rad(Y))) <= d_H(X, Y).

In ripser (diameter indexing):
  VR_diam(eps) = {sigma subset X : d(x_i, x_j) <= eps for all x_i, x_j in sigma}
An edge (x_i, x_j) enters at filtration value d(x_i, x_j), so P_k(VR_diam) = 2 * P_k(VR_rad),
and the Stability Theorem requires a factor of 2:
  d_B(P_k(VR_diam(X)), P_k(VR_diam(Y))) <= 2 * d_H(X, Y).
"""

import numpy as np
from ripser import ripser
from scipy.spatial.distance import cdist


def hausdorff(X: np.ndarray, Y: np.ndarray) -> float:
    D = cdist(X, Y)
    return float(max(D.min(axis=1).max(), D.min(axis=0).max()))


def main() -> None:
    # Regular 20-gon of radius R=1.0 vs R=1.2 (exact Hausdorff distance = 0.2)
    theta = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    X = np.column_stack([np.cos(theta), np.sin(theta)])
    Y = 1.2 * X
    dH = hausdorff(X, Y)

    dgm_X_diam = ripser(X, maxdim=1)["dgms"][1]
    dgm_Y_diam = ripser(Y, maxdim=1)["dgms"][1]

    # Single H1 loop in each polygon
    pX_diam = dgm_X_diam[0]
    pY_diam = dgm_Y_diam[0]
    dB_diam = float(np.max(np.abs(pY_diam - pX_diam)))
    dB_rad = float(np.max(np.abs(pY_diam / 2.0 - pX_diam / 2.0)))

    print(f"Hausdorff distance d_H(X, Y) = {dH:.6f}")
    print(f"Ripser (diameter VR) H1: X={pX_diam}, Y={pY_diam}")
    print(f"  Bottleneck distance d_B(P_diam(X), P_diam(Y)) = {dB_diam:.6f}  (ratio d_B / d_H = {dB_diam / dH:.6f} > 1!)")
    print(f"Radius VR (ripser / 2) H1: X={pX_diam / 2.0}, Y={pY_diam / 2.0}")
    print(f"  Bottleneck distance d_B(P_rad(X), P_rad(Y))   = {dB_rad:.6f}  (ratio d_B / d_H = {dB_rad / dH:.6f} <= 1)")
    assert dB_diam > dH, "Expected diameter-indexed ripser bottleneck distance to exceed d_H!"
    assert dB_rad <= dH + 1e-12, "Expected radius-indexed bottleneck distance <= d_H!"
    print("VERIFIED: raw ripser (diameter VR) violates d_B <= d_H (ratio > 1, bounded by 2); ripser/2 satisfies d_B <= d_H.")


if __name__ == "__main__":
    main()
