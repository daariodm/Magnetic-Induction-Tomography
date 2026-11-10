import numpy as np
from .configs import GridConfig


def make_sigma_map(grid: GridConfig, X, Y, sigma_background: float = 0.55, anomalies: list | None = None,) -> np.ndarray:
    """Create a conductivity map with elliptical anomalies.

    Each anomaly is a dict with x_c, y_c, a, b, sigma_val and, optionally, k_min and k_max: the first and
    last layer it occupies (both included, k = 0 is the top layer). By default it spans all the layers.

    Returns shape (Nx, Ny, Nz), or (Nx, Ny) when Nz = 1.
    """
    sigma = np.full(grid.shape, sigma_background)
    layers = np.arange(grid.Nz)

    if anomalies:
        for anom in anomalies:
            mask_xy = (
                (X - anom["x_c"])**2 / anom["a"]**2
                + (Y - anom["y_c"])**2 / anom["b"]**2
            ) <= 1.0
            mask_z = (layers >= anom.get("k_min", 0)) & (layers <= anom.get("k_max", grid.Nz - 1))
            sigma[mask_xy[:, :, None] & mask_z[None, None, :]] = anom["sigma_val"]

    return sigma[:, :, 0] if grid.Nz == 1 else sigma


### Add more conductivities
