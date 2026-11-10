import numpy as np
import scipy.sparse as sp
from scipy.signal import fftconvolve
from scipy.special import ellipk, ellipe

from .constants import MU_0
from .configs import CoilConfig


def Aphi_coil(rho, z, coil: CoilConfig) -> np.ndarray:
    """Vector potential produced by a circular loop.

    rho and z are broadcast together, so z can be a scalar or, for example, the distance to each
    layer with rho[..., None]: Aphi_coil(R[..., None], z_layers, coil) has shape (..., Nz).
    """
    rho, z = np.broadcast_arrays(np.asarray(rho, dtype=float), np.asarray(z, dtype=float))
    A_phi = np.zeros(rho.shape)

    mask = rho > 1e-12
    rho_m = rho[mask]
    z_m = z[mask]
    a, I = coil.radius, coil.current

    denom = a**2 + rho_m**2 + z_m**2 + 2 * a * rho_m
    k2 = 4 * a * rho_m / denom
    K = ellipk(k2)
    E = ellipe(k2)
    factor = ((2 - k2) * K - 2 * E) / k2

    A_phi[mask] = (MU_0 * I * a / np.pi) * factor / np.sqrt(denom)
    return A_phi


def Aphi_to_cartesian(A_phi: np.ndarray, Phi: np.ndarray, R: np.ndarray):
    """Convert azimuthal A_phi into cartesian components Ax, Ay.

    Phi and R are lateral (Nx, Ny) maps. A_phi can be (Nx, Ny) or (Nx, Ny, Nz), one map per layer.
    """
    sin_phi, cos_phi = np.sin(Phi), np.cos(Phi)
    if A_phi.ndim == Phi.ndim + 1:
        sin_phi, cos_phi = sin_phi[..., None], cos_phi[..., None]

    Ax = -A_phi * sin_phi
    Ay = A_phi * cos_phi
    Ax[R < 1e-15] = 0.0
    Ay[R < 1e-15] = 0.0
    return Ax, Ay


def primary_field(A_phi: np.ndarray, Phi: np.ndarray, R: np.ndarray, omega: float):
    """Primary electric field obtained from A_phi (no z component)."""
    Ax, Ay = Aphi_to_cartesian(A_phi, Phi, R)
    return -1j * omega * Ax, -1j * omega * Ay


def coulomb_kernel(Nx: int, Ny: int, Nz: int, dx: float, dy: float, dz: float, kind: str = "exact") -> np.ndarray:
    """Coulomb kernel for the 3D convolution, shape (2Nx-1, 2Ny-1, 2Nz-1). The zero offset is at [Nx-1, Ny-1, Nz-1].

    kind = "exact":    1/|r_i - r_j| for i != j and, for i = j, the exact average of 1/|r_i - r'| over the
                       cubic voxel, (3 ln(2 + sqrt(3)) - pi/2) / h = 2.380 / h. Requires dx = dy = dz.
    kind = "smoothed": 1/sqrt(|r_i - r_j|^2 + (dz/2)^2) for all pairs (kernel of the original 2D model).
    """
    kx = np.arange(-Nx + 1, Nx) * dx
    ky = np.arange(-Ny + 1, Ny) * dy
    kz = np.arange(-Nz + 1, Nz) * dz
    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing="ij")

    if kind == "smoothed":
        return 1.0 / np.sqrt(KX**2 + KY**2 + KZ**2 + (dz / 2.0)**2)

    if kind == "exact":
        if not (np.isclose(dx, dy) and np.isclose(dx, dz)):
            raise ValueError("The exact self term requires cubic voxels (dx = dy = dz)")

        R = np.sqrt(KX**2 + KY**2 + KZ**2)
        kernel = np.zeros_like(R)
        off_center = R > 0
        kernel[off_center] = 1.0 / R[off_center]
        kernel[Nx - 1, Ny - 1, Nz - 1] = (3.0 * np.log(2.0 + np.sqrt(3.0)) - np.pi / 2.0) / dz
        return kernel

    raise ValueError(f"Unknown kernel kind '{kind}', use 'exact' or 'smoothed'")


def gradient_matrices(Nx: int, Ny: int, dx: float, dy: float, Nz: int = 1):
    """Sparse matrices Dx, Dy such that Dx @ f.ravel() = np.gradient(f, dx, axis=0).ravel() (same for Dy and axis=1),
    for f of shape (Nx, Ny, Nz). With Nz = 1 they are the same as for f of shape (Nx, Ny)."""

    def gradient_matrix_1d(n, d):
        # np.gradient with edge_order=1: central differences inside, one-sided at the edges
        D = sp.lil_matrix((n, n))
        D[0, 0], D[0, 1] = -1 / d, 1 / d
        D[-1, -2], D[-1, -1] = -1 / d, 1 / d
        for k in range(1, n - 1):
            D[k, k - 1], D[k, k + 1] = -1 / (2 * d), 1 / (2 * d)
        return D.tocsr()

    Iz = sp.identity(Nz)
    Dx = sp.kron(sp.kron(gradient_matrix_1d(Nx, dx), sp.identity(Ny)), Iz).tocsr()
    Dy = sp.kron(sp.kron(sp.identity(Nx), gradient_matrix_1d(Ny, dy)), Iz).tocsr()
    return Dx, Dy


def partial_correction(E1x, E1y, sigma, dx, dy, dz, kernel: str = "exact"):
    """First-order correction due to conductivity gradients.

    sigma, E1x, E1y have shape (Nx, Ny, Nz), or (Nx, Ny) for a single layer.
    Returns V2, delta_E2x, delta_E2y, delta_E2z, rho_eps0 with the same shape as sigma.
    E1 has no z component, so d(log sigma)/dz does not create charge at first order.
    """
    single_layer = np.ndim(sigma) == 2
    if single_layer:
        E1x, E1y, sigma = E1x[..., None], E1y[..., None], sigma[..., None]

    log_sigma = np.log(sigma)
    dlogsig_dx = np.gradient(log_sigma, dx, axis=0)
    dlogsig_dy = np.gradient(log_sigma, dy, axis=1)
    rho_eps0 = -(E1x * dlogsig_dx + E1y * dlogsig_dy)

    Nx, Ny, Nz = sigma.shape
    K = coulomb_kernel(Nx, Ny, Nz, dx, dy, dz, kind=kernel)
    V2 = (dz / (4.0 * np.pi)) * fftconvolve(rho_eps0, K, mode="same") * dx * dy

    delta_E2x = -np.gradient(V2, dx, axis=0)
    delta_E2y = -np.gradient(V2, dy, axis=1)
    delta_E2z = -np.gradient(V2, dz, axis=2) if Nz > 1 else np.zeros_like(V2)

    out = (V2, delta_E2x, delta_E2y, delta_E2z, rho_eps0)
    if single_layer:
        out = tuple(a[..., 0] for a in out)
    return out
