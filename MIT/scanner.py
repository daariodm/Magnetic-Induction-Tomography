import time
import numpy as np
from scipy.signal import fftconvolve

from .configs import SimConfig
from .physics import Aphi_coil, coulomb_kernel, gradient_matrices


class MITScanner:
    """Forward model: sigma (Nx, Ny, Nz) -> flux measurement (nx_scan, ny_scan).

    The coils scan lateral positions (x, y) on the voxel centres at a fixed height: one every
    sim.scan_step centres in x and in y (see SimConfig.scan_indices). With scan_step = 1 every voxel
    centre is scanned and the flux map is (Nx, Ny).
    sigma can be given with shape (Nx, Ny, Nz), flattened, or as (Nx, Ny) when Nz = 1.
    """

    def __init__(self, sim: SimConfig):
        self.sim = sim
        self.grid = sim.grid
        self._precompute()

    def _precompute(self):
        g = self.grid
        Nx, Ny, Nz = g.Nx, g.Ny, g.Nz
        dx, dy, dz = g.dx, g.dy, g.dz

        x_rel = np.arange(-(Nx - 1), Nx) * dx
        y_rel = np.arange(-(Ny - 1), Ny) * dy
        X_rel, Y_rel = np.meshgrid(x_rel, y_rel, indexing="ij")

        R_rel = np.sqrt(X_rel**2 + Y_rel**2)
        Phi_rel = np.arctan2(Y_rel, X_rel)

        # Lateral maps (2Nx-1, 2Ny-1), the same for every layer
        self.sin_phi_full = np.sin(Phi_rel)
        self.cos_phi_full = np.cos(Phi_rel)

        # Vector potentials at the centre of every layer, shape (2Nx-1, 2Ny-1, Nz).
        # The coil heights are measured from the top surface, layer k is at height + (k + 1/2) * dz
        self.Aphi_tx_layers = Aphi_coil(
            R_rel[..., None],
            self.sim.coil_distance_to_layers(self.sim.coil_tx),
            self.sim.coil_tx
        )

        self.Aphi_rx_layers = Aphi_coil(
            R_rel[..., None],
            self.sim.coil_distance_to_layers(self.sim.coil_rx),
            self.sim.coil_rx
        )

        # 3D Coulomb kernel, shape (2Nx-1, 2Ny-1, 2Nz-1)
        self.kernel_3d = coulomb_kernel(Nx, Ny, Nz, dx, dy, dz, kind=self.sim.kernel)

        # Matrix form of np.gradient on (Nx, Ny, Nz) arrays, needed for the transposed gradients of the Jacobian
        self.Dx, self.Dy = gradient_matrices(Nx, Ny, dx, dy, Nz)

        # Voxel indices of the scan positions along x and y
        self.ix_scan, self.iy_scan = self.sim.scan_indices()

    @property
    def scan_shape(self) -> tuple:
        """Shape of the flux map: (number of scan positions in x, in y)."""
        return (len(self.ix_scan), len(self.iy_scan))

    def scan_positions(self):
        """Coordinates X_scan, Y_scan of the scan positions, shape scan_shape (same order as forward)."""
        x, y, X, Y, R, Phi = self.grid.make_mesh()
        return X[np.ix_(self.ix_scan, self.iy_scan)], Y[np.ix_(self.ix_scan, self.iy_scan)]

    # --- Single-layer attributes with their original 2D shape (only defined for Nz = 1) ---

    def _single_layer(self, array: np.ndarray, name: str) -> np.ndarray:
        if self.grid.Nz != 1:
            raise AttributeError(f"Only defined for Nz = 1, use {name} (last axis over the layers)")
        return array[..., 0]

    @property
    def Aphi_tx_full(self) -> np.ndarray:
        return self._single_layer(self.Aphi_tx_layers, "Aphi_tx_layers")

    @property
    def Aphi_rx_full(self) -> np.ndarray:
        return self._single_layer(self.Aphi_rx_layers, "Aphi_rx_layers")

    @property
    def kernel(self) -> np.ndarray:
        return self._single_layer(self.kernel_3d, "kernel_3d")

    def _as_volume(self, sigma: np.ndarray) -> np.ndarray:
        """Reshape sigma to (Nx, Ny, Nz): accepts (Nx, Ny, Nz), the flattened array, or (Nx, Ny) when Nz = 1."""
        g = self.grid
        sigma = np.asarray(sigma)
        if sigma.size != g.Nx * g.Ny * g.Nz:
            raise ValueError(f"sigma has {sigma.size} values, expected Nx*Ny*Nz = {g.Nx * g.Ny * g.Nz}")
        return sigma.reshape(g.Nx, g.Ny, g.Nz)

    def set_coil_z(self, z: float):
        """Move both coils to height z [m] above the top surface of the sample and recompute their fields."""
        self.sim.coil_z = z
        self.sim.coil_tx.z_offset = None
        self.sim.coil_rx.z_offset = None
        self._precompute()

    def forward(self, sigma: np.ndarray, correction: bool = True) -> np.ndarray:
        """
        Compute forward model:
            sigma -> gamma = sigma + i*omega*epsilon -> Flux map (complex, shape scan_shape)

        Flux[a, b] is the flux with the coils above the voxel centre (ix_scan[a], iy_scan[b]).
        correction=False drops the charge-accumulation field (J = gamma * E1).
        """

        g = self.grid
        Nx, Ny = g.Nx, g.Ny
        dx, dy, dz = g.dx, g.dy, g.dz
        omega = self.sim.omega

        gamma = self.sim.gamma(self._as_volume(sigma))

        log_gamma = np.log(gamma)
        dlog_dx = np.gradient(log_gamma, dx, axis=0)
        dlog_dy = np.gradient(log_gamma, dy, axis=1)

        Flux = np.zeros(self.scan_shape, dtype=complex)
        dV = dx * dy * dz

        for a, i in enumerate(self.ix_scan):
            i0 = (Nx - 1) - i
            slx = slice(i0, i0 + Nx)

            for b, j in enumerate(self.iy_scan):
                j0 = (Ny - 1) - j
                sly = slice(j0, j0 + Ny)

                # --- coil fields, shape (Nx, Ny, Nz) ---
                A_tx = self.Aphi_tx_layers[slx, sly]
                A_rx = self.Aphi_rx_layers[slx, sly]

                sin_phi = self.sin_phi_full[slx, sly][..., None]
                cos_phi = self.cos_phi_full[slx, sly][..., None]

                # --- primary electric field (no z component) ---
                E1x = -1j * omega * (-A_tx * sin_phi)
                E1y = -1j * omega * ( A_tx * cos_phi)

                # --- secondary field (conductivity correction) ---
                if correction:
                    rho = -(E1x * dlog_dx + E1y * dlog_dy)

                    V2 = (
                        dz / (4 * np.pi)
                    ) * fftconvolve(rho, self.kernel_3d, mode="same") * dx * dy

                    # dE2z is not needed: A_rx is horizontal, so J_z does not contribute to the flux
                    dE2x = -np.gradient(V2, dx, axis=0)
                    dE2y = -np.gradient(V2, dy, axis=1)
                else:
                    dE2x = dE2y = 0.0

                # --- current density ---
                Jx = gamma * (E1x + dE2x)
                Jy = gamma * (E1y + dE2y)

                # --- receiver projection ---
                A_rx_x = -A_rx * sin_phi
                A_rx_y =  A_rx * cos_phi

                # Sum over the whole volume, all layers included
                flux = np.sum(Jx * A_rx_x + Jy * A_rx_y) * dV
                Flux[a, b] = flux

        return Flux

    def jacobian(self, sigma: np.ndarray, correction: bool = True) -> np.ndarray:
        """
        Analytical Jacobian of the forward model:
            sigma -> d Flux / d sigma (complex, (nx_scan * ny_scan) x (Nx * Ny * Nz))

        Only the rows of the scan positions are computed, so the cost scales with the number of positions.
        Rows are scanning positions (same order as forward(sigma).ravel()) and columns are
        voxels (same order as sigma.reshape(Nx, Ny, Nz).ravel(), which for Nz = 1 is sigma.ravel()).
        Since gamma = sigma + i*omega*epsilon, d Flux / d sigma = d Flux / d gamma, and the Jacobian
        of Im(Flux) is the imaginary part.

        correction=False gives the Jacobian of forward(sigma, correction=False).
        """

        g = self.grid
        Nx, Ny, Nz = g.Nx, g.Ny, g.Nz
        dx, dy, dz = g.dx, g.dy, g.dz
        omega = self.sim.omega
        Dx, Dy = self.Dx, self.Dy

        gamma = self.sim.gamma(self._as_volume(sigma)).ravel()

        log_gamma = np.log(gamma)
        dlog_dx = Dx @ log_gamma
        dlog_dy = Dy @ log_gamma

        nx_scan, ny_scan = self.scan_shape
        Jac = np.zeros((nx_scan * ny_scan, Nx * Ny * Nz), dtype=complex)
        dV = dx * dy * dz
        c = dz / (4 * np.pi) * dx * dy

        # The kernel is symmetric, so the convolution is its own transpose
        conv = lambda f: fftconvolve(f.reshape(Nx, Ny, Nz), self.kernel_3d, mode="same").ravel()

        for a, i in enumerate(self.ix_scan):
            i0 = (Nx - 1) - i
            slx = slice(i0, i0 + Nx)

            for b, j in enumerate(self.iy_scan):
                j0 = (Ny - 1) - j
                sly = slice(j0, j0 + Ny)

                # --- coil fields, flattened over (Nx, Ny, Nz) ---
                A_tx = self.Aphi_tx_layers[slx, sly].ravel()
                A_rx = self.Aphi_rx_layers[slx, sly].ravel()

                sin_phi = np.repeat(self.sin_phi_full[slx, sly].ravel(), Nz)
                cos_phi = np.repeat(self.cos_phi_full[slx, sly].ravel(), Nz)

                # --- primary electric field ---
                E1x = -1j * omega * (-A_tx * sin_phi)
                E1y = -1j * omega * ( A_tx * cos_phi)

                # --- receiver projection ---
                A_rx_x = -A_rx * sin_phi
                A_rx_y =  A_rx * cos_phi

                if correction:
                    # --- secondary field, same as in forward (I_1) ---
                    rho = -(E1x * dlog_dx + E1y * dlog_dy)
                    V2 = c * conv(rho)

                    dE2x = -(Dx @ V2)
                    dE2y = -(Dy @ V2)

                    # --- change of the accumulated charge (I_2), with transposed gradients ---
                    q = Dx.T @ (gamma * A_rx_x) + Dy.T @ (gamma * A_rx_y)
                    u = conv(q)

                    dI2 = c * (Dx.T @ (E1x * u) + Dy.T @ (E1y * u)) / gamma
                else:
                    dE2x = dE2y = 0.0
                    dI2 = 0.0

                # --- linear term + I_1 + I_2 ---
                Jac[a * ny_scan + b] = ((E1x + dE2x) * A_rx_x + (E1y + dE2y) * A_rx_y + dI2) * dV

        return Jac

    def compare(self, sigma_a, sigma_h):
        """Compare two conductivity maps (not physics core)."""

        flux_a = self.forward(sigma_a)
        flux_h = self.forward(sigma_h)

        V_diff = -1j * self.sim.omega * (flux_a - flux_h)

        return {
            "flux_anom": flux_a,
            "flux_healthy": flux_h,
            "V_diff": V_diff,
        }
