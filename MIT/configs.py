from dataclasses import dataclass, field
import numpy as np

from .constants import EPS0


@dataclass
class CoilConfig:
    """Parameters of a Tx or Rx coil.

    z_offset = None means the coil sits at the shared height SimConfig.coil_z.
    Heights are measured from the top surface of the sample.
    """
    radius: float
    z_offset: float | None = None
    current: float = 1.0


@dataclass
class GridConfig:
    """Configuration of the 3D voxel grid: Nx x Ny voxels per layer and Nz layers.

    The voxels are cubic: dz = dx. Layer k = 0 is the top one (closest to the coils) and
    spans depths [k*dz, (k+1)*dz] below the top surface. Nz = 1 is the single-layer (2D) model.
    """
    Lx: float = 0.06
    Ly: float = 0.06
    Nx: int = 24
    Ny: int = 24
    Nz: int = 1

    @property
    def dx(self) -> float:
        return self.Lx / self.Nx

    @property
    def dy(self) -> float:
        return self.Ly / self.Ny

    @property
    def dz(self) -> float:
        """Thickness of each layer (cubic voxels)."""
        return self.dx

    @property
    def h_thickness(self) -> float:
        """Thickness of one voxel layer, same as dz (kept for the single-layer notebooks)."""
        return self.dz

    @property
    def Lz(self) -> float:
        """Total thickness of the sample."""
        return self.Nz * self.dz

    @property
    def shape(self) -> tuple:
        """Shape of the volume arrays (sigma, fields): (Nx, Ny, Nz)."""
        return (self.Nx, self.Ny, self.Nz)

    def layer_depths(self) -> np.ndarray:
        """Depth of the centre of each layer below the top surface: (k + 1/2) * dz."""
        return (np.arange(self.Nz) + 0.5) * self.dz

    def make_mesh(self):
        """
        Return x, y, X, Y, R, Phi for the lateral voxel centres (the same for every layer).
        """
        x = np.linspace(-self.Lx / 2 + self.dx / 2, self.Lx / 2 - self.dx / 2, self.Nx)
        y = np.linspace(-self.Ly / 2 + self.dy / 2, self.Ly / 2 - self.dy / 2, self.Ny)
        X, Y = np.meshgrid(x, y, indexing="ij")
        R = np.sqrt(X**2 + Y**2)
        Phi = np.arctan2(Y, X)
        return x, y, X, Y, R, Phi


@dataclass
class SimConfig:
    """Parameters of the MIT simulation.

    kernel selects the Coulomb kernel of the charge correction:
        "exact":    1/|r_i - r_j| for i != j and the exact average of 1/|r_i - r'| over the voxel for i = j
        "smoothed": 1/sqrt(|r_i - r_j|^2 + (dz/2)^2), the kernel of the original 2D model

    scan_step selects the scan positions: one every scan_step voxel centres in x and in y (scan_step - 1
    centres are skipped between two scan positions, so the spacing is scan_step * dx). The positions are
    centred on the sample. scan_step = 1 scans every voxel centre.
    """
    frequency: float = 1.0e6
    epsilon: float = 1000.0 * EPS0
    coil_z: float = 1.0e-2  # Height of both coils above the top surface of the sample [m]
    coil_tx: CoilConfig = field(
        default_factory=lambda: CoilConfig(radius=1.5e-2, current=1.0)
    )
    coil_rx: CoilConfig = field(
        default_factory=lambda: CoilConfig(radius=1.0e-2, current=1.0)
    )
    grid: GridConfig = field(default_factory=GridConfig)
    kernel: str = "exact"
    scan_step: int = 1

    @property
    def omega(self) -> float:
        return 2.0 * np.pi * self.frequency

    def scan_indices(self):
        """Voxel indices (ix, iy) of the scan positions: one every scan_step centres, centred on the sample."""
        if int(self.scan_step) < 1:
            raise ValueError(f"scan_step must be a positive integer, got {self.scan_step}")
        step = int(self.scan_step)

        def centred(N):
            n = (N - 1) // step + 1                     # Number of scan positions along this axis
            offset = (N - 1 - step * (n - 1)) // 2      # Same margin (up to one voxel) at both ends
            return offset + step * np.arange(n)

        return centred(self.grid.Nx), centred(self.grid.Ny)

    def coil_height(self, coil: CoilConfig) -> float:
        """Height of a coil above the top surface of the sample: its own z_offset if set, otherwise coil_z."""
        return self.coil_z if coil.z_offset is None else coil.z_offset

    def coil_distance_to_layers(self, coil: CoilConfig) -> np.ndarray:
        """Distance from a coil to the centre of each layer: height + (k + 1/2) * dz, shape (Nz,)."""
        return self.coil_height(coil) + self.grid.layer_depths()

    def gamma(self, sigma: np.ndarray) -> np.ndarray:
        """Complex admittivity gamma = sigma + i*omega*epsilon."""
        return sigma + 1j * self.omega * self.epsilon
