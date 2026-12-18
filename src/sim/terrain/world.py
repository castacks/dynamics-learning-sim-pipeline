from abc import ABC, abstractmethod
import numpy as np

class BaseWorld(ABC):
    """Abstract Base Class for all terrain/world representations."""
    
    @abstractmethod
    def get_height(self, x: float, y: float) -> float:
        """Returns height z at position (x, y)."""
        pass

    @abstractmethod
    def get_pitch_roll(self, x: float, y: float, eps: float = 1e-3) -> tuple[float, float]:
        """Return global-x pitch and global-y roll in radians at (x, y)."""
        pass

    def get_pitch_along_heading(
        self,
        x: float,
        y: float,
        yaw: float,
        eps: float = 1e-3,
    ) -> float:
        """Return the terrain pitch measured along a vehicle heading.

        Args:
            x: Vehicle x-position in world coordinates.
            y: Vehicle y-position in world coordinates.
            yaw: Vehicle heading in world coordinates, in radians.
            eps: Forward distance used to estimate the terrain slope.

        Returns:
            Terrain pitch in radians using the existing pitch sign convention.
        """
        forward_x = x + eps * np.cos(yaw)
        forward_y = y + eps * np.sin(yaw)
        slope = (self.get_height(forward_x, forward_y) - self.get_height(x, y)) / eps
        return float(-np.arctan(slope))


class FlatWorld(BaseWorld):
    """Default flat terrain (zero pitch and roll everywhere)."""
    
    def get_height(self, x: float, y: float) -> float:
        return 0.0

    def get_pitch_roll(self, x: float, y: float, eps: float = 1e-3) -> tuple[float, float]:
        return 0.0, 0.0


class ParameterizedSineWorld(BaseWorld):
    """Terrain that undulates, configurable by amplitude and frequency."""
    def __init__(self, amplitude: float = 0.5, freq_x: float = 0.2, freq_y: float = 0.2):
        self.amp = amplitude
        self.fx = freq_x
        self.fy = freq_y

    def get_height(self, x: float, y: float) -> float:
        return self.amp * np.sin(self.fx * x) * np.cos(self.fy * y)

    def get_pitch_roll(self, x: float, y: float, eps: float = 1e-3) -> tuple[float, float]:
        z_center = self.get_height(x, y)
        dz_dx = (self.get_height(x + eps, y) - z_center) / eps
        dz_dy = (self.get_height(x, y + eps) - z_center) / eps
        return float(-np.arctan(dz_dx)), float(np.arctan(dz_dy))


class RandomCirclesWorld(BaseWorld):
    """Procedurally generated terrain with random hill bumps."""
    
    def __init__(self, num_hills: int = 10, max_height: float = 0.5, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.centers = rng.uniform(-10, 10, size=(num_hills, 2))
        self.heights = rng.uniform(0.1, max_height, size=num_hills)
        self.radii = rng.uniform(1.0, 3.0, size=num_hills)

    def get_height(self, x: float, y: float) -> float:
        dists = np.hypot(x - self.centers[:, 0], y - self.centers[:, 1])
        # Gaussian radial basis hill elevation
        height = np.sum(self.heights * np.exp(-(dists ** 2) / (2 * self.radii ** 2)))
        return float(height)

    def get_pitch_roll(self, x: float, y: float, eps: float = 1e-3) -> tuple[float, float]:
        z_center = self.get_height(x, y)
        dz_dx = (self.get_height(x + eps, y) - z_center) / eps
        dz_dy = (self.get_height(x, y + eps) - z_center) / eps
        
        pitch = float(-np.arctan(dz_dx))
        roll = float(np.arctan(dz_dy))
        return pitch, roll
