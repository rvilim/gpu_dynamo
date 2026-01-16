"""Configuration loading and management."""

from dataclasses import dataclass
from pathlib import Path

import yaml


def _prime_decomposition(nlon: int) -> int:
    """Find closest nlon with prime decomposition 2^i * 3^j * 5^k >= nlon.

    Matches Fortran truncation.f90 prime_decomposition subroutine.
    """
    dist_min = 100.0
    result = nlon
    for i in range(13):
        for j in range(7):
            for k in range(7):
                candidate = (2**i) * (3**j) * (5**k)
                dist = candidate - nlon
                if 0 <= dist < dist_min:
                    dist_min = dist
                    result = candidate
    return result


@dataclass
class GridConfig:
    n_r_max: int
    n_cheb_max: int
    l_max: int
    m_max: int
    n_r_ic_max: int
    n_cheb_ic_max: int
    nalias: int
    minc: int

    # Derived quantities (computed in __post_init__)
    n_theta_max: int = 0
    n_phi_tot: int = 0
    n_phi_max: int = 0
    lm_max: int = 0

    def __post_init__(self):
        # Derived quantities matching Fortran truncation.f90 exactly
        # See lines 66-72 in truncation.f90
        n_theta_max_init = (30 * self.l_max) // self.nalias
        n_phi_tot_init = 2 * n_theta_max_init
        # Apply prime decomposition (find closest 2^i * 3^j * 5^k >= n_phi_tot)
        self.n_phi_tot = _prime_decomposition(n_phi_tot_init)
        self.n_phi_max = self.n_phi_tot // self.minc
        self.n_theta_max = self.n_phi_tot // 2
        # Total (l,m) combinations: sum over m of (l_max - m + 1)
        self.lm_max = sum(
            self.l_max - m + 1 for m in range(0, self.m_max + 1, self.minc)
        )


@dataclass
class PhysicsConfig:
    ra: float       # Rayleigh number
    ek: float       # Ekman number
    pr: float       # Prandtl number
    prmag: float    # Magnetic Prandtl number
    radratio: float # Radius ratio


@dataclass
class BoundaryConditionsConfig:
    ktops: int  # Entropy BC at CMB
    kbots: int  # Entropy BC at ICB
    ktopv: int  # Velocity BC at CMB
    kbotv: int  # Velocity BC at ICB


@dataclass
class InitialConditionsConfig:
    l_start_file: bool
    init_b1: int
    amp_b1: float
    init_s1: int
    amp_s1: float


@dataclass
class TimeSteppingConfig:
    n_time_steps: int
    courfac: float
    alffac: float
    dtmax: float
    alpha: float
    time_scheme: str = "CNAB2"  # Time integration scheme


@dataclass
class InnerCoreConfig:
    sigma_ratio: float
    n_rot_ic: int


@dataclass
class MantleConfig:
    n_rot_ma: int


@dataclass
class Config:
    grid: GridConfig
    physics: PhysicsConfig
    boundary_conditions: BoundaryConditionsConfig
    initial_conditions: InitialConditionsConfig
    time_stepping: TimeSteppingConfig
    inner_core: InnerCoreConfig
    mantle: MantleConfig


def load_config(path: str | Path) -> Config:
    """Load configuration from YAML file."""
    with open(path) as f:
        data = yaml.safe_load(f)

    return Config(
        grid=GridConfig(**data["grid"]),
        physics=PhysicsConfig(**data["physics"]),
        boundary_conditions=BoundaryConditionsConfig(**data["boundary_conditions"]),
        initial_conditions=InitialConditionsConfig(**data["initial_conditions"]),
        time_stepping=TimeSteppingConfig(**data["time_stepping"]),
        inner_core=InnerCoreConfig(**data["inner_core"]),
        mantle=MantleConfig(**data["mantle"]),
    )


def get_default_config() -> Config:
    """Load the default dynamo benchmark configuration."""
    config_path = Path(__file__).parent.parent.parent / "config" / "dynamo_benchmark.yaml"
    return load_config(config_path)
