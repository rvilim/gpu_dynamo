"""PyTorch port of MagIC dynamo simulation."""

__version__ = "0.1.0"

from .config import Config, load_config, get_default_config
from . import constants
from . import radial
from . import horizontal
from . import blocking
