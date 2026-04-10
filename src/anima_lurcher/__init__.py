"""ANIMA LURCHER — Wave 10 WARDOG Module.

Paper: Layer-Guided UAV Tracking: Enhancing Efficiency and Occlusion Robustness
ArXiv: 2602.13636
"""

from .version import __version__
from .config import load_config
from .model import LGTrackLite

__all__ = ["__version__", "load_config", "LGTrackLite"]
