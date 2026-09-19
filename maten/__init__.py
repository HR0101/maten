"""Maten（摩天）: 空撮映像のビルの辺を音楽のビートに合わせて押し出すビジュアライザ。"""

from .config import Config
from .pipeline import run

__all__ = ["Config", "run", "__version__"]
__version__ = "0.1.0"
