"""Maten: 空撮映像のビルの辺を音楽のビートに合わせて押し出すビジュアライザ。"""

from __future__ import annotations

__all__ = ["Config", "run"]

from .config import Config


def run(cfg: Config, preview: bool = False, useAudio: bool = True) -> None:
  """Maten パイプラインを実行する（重量級依存の遅延インポート）。"""
  from .pipeline import run as _run

  _run(cfg, preview=preview, useAudio=useAudio)
