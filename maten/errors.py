"""Maten 全体で使う例外クラス。

利用者に原因を伝えて終了すべき失敗は MatenError の派生として送出し、
CLI 側でまとめて捕捉してメッセージだけを表示する。
"""


class MatenError(Exception):
  """Maten が利用者に原因を伝えて終了すべきエラーの基底クラス。"""


class ConfigError(MatenError):
  """設定値やプリセットファイルの不備。"""


class AudioError(MatenError):
  """音源の読み込み・解析の失敗。"""


class VideoError(MatenError):
  """入力動画の読み込みの失敗。"""


class RenderError(MatenError):
  """OpenGL コンテキストやシェーダの失敗。"""


class EncodeError(MatenError):
  """ffmpeg による書き出しの失敗。"""
