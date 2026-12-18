# Maten（摩天）

音楽のビート・低域エネルギー・曲の盛り上がり（ドロップ）に同期して、空撮映像のビルの辺を 1 フレームずつ検出し、建物の側面テクスチャを延長方向へ押し出して合成するオーディオリアクティブ・ビジュアライザです。

## 特徴

- **ビル側面の精密な毎フレーム追跡 & 押し出し**: OpenCV FastLineDetector / Hough + 倍角ベクトル統合 (`cos 2θ, sin 2θ`) + Forward-Backward Lucas-Kanade オプティカルフローで建築エッジを毎フレーム追跡し、建物の実外壁テクスチャを延長方向へ押し出します。
- **`--careful` 高精細モード**: 処理時間より精度を優先し、原寸検出 (`--proc-scale 1.0`)・毎フレーム検出 (`--detect-every 1`)・高トラック上限 (`--max-tracks 1200`)・外壁奥行き伸長 (`--stretch-depth 24.0`)・高画質エンコード (`--crf 14`) を一発で有効化できます。
- **音楽構造連動**: `librosa` によるビート・小節・帯域エネルギー・ドロップ検出と連動し、カット編集 (`--fit-mode edit`) や閃光・ズームを同期します。
- **ModernGL HDR + ACES Filmic**: 外部 GLSL シェーダによる側面テクスチャ押し出し・分離ガウスブルーム・ACES Filmic トーンマッピングを行います。
- **外部素材不要の `--demo` & 音声付き `--preview`**: `--demo` でプロシージャル夜景摩天楼＋128 BPM 音源を自動生成して即座に試せます。`--preview` では OS 既定プレイヤー（macOS: `afplay`、他: `ffplay`）で音声を同期再生します。
- **6種類の組み込み `--style`**: `default`, `careful`, `neon`, `minimal`, `kinetic`, `monochrome` をワンコマンドで切り替えられます。

## セットアップ

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# ffmpeg が PATH にあることを確認
ffmpeg -version
```

## クイックスタート

外部素材なしでデモを実行（音声付きプレビュー / 高精細書き出し）:

```bash
python -m maten --demo --preview
python -m maten --demo --careful --out demo_careful.mp4
```

手持ちの動画と音源で 1 フレームずつ丁寧に書き出す:

```bash
python -m maten --video aerial.mp4 --audio track.wav --careful --out out.mp4
```

組み込みスタイル一覧と設定差分を確認:

```bash
python -m maten --list-styles
```

全80以上の詳細パラメータヘルプを表示:

```bash
python -m maten --help-all
```

## 設定の優先順位

以下の順序で上書き適用されます（後者が優先）:

1. `Config` 既定値
2. `--style <name>`
3. `--careful`
4. `--preset <path.json>`
5. コマンドラインで明示指定されたフラグ（例: `--hue 0.8`）

## 主要パラメータ一覧

### 入出力・尺合わせ

| フラグ | 既定値 | 説明 |
| --- | --- | --- |
| `--video` | `""` | 入力動画パス |
| `--audio` | `""` | 入力音声パス |
| `--out` | `"out.mp4"` | 出力動画パス（`.mp4` / `.mov` / `.mkv`） |
| `--fps` | `0.0` | 出力 FPS（`0` で入力動画準拠） |
| `--width` | `0` | 出力横幅 px（`0` で原寸） |
| `--start` | `0.0` | 書き出し開始位置（音声の秒、`M:SS` 可） |
| `--duration` | `0.0` | 書き出し尺（秒、`0` で末尾まで） |
| `--fit-mode` | `"edit"` | 尺合わせ方式（`edit` / `stretch` / `loop` / `none`） |
| `--cut-threshold` | `0.03` | カット検出閾値（`0` で無効） |

### 音楽解析・線分検出

| フラグ | 既定値 | 説明 |
| --- | --- | --- |
| `--bpm` | `0.0` | 手動 BPM（`0` で自動推定） |
| `--subdiv` | `1` | ビート分割（`1`=4分, `2`=8分, `4`=16分） |
| `--proc-scale` | `0.65` | 検出時の内部縮小率（`1.0` で原寸精密検出） |
| `--detect-every` | `1` | 線分検出の間隔（`1` で毎フレーム検出） |
| `--max-tracks` | `600` | 最大同時追跡線分数 |
| `--min-len-rel` | `0.03` | 最小線分長（画面比） |

### 面の押し出し・見た目

| フラグ | 既定値 | 説明 |
| --- | --- | --- |
| `--max-ext-rel` | `0.35` | 最大押し出し長（画面対角比） |
| `--min-edge-rel` | `0.04` | 最小エッジ長（画面比） |
| `--top-ratio` | `1.0` | 上位採用線分の比率 |
| `--tip-fade` | `0.15` | 押し出し先端のフェード比率 |
| `--face-min-width` | `28.0` | 面を生成する最小線分長 (px) |
| `--band-length-ratio` | `1.0` | 帯の長さ比率 |
| `--face-max-height-rel` | `0.26` | 面の最大高さ（画面比） |
| `--glow-gain` | `0.6` | HDR グロー強度 |
| `--contrast` | `1.10` | 最終コントラスト |

## テスト実行

```bash
.venv/bin/python -m unittest discover -s tests -v
```
