# 3DGS Palette Recolor

3D Gaussian Splatting（3DGS）のシーンを、参照画像（ゲームアセットのプレビュー画像など）から抽出したカラーパレットで再配色する Python ツールです。**K-means によるパレット抽出・Lab 色空間での色みの比較・近傍ガウシアンの重み付き多数決** を組み合わせ、実写ベースの 3DGS をアセットの配色に寄せることを目指しています。

[![紹介動画（YouTube）](figures/intro_thumbnail.png)](https://youtu.be/NlvWZ6HFSEo)

▶ 画像をクリックすると YouTube で紹介動画を再生します

![再配色の比較](figures/comparison.png)

上段: 参照画像と、そこから抽出した 10 色のパレット。下段: 左から元の 3DGS、ガウシアンごとに RGB で最も近いパレット色へ置き換えた場合、本手法。
1 点ずつ置き換えると葉の多くが茶色になりますが、本手法では葉は緑・幹は茶色に分かれ、元の陰影も残ります。
※ 基本色（SH の DC 成分）のみを使い、ガウシアンを不透明度付きの円として重ねた簡易描画です。3DGS シーン: [Money Tree (Pachira)](https://superspl.at/scene/45d3761b) by Natural Splats（[CC BY 4.0](http://creativecommons.org/licenses/by/4.0/)、再配色による改変あり）

## 📅 開発期間 (Development period)
- 2026年11月

## 🛠 技術スタック (Tech Stack)

| 項目 | 内容 |
|---|---|
| **Language** | Python 3.14 |
| **Numerical** | NumPy |
| **Clustering / 近傍探索** | scikit-learn（`KMeans`, `NearestNeighbors`） |
| **Color Space** | scikit-image（sRGB ⇔ CIE Lab 変換） |
| **Image** | Pillow, OpenCV |
| **3DGS I/O** | plyfile |
| **CLI** | click |
| **Package Manager** | uv |

## 🎨 概要 (Overview)

参照画像のフォルダと 3DGS の PLY ファイルを入力すると、参照画像の配色で塗り直した PLY を出力します。

- **入力:** 参照画像（透過 PNG 可）のディレクトリと、3DGS の PLY ファイル（`x, y, z, opacity, f_dc_*, f_rest_*` を持つ一般的な形式）
- **出力:** 再配色した PLY ファイル（`output.ply`）。位置・形状・不透明度は変えず、色の係数だけを書き換えます
- **調整できる項目:** パレットの色数、多数決に使う近傍の数、元の明るさを残す割合、視点で変わる色（光沢など）を残す割合

```
参照画像 ──▶ 不透明な画素の色を収集 ──▶ K-means ──▶ カラーパレット (P 色)
                                                           │
3DGS PLY ──▶ f_dc → RGB → Lab ──▶ a*b* で仮ラベル ──▶ 近傍の重み付き多数決
                                                           │
                    元の L* + パレットの a*b* ──▶ f_dc に戻す ──▶ 再配色した PLY
```

## 🧠 アルゴリズム概要 (Algorithm Overview)

| 機能 | アルゴリズム / データ構造 | 計算量（ガウシアン N 個、パレット P 色、近傍 k 個） | 狙い |
|---|---|---|---|
| パレット抽出 | 不透明な画素の重複なしの色 + K-means | O(反復回数 × 色数 × P) | 参照アセットの代表色を P 色に集約。透明な背景の色は除外 |
| 色空間変換 | SH の DC 成分 ⇔ sRGB ⇔ CIE Lab | O(N) | 明るさ（L\*）と色み（a\*b\*）を分けて扱う |
| 仮ラベル | a\*b\* 平面での最近傍パレット色 | O(N·P) | 明るさに左右されずに色を判定 |
| 近傍探索 |  k 近傍探索 | 平均 O(N log N) | 位置が近いガウシアン k 個を取得 |
| ラベル決定 | 不透明度 × 彩度で重み付けした多数決 | O(N·k·P) | 半透明な点や色の薄い点は周囲の色に合わせる |
| 再配色 | 元の L\* + パレット色の a\*b\* | O(N) | 陰影を保ったまま配色だけを変更 |
| 視点依存の色 | 高次 SH 係数（`f_rest_*`）を比率倍 | O(N) | 光沢などを残すかどうかを選べる |

## 🚀 技術的なこだわり (Technical Highlights)

以下の数値は、Kenney「Mini Forest」のプレビュー画像 22 枚から作った 10 色のパレットで、3DGS シーン「Money Tree (Pachira)」（163,878 ガウシアン）を再配色して計測したものです。

### 1. 透明な画素を除いたパレット抽出

```python
# convert_3dgs_color.py — extract_colors
img = np.array(Image.open(os.path.join(ref_dir, i)).convert("RGBA"))
img = cv2.resize(img, (64, 64), interpolation=cv2.INTER_NEAREST)
color_list = np.unique(img.reshape(-1, 4), axis=0)
color_list = color_list[color_list[:, 3] > 0]  # 透明な画素を除く
```

- 参照画像は透過 PNG で、画素の大半が透明です。`RGB` で読み込むと、透明部分に入っている見えない背景色がパレットの候補に混ざるため、`RGBA` で読み込んで alpha = 0 の画素を除外しています
- 縮小に `INTER_NEAREST` を使い、補間によって元の画像にない中間色が生まれないようにしています
- 重複を除いた色に対して K-means を行うため、画素数ではなく色の種類で代表色が決まり、面積の小さい部位の色もパレットに残りやすくなっています

### 2. 3DGS の色表現（球面調和関数）と色空間の変換

```python
# convert_3dgs_color.py — SH の DC 成分 ⇔ RGB
SH_C0 = 0.28209479177387814

def f_dc_to_rgb(f_dc):
    return np.clip(0.5 + SH_C0 * np.asarray(f_dc), 0.0, 1.0)

def rgb_to_f_dc(rgb):
    return ((np.asarray(rgb, dtype=np.float32) - 0.5) / SH_C0).astype(np.float32)
```

- 3DGS は色を球面調和関数（SH）の係数で持ちます。視点に依存しない基本色は 0 次の係数 `f_dc` で、`RGB = 0.5 + SH_C0 * f_dc` で RGB と相互に変換できます
- PLY の `opacity` はシグモイドをかける前の値なので、`1 / (1 + exp(-opacity))` で 0〜1 の不透明度に戻してから使っています
- RGB を CIE Lab に変換し、明るさ（L\*）と色み（a\*b\*）を分けて扱えるようにしています

### 3. 色み（a\*b\*）だけで比べる仮ラベル

```python
# convert_3dgs_color.py — recolor_gaussians
dist = np.linalg.norm(lab[:, None, 1:] - pal_lab[None, :, 1:], axis=2)  # (N, P)
own_label = dist.argmin(axis=1)
```

- RGB の距離で比べると、明るさの差に引っ張られて、同じ葉の中でも明るい点と暗い点が別の色に割り当てられます
- 明るさを除いた a\*b\* だけで比べることで、周囲 16 点の過半数とラベルが食い違う点の割合が **37.1% → 5.3%** に減りました

### 4. 不透明度 × 彩度で重み付けした近傍の多数決

```python
# convert_3dgs_color.py — recolor_gaussians
w = opacity * (chroma + 1e-3)
_, idx = NearestNeighbors(n_neighbors=n_neighbors).fit(xyz).kneighbors(xyz)

votes = np.zeros((data.shape[0], palette.shape[0]))
for k in range(palette.shape[0]):
    votes[:, k] = (w[idx] * (own_label[idx] == k)).sum(axis=1)
max_label = np.argmax(votes, axis=1)
```

- 3DGS の画面上の色は、多数の半透明なガウシアンの重ね合わせで決まります。そのため 1 つのガウシアンの色は見た目の色と一致せず、点ごとに判定すると緑の葉の中に茶色が混ざります
- 位置が近い k 個のガウシアンで多数決を取り、**半透明な点や暗い・色の薄い点ほど票を軽く**することで、色みが当てにならない点は周囲の色に合わせます。`+ 1e-3` は、近傍が全て彩度 0 のときに全ての票が 0 になるのを防ぐためです
- 多数決の後は、ラベルが周囲と食い違う点が **5.3% → 0.8%** に減りました
- ループはパレットの色数（P 回）だけで、全ガウシアンを NumPy でまとめて計算しています。PLY の読み書きを含めて、MacBook Air M2 16GB で約 2 秒で処理できます

### 5. 明るさ（L\*）を保った再配色

```python
# convert_3dgs_color.py — recolor_gaussians
new_lab = pal_lab[max_label].copy()
new_lab[:, 0] = (
    keep_lightness * lab[:, 0] + (1 - keep_lightness) * pal_lab[max_label, 0]
)
new_f_dc = rgb_to_f_dc(color.lab2rgb(new_lab))
```

- 色み（a\*b\*）だけをパレット色に置き換え、明るさ（L\*）は元の値を残すことで、元のシーンの陰影を保ったまま配色を変えています
- 暗いガウシアンは暗いまま正しい色みになるので、明るい別の色が混ざって濁ることがありません
- `--keep_lightness` を 0 に近づけると、パレット色そのままの明るさになり、単色に近いのっぺりとした見た目になります

### 6. 視点で変わる色（高次の SH）の扱い

```python
# convert_3dgs_color.py — recolor_gaussians
for name in data.dtype.names:
    if name.startswith("f_rest_"):
        data[name] *= sh_rest_ratio
```

- 高次の SH 係数 `f_rest_*` には、撮影時の光沢・映り込み・光の当たり方が含まれます
- `--sh_rest_ratio 1.0` で光沢などの見え方を残し、`0.0` でどの角度からも同じパレット色に見えるようにできます

## 📂 ディレクトリ構成 (Project Structure)

```
3dgs-palette-recolor/
├── convert_3dgs_color.py  # 再配色スクリプト（CLI）
├── pyproject.toml         # プロジェクト設定・依存パッケージ
├── uv.lock                # 依存パッケージのバージョン固定
├── .python-version        # Python 3.14
├── figures/
│   └── comparison.png     # README の比較画像
├── assets/                # 3DGS シーン・3D アセット（.gitignore で除外）
```

## 📦 セットアップと使い方 (Setup & Usage)

### 前提条件

- Python 3.14
- [uv](https://docs.astral.sh/uv/)

### 手順

```bash
# リポジトリのクローン
git clone https://github.com/niajf/3dgs-palette-recolor.git
cd 3dgs-palette-recolor

# 依存パッケージのインストール
uv sync

# 実行（カレントディレクトリに output4.ply を出力）
uv run python convert_3dgs_color.py \
  --ref_dir path/to/reference_images \
  --target_ply path/to/scene.ply
```

### オプション

| オプション | 既定値 | 説明 |
|---|---|---|
| `--ref_dir` | （必須） | 参照画像のディレクトリ。不透明な画素の色からパレットを作る |
| `--target_ply` | （必須） | 再配色する 3DGS の PLY ファイル |
| `--n_palette` | `10` | パレットの色数（K-means のクラスタ数） |
| `--n_neighbors` | `16` | 多数決に使う近傍ガウシアンの数。大きいほど色の境界がなめらか |
| `--keep_lightness` | `1.0` | 元の明るさを残す割合。`1.0` で元の陰影を保持、`0.0` でパレット色の明るさ |
| `--sh_rest_ratio` | `1.0` | 視点で変わる色（光沢など）を残す割合（0.0〜1.0） |

## 🎯 実装機能一覧 (Features)

- **パレット抽出:** 参照画像の不透明な画素の色を K-means で P 色に集約
- **色空間変換:** SH の DC 成分 ⇔ sRGB ⇔ CIE Lab の相互変換
- **仮ラベル:** 明るさを除いた a\*b\* 平面で最も近いパレット色を選択
- **近傍の多数決:** 不透明度 × 彩度で重み付けし、位置の近い k 個のガウシアンで色を決定
- **明るさの保持:** 元の L\* を残し、色みだけをパレット色に置き換え（割合は調整可能）
- **視点依存の色の調整:** 高次 SH 係数を 0.0〜1.0 倍して、光沢などの残し具合を調整
- **CLI:** click によるコマンドラインインターフェース（既定値付きのヘルプ表示）

## 🖼 使用素材 (Credits)

動作確認・比較画像・紹介動画には以下の素材を使用しました（素材のファイル自体はリポジトリに含まれていません）。

- **Money Tree (Pachira)** by [Natural Splats](https://superspl.at/user/naturalsplats) — [superspl.at](https://superspl.at/scene/45d3761b)、[CC BY 4.0](http://creativecommons.org/licenses/by/4.0/)
- **Mini Forest** by [Kenney](https://www.kenney.nl) — [CC0](http://creativecommons.org/publicdomain/zero/1.0/)
- **Forward Plan (bgm-000050)** from [casper.tw/free-music/](https://www.casper.tw/free-music/business/#bgm-000050) — [ライセンス](https://www.casper.tw/free-music/license/)（商用利用可、クレジット表記は任意）。紹介動画の BGM として使用

## 🤖 AI の使用について (AI Usage)

本プロジェクトでは、一部の処理で AI（Claude）を使用しています。以下に記載のない関数・処理は自身で実装したものです。

| 分類 | 意味 |
|---|---|
| **AI生成** | AI が生成したコード・文章を使用 |
| **AIのアドバイスを元に作成** | AI からの助言（不具合の指摘・設計方針など）を参考に実装 |

### AI生成

| ファイル | 関数 / 対象 | 内容 |
|---|---|---|
| | ファイル全体 | コメント・docstring |
| [README.md](README.md) | ファイル全体 | 構成・文章 |

### AIのアドバイスを元に作成

| ファイル | 関数 / 対象 | 内容 |
|---|---|---|
| [convert_3dgs_color.py](convert_3dgs_color.py) | `extract_colors` | 透明な画素の除外、`INTER_NEAREST` による縮小 |
