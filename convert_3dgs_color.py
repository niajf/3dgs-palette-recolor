"""参照画像から作ったカラーパレットで 3DGS の PLY を再配色するスクリプト。"""

import os
import click

import numpy as np
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors

from skimage import color
from PIL import Image
import cv2

from plyfile import PlyData, PlyElement

# 0 次の SH 係数で、基本色は RGB = 0.5 + SH_C0 * f_dc で表される
SH_C0 = 0.28209479177387814


def extract_colors(ref_dir):
    """ref_dir 内の全画像から、不透明な画素の色を重複なしで 0〜1 の RGB 配列として集める。"""

    unique_colors = []  # 参照する画像の全ての色を保存するリスト

    for i in os.listdir(ref_dir):
        # 透明な背景の色を除くため RGBA で読み込む
        img = np.array(Image.open(os.path.join(ref_dir, i)).convert("RGBA"))

        # INTER_NEAREST なら元の画像にない中間色が生まれない
        img = cv2.resize(img, (64, 64), interpolation=cv2.INTER_NEAREST)
        color_list = np.unique(img.reshape(-1, 4), axis=0)
        color_list = color_list[color_list[:, 3] > 0]  # 透明な画素を除く
        color_list = color_list[:, :3].tolist()
        unique_colors += color_list

    unique_colors = np.unique(unique_colors, axis=0)
    unique_colors = unique_colors.astype(np.float32) / 255.0

    return unique_colors


def generate_color_palette(colors, palette_num):
    """K-means で色を palette_num 個に分類し、各クラスタの中心をパレット色として返す。"""
    kmeans = KMeans(n_clusters=palette_num, random_state=0).fit(colors)

    return kmeans.cluster_centers_


def get_vertex_from_ply(target_ply):
    """3DGS の PLY を読み込み、ガウシアンのデータ (vertex 要素) を返す。"""
    plydata = PlyData.read(target_ply)
    vertex = plydata["vertex"]

    return vertex


def f_dc_to_rgb(f_dc):
    """SH の DC 成分を 0〜1 の RGB に変換する。"""
    return np.clip(0.5 + SH_C0 * np.asarray(f_dc), 0.0, 1.0)


def rgb_to_f_dc(rgb):
    """0〜1 の RGB を SH の DC 成分に変換する。"""
    return ((np.asarray(rgb, dtype=np.float32) - 0.5) / SH_C0).astype(np.float32)


def recolor_gaussians(vertex, palette, n_neighbors, keep_lightness, sh_rest_ratio):
    """各ガウシアンに近傍の多数決でパレット色を割り当て、再配色した PlyElement を返す。"""

    data = vertex.data.copy()  # 元のデータは書き換えない
    xyz = np.stack([data["x"], data["y"], data["z"]], axis=-1)
    f_dc = np.stack([data["f_dc_0"], data["f_dc_1"], data["f_dc_2"]], axis=-1)
    opacity = 1.0 / (
        1.0 + np.exp(-data["opacity"])
    )  # シグモイドで 0〜1 の不透明度にする

    # Lab に変換し、明るさ (L*) と色み (a*b*) を分けて扱う
    lab = color.rgb2lab(f_dc_to_rgb(f_dc))
    pal_lab = color.rgb2lab(palette)

    # 明るさを無視し、色み (a*b*) だけで最も近いパレット色を仮ラベルにする
    dist = np.linalg.norm(lab[:, None, 1:] - pal_lab[None, :, 1:], axis=2)
    own_label = dist.argmin(axis=1)

    # 半透明な点や色の薄い点ほど票が軽くなるよう、不透明度 × 彩度を重みにする
    chroma = np.linalg.norm(lab[:, 1:], axis=1)
    w = opacity * (chroma + 1e-3)

    _, idx = NearestNeighbors(n_neighbors=n_neighbors).fit(xyz).kneighbors(xyz)

    # votes[i, k] は、点 i の近傍のうち仮ラベルが k の点の重みの合計
    votes = np.zeros((data.shape[0], palette.shape[0]))
    for k in range(palette.shape[0]):
        votes[:, k] = (w[idx] * (own_label[idx] == k)).sum(axis=1)

    max_label = np.argmax(votes, axis=1)

    # 色みはパレット色を使い、明るさは keep_lightness の割合で元の値を残す
    new_lab = pal_lab[max_label].copy()
    new_lab[:, 0] = (
        keep_lightness * lab[:, 0] + (1 - keep_lightness) * pal_lab[max_label, 0]
    )
    new_f_dc = rgb_to_f_dc(color.lab2rgb(new_lab))

    data["f_dc_0"] = new_f_dc[:, 0]
    data["f_dc_1"] = new_f_dc[:, 1]
    data["f_dc_2"] = new_f_dc[:, 2]

    # 視点で変わる色成分 (光沢など) を sh_rest_ratio の割合だけ残す
    for name in data.dtype.names:
        if name.startswith("f_rest_"):
            data[name] *= sh_rest_ratio

    return PlyElement.describe(data, "vertex")


@click.command(context_settings={"show_default": True})
@click.option(
    "--ref_dir",
    type=str,
    help="Directory of reference images. The color palette is extracted from "
    "the colors of their non-transparent pixels.",
)
@click.option(
    "--target_ply",
    type=str,
    help="Path to the 3D Gaussian Splatting PLY file to recolor.",
)
@click.option(
    "--n_palette",
    type=int,
    default=10,
    help="Number of colors in the palette (number of K-means clusters).",
)
@click.option(
    "--n_neighbors",
    type=int,
    default=16,
    help="Number of nearby Gaussians that vote to decide each Gaussian's "
    "palette color. Larger values give smoother color regions.",
)
@click.option(
    "--keep_lightness",
    type=float,
    default=1.0,
    help="How much of the original lightness to keep (0.0 to 1.0). "
    "1.0 keeps the original shading; 0.0 uses the palette colors' lightness.",
)
@click.option(
    "--sh_rest_ratio",
    type=click.FloatRange(0.0, 1.0),
    default=1.0,
    help="How much of the original view-dependent color (higher-order SH "
    "coefficients f_rest_*) to keep (0.0 to 1.0). 0.0 shows the same palette "
    "color from every angle; 1.0 keeps view-dependent effects such as highlights.",
)
def main(ref_dir, target_ply, n_palette, n_neighbors, keep_lightness, sh_rest_ratio):
    """Recolor a 3D Gaussian Splatting PLY file with a color palette extracted
    from reference images. The result is written to output4.ply."""

    if ref_dir is None:
        raise Exception("ref_dir must be set.")

    if target_ply is None:
        raise Exception("target_ply must be set.")

    unique_colors = extract_colors(ref_dir)
    palette = generate_color_palette(unique_colors, n_palette)
    vertex = get_vertex_from_ply(target_ply)
    vertex_out = recolor_gaussians(
        vertex, palette, n_neighbors, keep_lightness, sh_rest_ratio
    )

    PlyData([vertex_out]).write("output4.ply")


if __name__ == "__main__":
    main()
