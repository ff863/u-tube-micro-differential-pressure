import argparse
import os
import re

import cv2
import numpy as np


GAUSSIAN_KERNEL = (7, 7)

FIG_W_CM = 7.0
FIG_H_CM = 5.0
FIGSIZE_4_3_15CM = (FIG_W_CM / 2.54, FIG_H_CM / 2.54)

FONT_PT = 7.5
LW_GRID = 0
LW_SPINE = 0.75
LW_CURVE = 0.45

CHINESE_FONT_PATH = r"C:\Windows\Fonts\simsun.ttc"
ENGLISH_FONT_PATH = r"C:\Windows\Fonts\times.ttf"
CHINESE_FONT_FAMILY = "SimSun"
ENGLISH_FONT_FAMILY = "Times New Roman"

TITLE_TEXT = "V通道垂直对比 Vertical comparison of the V channel"
X_LABEL_TEXT = "像素位置 Pixel location (mm)"
Y_LABEL_TEXT = "灰度值 Gray scale (0~255)"
LEGEND_BEFORE = "校正前 BEFORE V"
LEGEND_ILLUMINATION = "光照分量 ENVIRONMENT L(x,y)"
LEGEND_AFTER = "校正后 AFTER V"



def retinex_v_channel_profiles(image_bgr, sigma_scale=0.005, eps=1e-6, column=None):
    """Return vertical center-column profiles for V, illumination L(x,y), and Retinex-corrected V."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    v_before = hsv[:, :, 2].astype(np.float32)

    sigma = sigma_scale * v_before.shape[0]
    illumination = cv2.GaussianBlur(v_before, GAUSSIAN_KERNEL, sigma)

    l_mean = float(np.mean(illumination))
    reflectance = v_before / (illumination + eps) * l_mean
    minimum, maximum = reflectance.min(), reflectance.max()
    retinex_v = ((reflectance - minimum) / (maximum - minimum + eps) * 255).astype(np.uint8)

    if column is None:
        column = v_before.shape[1] // 2
    column = int(np.clip(column, 0, v_before.shape[1] - 1))

    return {
        "column": column,
        "before_v": v_before[:, column],
        "illumination": illumination[:, column],
        "after_v": retinex_v[:, column],
    }


def _split_mixed_text(text):
    """Split CJK and non-CJK runs so Chinese and English can use different fonts."""
    return re.findall(r"[\u4e00-\u9fff]+|[^\u4e00-\u9fff]+", text)


def _is_cjk_text(text):
    return bool(re.search(r"[\u4e00-\u9fff]", text))


def _load_pil_font(font_path, size):
    from PIL import ImageFont

    try:
        return ImageFont.truetype(font_path, size)
    except OSError:
        return ImageFont.load_default()


def _text_size(draw, text, font):
    if not text:
        return 0, 0
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def _draw_mixed_text(draw, xy, text, font_cn, font_en, fill=(0, 0, 0), anchor="lt"):
    parts = _split_mixed_text(text)
    sizes = []
    for part in parts:
        font = font_cn if _is_cjk_text(part) else font_en
        sizes.append(_text_size(draw, part, font))

    total_w = sum(w for w, _h in sizes)
    total_h = max((h for _w, h in sizes), default=0)
    x, y = xy

    if anchor.endswith("m"):
        x -= total_w / 2
    elif anchor.endswith("r"):
        x -= total_w
    if anchor.startswith("m"):
        y -= total_h / 2
    elif anchor.startswith("b"):
        y -= total_h

    cursor_x = int(round(x))
    top_y = int(round(y))
    for part, (_w, h) in zip(parts, sizes):
        font = font_cn if _is_cjk_text(part) else font_en
        draw.text((cursor_x, top_y + (total_h - h) // 2), part, font=font, fill=fill)
        cursor_x += _w


def _draw_rotated_mixed_text(base_image, center_xy, text, font_cn, font_en, fill=(0, 0, 0), angle=90):
    from PIL import Image, ImageDraw

    measure = Image.new("RGBA", (10, 10), (255, 255, 255, 0))
    measure_draw = ImageDraw.Draw(measure)
    parts = _split_mixed_text(text)
    sizes = []
    for part in parts:
        font = font_cn if _is_cjk_text(part) else font_en
        sizes.append(_text_size(measure_draw, part, font))

    text_w = max(1, sum(w for w, _h in sizes))
    text_h = max(1, max((h for _w, h in sizes), default=1))
    text_image = Image.new("RGBA", (text_w + 8, text_h + 8), (255, 255, 255, 0))
    text_draw = ImageDraw.Draw(text_image)
    _draw_mixed_text(text_draw, (4, 4), text, font_cn, font_en, fill=fill, anchor="lt")
    rotated = text_image.rotate(angle, expand=True)

    x = int(center_xy[0] - rotated.width / 2)
    y = int(center_xy[1] - rotated.height / 2)
    base_image.alpha_composite(rotated, (x, y))


def _mpl_font_properties():
    from matplotlib.font_manager import FontProperties

    return (
        FontProperties(fname=CHINESE_FONT_PATH, size=FONT_PT),
        FontProperties(fname=ENGLISH_FONT_PATH, size=FONT_PT),
    )


def _mpl_text_width(fig, renderer, text, font_properties):
    if not text:
        return 0.0
    width, _height, _descent = renderer.get_text_width_height_descent(
        text,
        font_properties,
        ismath=False,
    )
    return width / fig.bbox.width


def _draw_mpl_mixed_text(fig, renderer, x, y, text, font_cn, font_en, ha="center", va="center", rotation=0):
    parts = _split_mixed_text(text)
    fonts = [font_cn if _is_cjk_text(part) else font_en for part in parts]

    if rotation == 0:
        widths = [_mpl_text_width(fig, renderer, part, font) for part, font in zip(parts, fonts)]
        total_width = sum(widths)
        if ha == "center":
            cursor_x = x - total_width / 2
        elif ha == "right":
            cursor_x = x - total_width
        else:
            cursor_x = x

        for part, font, width in zip(parts, fonts, widths):
            fig.text(cursor_x, y, part, fontproperties=font, ha="left", va=va)
            cursor_x += width
        return

    advances = []
    for part, font in zip(parts, fonts):
        width_px, _height_px, _descent = renderer.get_text_width_height_descent(part, font, ismath=False)
        advances.append(width_px / fig.bbox.height)

    total_advance = sum(advances)
    if va == "center":
        cursor_y = y - total_advance / 2
    elif va == "top":
        cursor_y = y - total_advance
    else:
        cursor_y = y

    for part, font, advance in zip(parts, fonts, advances):
        fig.text(x, cursor_y, part, fontproperties=font, ha=ha, va="bottom", rotation=rotation)
        cursor_y += advance


def _draw_mpl_mixed_legend(ax, renderer, items, font_cn, font_en):
    x0 = 0.70
    x1 = 0.78
    text_x = 0.805
    y0 = 0.93
    dy = 0.075
    for idx, (_data, color, label, dashed) in enumerate(items):
        y = y0 - idx * dy
        ax.plot(
            [x0, x1],
            [y, y],
            color=color,
            linewidth=LW_CURVE,
            linestyle="--" if dashed else "-",
            transform=ax.transAxes,
            clip_on=False,
        )

        cursor_x = text_x
        parts = _split_mixed_text(label)
        for part in parts:
            font = font_cn if _is_cjk_text(part) else font_en
            ax.text(cursor_x, y, part, fontproperties=font, ha="left", va="center", transform=ax.transAxes)
            cursor_x += _mpl_text_width(ax.figure, renderer, part, font)


# 原有图像绘制代码保留并注释；当前改为导出数据供 Origin 绘图。
# def _plot_profiles_with_cv2(profiles, output_path, title):
#     before = profiles["before_v"]
#     illumination = profiles["illumination"]
#     after = profiles["after_v"]
#     series = [
#         (before, (255, 0, 0), LEGEND_BEFORE, False),
#         (illumination, (0, 0, 255), LEGEND_ILLUMINATION, True),
#         (after, (0, 128, 0), LEGEND_AFTER, False),
#     ]
# 
#     width, height = 3543, 2657
#     left, right, top, bottom = 360, 120, 210, 300
#     plot_w = width - left - right
#     plot_h = height - top - bottom
#     canvas = np.full((height, width, 3), 255, dtype=np.uint8)
# 
#     values = np.concatenate([before, illumination, after]).astype(np.float32)
#     y_min = max(0.0, float(np.floor(values.min() / 10.0) * 10.0 - 10.0))
#     y_max = min(255.0, float(np.ceil(values.max() / 10.0) * 10.0 + 10.0))
#     if y_max <= y_min:
#         y_max = y_min + 1.0
# 
#     n = len(before)
# 
#     def map_x(i):
#         return int(left + i / max(n - 1, 1) * plot_w)
# 
#     def map_y(v):
#         return int(top + (y_max - float(v)) / (y_max - y_min) * plot_h)
# 
#     grid_width = 2
#     spine_width = 4
#     curve_width = 6
#     tick_len = 18
#     text_scale = 1.0
#     text_thickness = 2
# 
#     for tick in range(0, n + 1, 200):
#         x = map_x(min(tick, n - 1))
#         if LW_GRID > 0:
#             cv2.line(canvas, (x, top), (x, top + plot_h), (225, 225, 225), grid_width)
#         cv2.line(canvas, (x, top + plot_h), (x, top + plot_h - tick_len), (0, 0, 0), spine_width)
#         cv2.putText(canvas, str(tick), (x - 28, top + plot_h + 75), cv2.FONT_HERSHEY_SIMPLEX, text_scale, (0, 0, 0), text_thickness)
# 
#     y_tick_start = int(np.ceil(y_min / 20.0) * 20)
#     for tick in range(y_tick_start, int(y_max) + 1, 20):
#         y = map_y(tick)
#         if LW_GRID > 0:
#             cv2.line(canvas, (left, y), (left + plot_w, y), (225, 225, 225), grid_width)
#         cv2.line(canvas, (left, y), (left + tick_len, y), (0, 0, 0), spine_width)
#         cv2.putText(canvas, str(tick), (120, y + 11), cv2.FONT_HERSHEY_SIMPLEX, text_scale, (0, 0, 0), text_thickness)
# 
#     cv2.rectangle(canvas, (left, top), (left + plot_w, top + plot_h), (0, 0, 0), spine_width)
# 
#     for data, color, _label, dashed in series:
#         points = np.array([[map_x(i), map_y(v)] for i, v in enumerate(data)], dtype=np.int32)
#         if dashed:
#             for i in range(0, len(points) - 1, 10):
#                 cv2.line(canvas, tuple(points[i]), tuple(points[min(i + 5, len(points) - 1)]), color, curve_width)
#         else:
#             cv2.polylines(canvas, [points], False, color, curve_width, lineType=cv2.LINE_AA)
# 
#     legend_x, legend_y = width - 1080, top + 80
#     cv2.rectangle(canvas, (legend_x - 35, legend_y - 65), (width - 130, legend_y + 250), (235, 235, 235), 2)
#     cv2.rectangle(canvas, (legend_x - 35, legend_y - 65), (width - 130, legend_y + 250), (255, 255, 255), -1)
#     for idx, (_data, color, _label, dashed) in enumerate(series):
#         y = legend_y + idx * 90
#         if dashed:
#             for x in range(legend_x, legend_x + 150, 42):
#                 cv2.line(canvas, (x, y), (x + 28, y), color, curve_width)
#         else:
#             cv2.line(canvas, (legend_x, y), (legend_x + 150, y), color, curve_width)
# 
#     try:
#         from PIL import Image, ImageDraw
# 
#         pil_image = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)).convert("RGBA")
#         draw = ImageDraw.Draw(pil_image)
#         font_size = 42
#         font_cn = _load_pil_font(CHINESE_FONT_PATH, font_size)
#         font_en = _load_pil_font(ENGLISH_FONT_PATH, font_size)
# 
#         _draw_mixed_text(draw, (width // 2, 115), title, font_cn, font_en, anchor="tm")
#         _draw_mixed_text(draw, (width // 2, height - 90), X_LABEL_TEXT, font_cn, font_en, anchor="tm")
#         _draw_rotated_mixed_text(pil_image, (65, top + plot_h // 2), Y_LABEL_TEXT, font_cn, font_en, angle=90)
# 
#         for idx, (_data, _color, label, _dashed) in enumerate(series):
#             y = legend_y + idx * 90
#             _draw_mixed_text(draw, (legend_x + 200, y - 25), label, font_cn, font_en, anchor="lt")
# 
#         canvas = cv2.cvtColor(np.array(pil_image.convert("RGB")), cv2.COLOR_RGB2BGR)
#     except Exception as exc:
#         print(f"Pillow mixed-font text failed, using OpenCV text fallback: {exc}")
#         cv2.putText(canvas, title, (width // 2 - 470, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (0, 0, 0), 2)
#         cv2.putText(canvas, X_LABEL_TEXT, (width // 2 - 190, height - 90), cv2.FONT_HERSHEY_SIMPLEX, text_scale, (0, 0, 0), text_thickness)
#         cv2.putText(canvas, Y_LABEL_TEXT, (25, top + plot_h // 2), cv2.FONT_HERSHEY_SIMPLEX, text_scale, (0, 0, 0), text_thickness)
#         for idx, (_data, _color, label, _dashed) in enumerate(series):
#             y = legend_y + idx * 90
#             cv2.putText(canvas, label, (legend_x + 200, y + 15), cv2.FONT_HERSHEY_SIMPLEX, text_scale, (0, 0, 0), text_thickness)
# 
#     os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
#     ok = cv2.imwrite(output_path, canvas)
#     if not ok:
#         raise OSError(f"Failed to write output image: {output_path}")
# 
# 
# def plot_profiles(profiles, output_path, title=TITLE_TEXT):
#     x = np.arange(len(profiles["before_v"]))
# 
#     try:
#         import matplotlib as mpl
#         import matplotlib.pyplot as plt
# 
#         mpl.rcParams.update(
#             {
#                 "axes.unicode_minus": False,
#                 "font.size": FONT_PT,
#                 "axes.linewidth": LW_SPINE,
#                 "xtick.major.width": LW_SPINE,
#                 "ytick.major.width": LW_SPINE,
#                 "lines.linewidth": LW_CURVE,
#                 "grid.linewidth": LW_GRID,
#                 "savefig.dpi": 600,
#                 "pdf.fonttype": 42,
#                 "ps.fonttype": 42,
#                 "svg.fonttype": "none",
#             }
#         )
# 
#         font_cn, font_en = _mpl_font_properties()
#         fig, ax = plt.subplots(figsize=FIGSIZE_4_3_15CM)
#         series = [
#             (profiles["before_v"], "blue", LEGEND_BEFORE, False),
#             (profiles["illumination"], "red", LEGEND_ILLUMINATION, True),
#             (profiles["after_v"], "green", LEGEND_AFTER, False),
#         ]
# 
#         for data, color, _label, dashed in series:
#             ax.plot(x, data, color=color, linewidth=LW_CURVE, linestyle="--" if dashed else "-")
# 
#         ax.grid(True, alpha=0.25, linewidth=LW_GRID)
#         ax.tick_params(axis="both", labelsize=FONT_PT, width=LW_SPINE, length=3, direction="in")
#         ax.set_xlabel("")
#         ax.set_ylabel("")
#         ax.set_title("")
# 
#         for tick_label in ax.get_xticklabels() + ax.get_yticklabels():
#             tick_label.set_fontproperties(font_en)
#             tick_label.set_fontsize(FONT_PT)
# 
#         fig.subplots_adjust(left=0.15, right=0.97, bottom=0.18, top=0.88)
#         fig.canvas.draw()
#         renderer = fig.canvas.get_renderer()
# 
#         _draw_mpl_mixed_text(fig, renderer, 0.5, 0.94, title, font_cn, font_en, ha="center", va="center")
#         _draw_mpl_mixed_text(fig, renderer, 0.56, 0.045, X_LABEL_TEXT, font_cn, font_en, ha="center", va="center")
#         _draw_mpl_mixed_text(fig, renderer, 0.035, 0.53, Y_LABEL_TEXT, font_cn, font_en, ha="center", va="center", rotation=90)
#         _draw_mpl_mixed_legend(ax, renderer, series, font_cn, font_en)
# 
#         os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
#         # fig.savefig(output_path, dpi=600, bbox_inches="tight")
#         plt.show()
#         plt.close(fig)
#     except Exception as exc:
#         print(f"Matplotlib plotting failed, using OpenCV/Pillow fallback: {exc}")
#         _plot_profiles_with_cv2(profiles, output_path, title)
# 
# 
# 
def export_profiles_to_csv(profiles, output_path):
    # 导出中心列像素位置及三条曲线数据，供 Origin 绘图。
    x = np.arange(len(profiles["before_v"]))
    data = np.column_stack((x, profiles["before_v"], profiles["illumination"], profiles["after_v"]))
    with open(output_path, "w", newline="", encoding="utf-8-sig") as output_file:
        np.savetxt(
            output_file,
            data,
            delimiter=",",
            header="pixel_index,before_v,illumination,after_v",
            comments="",
            fmt=["%d", "%.6f", "%.6f", "%.6f"],
        )

def main():
    parser = argparse.ArgumentParser(
        description="Export vertical center-column V-channel Retinex data for an ROI image."
    )
    parser.add_argument("--input", required=True, help="Input ROI image path.")
    parser.add_argument("--output", default=None, help="Output Origin CSV data path.")
    parser.add_argument("--sigma-scale", type=float, default=0.005, help="Retinex Gaussian sigma scale.")
    parser.add_argument("--column", type=int, default=None, help="Column index to sample. Defaults to image center.")
    args = parser.parse_args()

    image = cv2.imdecode(np.fromfile(args.input, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Cannot read input image: {args.input}")

    output_path = args.output
    if output_path is None:
        stem, _ = os.path.splitext(args.input)
        output_path = f"{stem}_vertical_V_profile.csv"

    profiles = retinex_v_channel_profiles(
        image,
        sigma_scale=args.sigma_scale,
        column=args.column,
    )
    export_profiles_to_csv(profiles, output_path)


if __name__ == "__main__":
    main()
