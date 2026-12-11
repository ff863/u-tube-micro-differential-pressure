
import argparse
from contextlib import closing
from importlib import import_module
from pathlib import Path
from statistics import mean, median, stdev
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from openpyxl import Workbook, load_workbook

from summarize_ablation_by_condition import CONDITIONS, frame_number, read_conditions


paper_method = import_module("chapter 3")
PROJECT = Path(__file__).resolve().parent
ROI_ROOT = PROJECT / "more model" / "roi"
ORIGINAL_DIR = ROI_ROOT / "1"
ROI_DIR = ROI_ROOT / "all roi original"
MASK_DIR = ROI_ROOT / "img" / "roi with standard"
OUTPUT_DIR = Path(".")
OUTPUT_FILE = OUTPUT_DIR / "消融试验.xlsx"
OUTPUT_TWO_CONTOURS = OUTPUT_DIR / "消融试验_整图双轮廓.xlsx"
OUTPUT_HEIGHT = OUTPUT_DIR / "消融试验_高度差误差_程序导出.xlsx"

SIGMA_SCALE = 0.005
EPS = 1e-6
KERNEL_SIZE = 5
MIN_CONTOUR_AREA = 50
GAUSSIAN_KERNEL = paper_method.GAUSSIAN_KERNEL
SCALE_MM_PER_PX = paper_method.SCALE_MM_PER_PIXEL

SATURATION = paper_method.SATURATION_THRESHOLD
WHOLE_CONTOURS = 2
ANNOTATION_SATURATION = 150
CROP_TOP = 120
GROUPS = {
    "full": "完整组",
    "no_saturation_roi": "去饱和度定位",
    "no_equalization": "去亮度均衡",
    "no_exr": "去ExR",
    "no_postprocessing": "去后处理",
}


def full_group(roi):
    """完整组。亮度均衡、ExR、Otsu、闭运算及最大轮廓筛选。"""
    # 校正 HSV 的 V 通道，再重建彩色 ROI。
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    brightness = hsv[:, :, 2].astype(np.float32)
    sigma = SIGMA_SCALE * brightness.shape[0]
    illumination = cv2.GaussianBlur(brightness, GAUSSIAN_KERNEL, sigma)
    corrected = brightness / (illumination + EPS) * illumination.mean()
    low, high = corrected.min(), corrected.max()
    hsv[:, :, 2] = ((corrected - low) / (high - low + EPS) * 255).astype(np.uint8)
    equalized = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    # 用浮点通道计算 ExR，再做 Otsu 分割。
    b, g, r = cv2.split(equalized.astype(np.float32))
    exr = 2 * r - g - b
    feature = cv2.normalize(exr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, mask = cv2.threshold(feature, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 先做竖直闭运算，再做水平闭运算，最后填充有效的最大外轮廓。
    vertical = cv2.getStructuringElement(cv2.MORPH_RECT, (1, (KERNEL_SIZE * 4) | 1))
    horizontal = cv2.getStructuringElement(cv2.MORPH_RECT, ((KERNEL_SIZE * 5) | 1, 1))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, vertical)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, horizontal)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        mask = np.zeros_like(mask)
        if cv2.contourArea(largest) > MIN_CONTOUR_AREA:
            cv2.drawContours(mask, [largest], -1, 255, cv2.FILLED)
    return mask


def without_saturation(image, contour_count=WHOLE_CONTOURS):
    """去饱和度定位。直接处理整幅原图，按横向中心分配左右轮廓。"""

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    brightness = hsv[:, :, 2].astype(np.float32)
    sigma = SIGMA_SCALE * brightness.shape[0]
    illumination = cv2.GaussianBlur(brightness, GAUSSIAN_KERNEL, sigma)
    corrected = brightness / (illumination + EPS) * illumination.mean()
    low, high = corrected.min(), corrected.max()
    hsv[:, :, 2] = ((corrected - low) / (high - low + EPS) * 255).astype(np.uint8)
    equalized = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    # 在整图上计算 ExR、做 Otsu 分割和两次闭运算。
    b, g, r = cv2.split(equalized.astype(np.float32))
    exr = 2 * r - g - b
    feature = cv2.normalize(exr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, mask = cv2.threshold(feature, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    vertical = cv2.getStructuringElement(cv2.MORPH_RECT, (1, (KERNEL_SIZE * 4) | 1))
    horizontal = cv2.getStructuringElement(cv2.MORPH_RECT, ((KERNEL_SIZE * 5) | 1, 1))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, vertical)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, horizontal)


    # 整图含两侧液柱，默认保留面积最大的两个有效外轮廓。
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid = [contour for contour in contours if cv2.contourArea(contour) > MIN_CONTOUR_AREA]
    largest = sorted(valid, key=cv2.contourArea, reverse=True)[:contour_count]
    if contour_count == 1:
        result = np.zeros_like(mask)
        if largest:
            cv2.drawContours(result, largest, -1, 255, cv2.FILLED)
        placed = (result, 0, 0)
        return [placed, placed]

    candidates = []
    for contour in largest:
        x, y, width, height = cv2.boundingRect(contour)
        part = np.zeros((height, width), dtype=np.uint8)
        cv2.drawContours(part, [contour], -1, 255, cv2.FILLED, offset=(-x, -y))
        candidates.append((part, x, y))
    candidates.sort(key=lambda item: item[1] + item[0].shape[1] / 2)

    if len(candidates) == 2:
        return candidates
    missing = (None, 0, 0)
    if not candidates:
        return [missing, missing]
    part, x, _ = candidates[0]
    if x + part.shape[1] / 2 < image.shape[1] / 2:
        return [candidates[0], missing]
    return [missing, candidates[0]]


def without_equalization(roi):
    """去亮度均衡。直接从原始 ROI 计算 ExR。"""
    b, g, r = cv2.split(roi.astype(np.float32))
    exr = 2 * r - g - b
    feature = cv2.normalize(exr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, mask = cv2.threshold(feature, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    vertical = cv2.getStructuringElement(cv2.MORPH_RECT, (1, (KERNEL_SIZE * 4) | 1))
    horizontal = cv2.getStructuringElement(cv2.MORPH_RECT, ((KERNEL_SIZE * 5) | 1, 1))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, vertical)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, horizontal)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        mask = np.zeros_like(mask)
        if cv2.contourArea(largest) > MIN_CONTOUR_AREA:
            cv2.drawContours(mask, [largest], -1, 255, cv2.FILLED)
    return mask


def without_exr(roi):
    """去 ExR。亮度均衡后，用反相灰度进行 Otsu 分割。"""
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    brightness = hsv[:, :, 2].astype(np.float32)
    sigma = SIGMA_SCALE * brightness.shape[0]
    illumination = cv2.GaussianBlur(brightness, GAUSSIAN_KERNEL, sigma)
    corrected = brightness / (illumination + EPS) * illumination.mean()
    low, high = corrected.min(), corrected.max()
    hsv[:, :, 2] = ((corrected - low) / (high - low + EPS) * 255).astype(np.uint8)
    equalized = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    # 用反相灰度保持阈值分割的前景极性。
    gray = cv2.cvtColor(equalized, cv2.COLOR_BGR2GRAY)
    feature = cv2.bitwise_not(gray)
    _, mask = cv2.threshold(feature, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    vertical = cv2.getStructuringElement(cv2.MORPH_RECT, (1, (KERNEL_SIZE * 4) | 1))
    horizontal = cv2.getStructuringElement(cv2.MORPH_RECT, ((KERNEL_SIZE * 5) | 1, 1))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, vertical)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, horizontal)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        mask = np.zeros_like(mask)
        if cv2.contourArea(largest) > MIN_CONTOUR_AREA:
            cv2.drawContours(mask, [largest], -1, 255, cv2.FILLED)
    return mask


def without_postprocessing(roi):
    """去后处理。返回亮度均衡、ExR 和 Otsu 得到的二值掩膜。"""
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    brightness = hsv[:, :, 2].astype(np.float32)
    sigma = SIGMA_SCALE * brightness.shape[0]
    illumination = cv2.GaussianBlur(brightness, GAUSSIAN_KERNEL, sigma)
    corrected = brightness / (illumination + EPS) * illumination.mean()
    low, high = corrected.min(), corrected.max()
    hsv[:, :, 2] = ((corrected - low) / (high - low + EPS) * 255).astype(np.uint8)
    equalized = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    b, g, r = cv2.split(equalized.astype(np.float32))
    exr = 2 * r - g - b
    feature = cv2.normalize(exr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, mask = cv2.threshold(feature, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask


def read_image(path, flags):
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), flags)
    if image is None:
        raise ValueError(f"无法读取图像：{path}")
    return image


def read_mask(path):
    mask = read_image(path, cv2.IMREAD_UNCHANGED)
    if mask.ndim == 3:
        conversions = {3: cv2.COLOR_BGR2GRAY, 4: cv2.COLOR_BGRA2GRAY}
        mask = cv2.cvtColor(mask, conversions[mask.shape[2]])
    if mask.ndim != 2 or mask.dtype != np.uint8:
        raise ValueError(f"无法识别掩膜格式：{path}")
    _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    if not np.any(binary == 255):
        raise ValueError(f"标注掩膜无液柱前景：{path}")
    return binary


def locate_rois(image, saturation, *, historical=False):
    """按论文定位流程裁出左右 ROI，保留原图坐标以便计算 IoU。"""
    if image.shape[0] <= CROP_TOP:
        return []
    channel = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
    if historical:
        _, binary = cv2.threshold(channel, saturation, 255, cv2.THRESH_BINARY)
    else:
        binary = np.where(channel >= saturation, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = sorted(
        (cv2.boundingRect(contour) for contour in contours if cv2.contourArea(contour) > 300),
        key=lambda box: box[0],
    )
    if len(boxes) < 2:
        return []

    rois = []
    for (x, _, width, _), shift in ((boxes[0], 0), (boxes[-1], -15)):
        left = max(0, x - 20 + shift)
        right = min(image.shape[1], left + width + 65)
        rois.append((image[CROP_TOP:, left:right], left, CROP_TOP))
    return rois


def read_annotation(frame, side, placed_roi, roi_dir=ROI_DIR, mask_dir=MASK_DIR):
    """用 S=150 的历史裁框把已有标注对齐回原图。"""
    roi, left, top = placed_roi
    saved = read_image(roi_dir / f"{frame}{side}.jpg", cv2.IMREAD_COLOR)
    truth = read_mask(mask_dir / f"{frame}{side}_pseudo.png")
    if truth.shape != saved.shape[:2]:
        raise ValueError(f"{frame} 第{side}侧人工掩膜与历史 ROI 尺寸不同")

    # 历史裁框存在 JPEG 重编码和缩放，先对齐尺寸再核对图像内容。
    aligned = roi
    if saved.shape[:2] != roi.shape[:2]:
        aligned = cv2.resize(roi, saved.shape[:2][::-1], interpolation=cv2.INTER_AREA)
        truth = cv2.resize(truth, roi.shape[:2][::-1], interpolation=cv2.INTER_NEAREST)
    saved_gray = cv2.cvtColor(saved, cv2.COLOR_BGR2GRAY)
    aligned_gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    correlation = float(np.corrcoef(saved_gray.ravel(), aligned_gray.ravel())[0, 1])
    if not np.isfinite(correlation) or correlation < 0.99:
        raise ValueError(f"{frame} 第{side}侧历史裁框回配失败，相关系数 {correlation:.5f}")
    return (truth, left, top), correlation


def iou_in_annotation(annotation, prediction):
    """掩膜按原图坐标对齐，IoU 仅使用人工标注区。"""
    truth, tx, ty = annotation
    mask, px, py = prediction
    aligned = np.zeros_like(truth)
    if mask is not None:
        left, right = max(tx, px), min(tx + truth.shape[1], px + mask.shape[1])
        top, bottom = max(ty, py), min(ty + truth.shape[0], py + mask.shape[0])
        if left < right and top < bottom:
            aligned[top-ty:bottom-ty, left-tx:right-tx] = mask[top-py:bottom-py, left-px:right-px]
    intersection = cv2.countNonZero(cv2.bitwise_and(truth, aligned))
    union = cv2.countNonZero(cv2.bitwise_or(truth, aligned))
    return intersection / union


def compare_frame(
    path, saturation=SATURATION, whole_contours=WHOLE_CONTOURS, *, roi_dir=ROI_DIR, mask_dir=MASK_DIR
):
    """运行五组并返回原图、人工标注、预测掩膜、IoU 和裁框核对数据。"""
    frame = path.stem
    image = read_image(path, cv2.IMREAD_COLOR)
    old_rois = locate_rois(image, ANNOTATION_SATURATION, historical=True)
    if not old_rois:
        raise ValueError(f"{frame} 无法重建人工标注的历史裁框")
    rois = locate_rois(image, saturation)

    predictions = {"no_saturation_roi": without_saturation(image, whole_contours)}
    if rois:
        predictions.update({
            "full": [(full_group(roi), x, y) for roi, x, y in rois],
            "no_equalization": [(without_equalization(roi), x, y) for roi, x, y in rois],
            "no_exr": [(without_exr(roi), x, y) for roi, x, y in rois],
            "no_postprocessing": [(without_postprocessing(roi), x, y) for roi, x, y in rois],
        })
    else:
        for group in ("full", "no_equalization", "no_exr", "no_postprocessing"):
            predictions[group] = [(None, 0, 0)] * 2

    annotations, checks = [], []
    for side, old_roi in enumerate(old_rois):
        annotation, correlation = read_annotation(frame, side + 1, old_roi, roi_dir, mask_dir)
        annotations.append(annotation)
        truth, left, _ = annotation
        right = left + truth.shape[1]
        new_left = new_right = None
        relation = "未检出两侧裁框"
        if rois:
            roi, new_left, _ = rois[side]
            new_right = new_left + roi.shape[1]
            relation = "与标注相交" if max(left, new_left) < min(right, new_right) else "与标注无相交"
        checks.append((frame, ("左", "右")[side], path.name, image.shape[1], image.shape[0],
                       left, right, new_left, new_right, relation, correlation))

    scores = {
        group: [iou_in_annotation(truth, mask) for truth, mask in zip(annotations, predictions[group])]
        for group in GROUPS
    }
    return image, annotations, predictions, scores, checks


def show_liquid_levels(frame, predictions, fit_level, show=True):
    """拼接五组左右二值掩膜，并在原图纵坐标基准上显示拟合液位线。"""
    if not show:
        fitted_positions = {}
        for group, pair in predictions.items():
            fitted_positions[group] = []
            for mask, _, top in pair:
                row = fit_level(mask) if mask is not None else -1
                fitted_positions[group].append(None if row is None or row < 0 else top + row)
        return fitted_positions

    titles = ("Full", "No saturation ROI", "No equalization", "No ExR", "No postprocessing")
    masks = [item for group in GROUPS for item in predictions[group] if item[0] is not None]
    if masks:
        first_row = min(top for _, _, top in masks)
        last_row = max(top + mask.shape[0] for mask, _, top in masks)
        max_width = max(mask.shape[1] for mask, _, _ in masks)
    else:
        first_row, last_row, max_width = 0, 240, 88

    outer, group_gap, side_gap = 10, 12, 4
    group_count = len(GROUPS)
    width_limit = (1200 - 2 * outer - (group_count - 1) * group_gap - group_count * side_gap) // (2 * group_count)
    scale = min(1.0, width_limit / max_width, 560 / (last_row - first_row))
    side_width = max(92, round(max_width * scale))
    mask_height = max(1, round((last_row - first_row) * scale))
    group_width = 2 * side_width + side_gap
    top_margin, bottom_margin = 58, 28
    width = 2 * outer + group_count * group_width + (group_count - 1) * group_gap
    preview = np.full((top_margin + mask_height + bottom_margin, width, 3), 242, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    ink = (30, 30, 30)

    fitted_positions = {group: [None, None] for group in GROUPS}
    cv2.putText(preview, f"Frame {frame}", (outer, 22), font, 0.6, ink, 1, cv2.LINE_AA)
    for index, (group, title) in enumerate(zip(GROUPS, titles)):
        group_left = outer + index * (group_width + group_gap)
        title_width = cv2.getTextSize(title, font, 0.52, 1)[0][0]
        title_x = group_left + (group_width - title_width) // 2
        cv2.putText(preview, title, (title_x, 46), font, 0.52, ink, 1, cv2.LINE_AA)

        for side, (mask, _, top) in enumerate(predictions[group]):
            side_left = group_left + side * (side_width + side_gap)
            preview[top_margin:top_margin + mask_height, side_left:side_left + side_width] = 0
            label = ("L", "R")[side]
            cv2.putText(preview, label, (side_left + side_width // 2 - 4, top_margin + mask_height + 19),
                        font, 0.49, ink, 1, cv2.LINE_AA)
            if mask is None:
                continue

            # 掩膜可相对各自裁框起点不同，但每组的纵向位置均按原图行坐标显示。
            max_y = top_margin + mask_height - 1
            start_y = min(max_y, top_margin + round((top - first_row) * scale))
            end_y = top_margin + round((top + mask.shape[0] - first_row) * scale)
            end_y = max(start_y + 1, end_y)
            mask_width = max(1, round(mask.shape[1] * scale))
            start_x = side_left + (side_width - mask_width) // 2
            view = cv2.resize(mask, (mask_width, end_y - start_y), interpolation=cv2.INTER_NEAREST)
            preview[start_y:end_y, start_x:start_x + mask_width] = view[:, :, None]

            # 直接调用原始拟合函数，再将 ROI 行坐标换回原图行坐标。
            fitted_row = fit_level(mask)
            if fitted_row is None or fitted_row < 0:
                continue
            row = top + fitted_row
            fitted_positions[group][side] = row
            columns = np.flatnonzero((mask == 255).any(axis=0))
            line_y = min(end_y - 1, top_margin + round((row - first_row) * scale))
            line_x1 = start_x + int(columns[0]) * mask_width // mask.shape[1]
            line_x2 = start_x + int(columns[-1]) * mask_width // mask.shape[1]
            color = ((255, 245, 0), (0, 230, 255))[side]
            cv2.line(preview, (line_x1, line_y), (line_x2, line_y), color, 2, cv2.LINE_AA)

    cv2.imshow("Five-group binary liquid levels", preview)
    cv2.waitKey(500)
    return fitted_positions


def original_paths(original_dir=ORIGINAL_DIR):
    return {
        path.stem.casefold(): path
        for path in original_dir.iterdir()
        if path.suffix.lower() in (".jpg", ".jpeg", ".png")
    }


def save_report(output, saturation, samples, sides, checks, summary, whole_contours=WHOLE_CONTOURS):
    """生成完整工作簿后再更新输出文件。"""
    workbook = Workbook()
    workbook.remove(workbook.active)
    names = tuple(GROUPS.values())
    tables = (
        ("61帧汇总", ("方案", "帧数", "平均IoU", "最低IoU", "对应帧号"), summary, (3, 4)),
        ("逐帧IoU", ("帧号", *names), samples, (2, 3, 4, 5, 6)),
        ("逐侧IoU", ("帧号", "侧别", *names), sides, (3, 4, 5, 6, 7)),
        ("人工标注和定位核对", ("帧号", "侧别", "原图文件", "原图宽/px", "原图高/px",
                           "标注原图左界/px", "标注原图右界/px", f"S{saturation}左界/px",
                           f"S{saturation}右界/px", f"S{saturation}裁框与标注位置", "旧裁框图像相关性"),
         checks, ()),
        ("说明", ("项目", "内容"), (
            ("饱和度定位", f"完整组及三个 ROI 消融组使用 S={saturation}。"),
            ("去饱和度定位", f"整幅原图做亮度均衡、ExR、Otsu 和闭运算，再保留面积最大的 {whole_contours} 个有效外轮廓。"),
            ("整图双轮廓的左右分配", "按轮廓横向中心从左到右分别与左右标注比较。"),
            ("去亮度均衡", "直接对裁出的 ROI 计算 ExR，保留 Otsu 和后处理。"),
            ("去 ExR", "亮度均衡后用反相灰度做 Otsu，保留后处理。"),
            ("高斯核尺寸", f"{GAUSSIAN_KERNEL[0]}×{GAUSSIAN_KERNEL[1]}"),
            ("去后处理", "保留 Otsu，移除竖直和水平闭运算及最大轮廓筛选。"),
            ("人工掩膜与 IoU", "用 S=150 历史裁框回配掩膜。在两侧标注区分别计分，取算术平均。"),
        ), ()),
    )
    for name, header, rows, percentages in tables:
        sheet = workbook.create_sheet(name)
        sheet.append(header)
        for row in rows:
            sheet.append(row)
        sheet.freeze_panes = "B2"
        sheet.auto_filter.ref = sheet.dimensions
        for column in sheet.columns:
            width = min(65, max(len(str(cell.value)) for cell in column) * 1.8 + 4)
            sheet.column_dimensions[column[0].column_letter].width = max(13, width)
        for col in percentages:
            for (cell,) in sheet.iter_rows(min_row=2, min_col=col, max_col=col):
                cell.number_format = "0.00%"

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as stage:
        draft = Path(stage) / output.name
        workbook.save(draft)
        draft.replace(output)


def read_height_column(sheet, first_column):
    values = {}
    for frame, height in sheet.iter_rows(
        min_row=3, min_col=first_column, max_col=first_column + 1, values_only=True
    ):
        if frame in (None, "") or not isinstance(height, (int, float)) or not np.isfinite(height):
            continue
        key = frame_number(frame)
        if key in values and values[key] != height:
            raise ValueError(f"帧 {frame} 有两条不同的高度差")
        values[key] = float(height)
    return values


def add_table(workbook, name, header, rows):
    sheet = workbook.create_sheet(name)
    sheet.append(header)
    for row in rows:
        sheet.append(row)
    sheet.freeze_panes = "B2"
    sheet.auto_filter.ref = sheet.dimensions


def save_height_report(output, frames, saturation, whole_contours, manual_file, labels_file):
    """按人工高度差计算五组误差，并导出逐帧结果与分工况统计。"""
    with closing(load_workbook(manual_file, read_only=True, data_only=True)) as book:
        sheet = book["高度测量"]
        manual = read_height_column(sheet, 3)
        old_heights = read_height_column(sheet, 6)
    with closing(load_workbook(labels_file, read_only=True, data_only=True)) as book:
        labels = read_conditions(book["Sheet1"])

    # ROI 阈值与整图轮廓数沿用原设置时，完整组使用 G 列旧预测。
    historical_setting = saturation == ANNOTATION_SATURATION and whole_contours == WHOLE_CONTOURS
    details = []
    for frame, levels in frames.items():
        key = frame_number(frame)
        if key not in manual:
            continue
        if key not in labels:
            raise ValueError(f"帧 {frame} 缺少工况标签")
        names = [CONDITIONS[code] for code in labels[key]]
        for group, name in GROUPS.items():
            left, right = levels[group]
            measured = None if left is None or right is None else (left - right) * SCALE_MM_PER_PX
            historical = old_heights.get(key) if historical_setting and group == "full" else None
            signed_error = None if measured is None else measured - manual[key]
            details.append((
                frame, "、".join(names), name, manual[key], left, right, measured,
                historical, measured, signed_error,
                None if signed_error is None else abs(signed_error),
                "本次拟合",
            ))
    if not details:
        raise ValueError("原图与「高度测量」的人工读数无共同帧，无法保存误差表。")

    def summarize(condition=None):
        for name in GROUPS.values():
            rows = [row for row in details if row[2] == name and
                    (condition is None or condition in row[1].split("、"))]
            errors = [row[10] for row in rows if row[10] is not None]
            maximum = max(errors) if errors else None
            worst = "、".join(row[0] for row in rows if maximum is not None and row[10] == maximum)
            yield (
                name, len(rows), len(errors), len(rows) - len(errors),
                mean(errors) if errors else None, median(errors) if errors else None, maximum,
                stdev(errors) if len(errors) > 1 else None, worst
            )

    book = Workbook()
    book.remove(book.active)
    summary_headers = (
        "试验组", "样本帧数", "有效帧数", "缺测帧数", "平均绝对误差/mm",
        "中位绝对误差/mm", "最大绝对误差/mm", "绝对误差标准差/mm", "最大误差帧号"
    )
    add_table(book, "五组汇总", summary_headers, summarize())
    add_table(book, "分工况统计", ("工况", *summary_headers), (
        (condition, *row) for condition in CONDITIONS.values() for row in summarize(condition)
    ))
    add_table(book, "逐帧结果", (
        "帧号", "工况", "试验组", "人工高度差/mm", "左液位原图行/px", "右液位原图行/px",
        "本次拟合高度差/mm", "G列旧代码高度差/mm", "用于计算误差的高度差/mm",
        "有符号误差/mm", "绝对误差/mm", "误差预测值来源"
    ), details)
    book["逐帧结果"].freeze_panes = "D2"
    add_table(book, "说明", ("项目", "内容"), (
        ("人工读数", f"{manual_file} 的「高度测量」D列，按C列帧号匹配。"),
        ("样本范围", f"取人工读数与本次试验均覆盖的 {len(details) // len(GROUPS)} 帧，所有试验组按同一批帧对照。"),
        ("工况标签", f"{labels_file} 的 Sheet1。"),
        ("本次参数", f"S={saturation}，高斯核为 {GAUSSIAN_KERNEL[0]}×{GAUSSIAN_KERNEL[1]}，整图组保留 {whole_contours} 个有效轮廓。"),
        ("阈值分割", "五组均采用 Otsu。"),
        ("误差预测值", "五组均采用本次拟合值。历史完整组的 G 列值仅供核对。"),
        ("高度差", f"按原图纵坐标计算（左液位行−右液位行）× {SCALE_MM_PER_PX} mm/px。"),
        ("误差", "绝对误差=|用于计算误差的预测高度差−人工高度差|。缺测留空并从误差统计中排除。")
    ))

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as stage:
        draft = Path(stage) / output.name
        book.save(draft)
        draft.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-dir", type=Path, default=ORIGINAL_DIR)
    parser.add_argument("--roi-dir", type=Path, default=ROI_DIR)
    parser.add_argument("--mask-dir", type=Path, default=MASK_DIR)
    parser.add_argument("--manual-file", type=Path, help="含「高度测量」工作表的人工读数文件")
    parser.add_argument("--labels-file", type=Path, help="含 Sheet1 的工况标签文件")
    parser.add_argument("--height-output", type=Path, default=OUTPUT_HEIGHT)
    parser.add_argument("--show", action="store_true", help="显示五组二值图和拟合液位线")
    parser.add_argument("--saturation", type=int, choices=range(256), metavar="0-255", default=SATURATION)
    parser.add_argument("--whole-contours", type=int, choices=(1, 2), default=WHOLE_CONTOURS, help="去定位组保留的最大外轮廓数量，默认 2")
    parser.add_argument("--output", type=Path, help="Excel 保存路径")
    args = parser.parse_args()
    output = args.output or (OUTPUT_TWO_CONTOURS if args.whole_contours == 2 else OUTPUT_FILE)
    if output.suffix.lower() != ".xlsx":
        parser.error("--output 需要指定 .xlsx 文件")
    if args.manual_file is not None:
        if args.labels_file is None:
            parser.error("统计高度差误差还需指定 --labels-file")
        if args.height_output.suffix.lower() != ".xlsx":
            parser.error("--height-output 需要指定 .xlsx 文件")
        if args.height_output.resolve() == output.resolve():
            parser.error("IoU 与高度差结果须保存为不同的工作簿")
    source_files = {p.resolve() for p in (args.manual_file, args.labels_file) if p is not None}
    outputs = [output] if args.manual_file is None else [output, args.height_output]
    if any(p.resolve() in source_files for p in outputs):
        parser.error("输出路径不能覆盖工况标签或人工读数工作簿")
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    originals = original_paths(args.original_dir)
    frames = sorted({path.stem[:-1] for path in args.roi_dir.glob("*.jpg")})
    if len(frames) != 61 or any(frame not in originals for frame in frames):
        raise ValueError("原图与已标注的 61 帧未能全部匹配")

    fit_level = paper_method.liquid_level_calculate
    samples, sides, checks = [], [], []
    frame_levels = {}
    for frame in frames:
        _, _, predictions, scores, frame_checks = compare_frame(
            originals[frame], args.saturation, args.whole_contours, roi_dir=args.roi_dir, mask_dir=args.mask_dir
        )
        samples.append((frame, *(mean(scores[group]) for group in GROUPS)))
        sides.extend((frame, label, *(scores[group][i] for group in GROUPS))
                     for i, label in enumerate(("左", "右")))
        checks.extend(frame_checks)
        if args.manual_file is not None or args.show:
            frame_levels[frame] = show_liquid_levels(frame, predictions, fit_level, show=args.show)

    if args.show:
        cv2.destroyAllWindows()

    summary = []
    print(f"S={args.saturation}，共 {len(samples)} 帧")
    for i, name in enumerate(GROUPS.values(), start=1):
        values = [row[i] for row in samples]
        lowest = min(values)
        ids = "、".join(row[0] for row in samples if abs(row[i] - lowest) < 1e-12)
        summary.append((name, len(values), mean(values), lowest, ids))
        print(f"{name}  平均 IoU {mean(values):.4%}  最低 IoU {lowest:.4%}（{ids}）")
    # save_report(output, args.saturation, samples, sides, checks, summary, args.whole_contours)
    save_report(output, args.saturation, samples, sides, checks, summary, args.whole_contours)
    print(f"IoU 结果表：{output}")
    if args.manual_file is not None:
        save_height_report(
            args.height_output, frame_levels, args.saturation, args.whole_contours, args.manual_file, args.labels_file
        )
        print(f"高度差误差表：{args.height_output}")


if __name__ == "__main__":
    main()
