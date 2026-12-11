import argparse
import csv
from itertools import accumulate
from pathlib import Path

import cv2
import numpy as np


OUTPUT_DIR = Path("threshold_validation")
SATURATION_THRESHOLD = 120
THRESHOLDS = (110, 115, SATURATION_THRESHOLD, 125, 130)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def list_images(folder):
    paths = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise ValueError(f"目录内没有找到图像：{folder}")
    return paths


def read_image(path):
    try:
        encoded = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(encoded, cv2.IMREAD_COLOR) if encoded.size else None
    except (OSError, cv2.error):
        return None


def s_channel(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]


def write_statistics(datasets, output_dir, show_histogram):
    summary_rows = []
    histograms = {}
    bins = np.arange(256)
    for sample_name, folder in datasets.items():
        paths = list_images(folder)
        counts = np.zeros(256, dtype=np.int64)
        read_count = 0
        for path in paths:
            image = read_image(path)
            if image is None:
                print(f"无法读取来源图像：{path}")
                continue
            # 累加像素频数，等价于拼接全部 S 通道像素再做统计。
            counts += cv2.calcHist([s_channel(image)], [0], None, [256], [0, 256]).ravel().astype(np.int64)
            read_count += 1
        if not read_count:
            raise ValueError(f"目录内没有可读取的图像：{folder}")
        pixel_count = int(counts.sum())
        mean = float(np.dot(bins, counts) / pixel_count)
        levels = np.flatnonzero(counts)
        cumulative = list(accumulate(counts.tolist()))
        # 在频数表中寻找排序后两相邻像素，保留原百分位数的线性插值规则。
        ranks = (pixel_count - 1) * np.array([0.25, 0.50, 0.75])
        lower = np.floor(ranks).astype(np.int64)
        upper = np.ceil(ranks).astype(np.int64)
        lo_value = np.searchsorted(cumulative, lower, side="right")
        hi_value = np.searchsorted(cumulative, upper, side="right")
        quartiles = lo_value + (hi_value - lo_value) * (ranks - lower)

        histograms[sample_name] = counts
        summary_rows.append((sample_name, str(folder), read_count, len(paths) - read_count,
                             pixel_count, f"{mean:.6f}", int(levels[0]), int(levels[-1]), *quartiles))
        print(f"{sample_name}：{read_count}/{len(paths)} 张，S 像素总体均值 {mean:.6f}")

    with (output_dir / "s_summary.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(("sample_set", "image_dir", "image_count", "read_errors", "pixel_count",
                         "mean_s", "min_s", "max_s", "q25_s", "q50_s", "q75_s"))
        writer.writerows(summary_rows)
    with (output_dir / "s_histogram.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(("s_value", *histograms))
        writer.writerows(zip(bins, *histograms.values()))

    if show_histogram:
        import matplotlib.pyplot as plt

        for name, counts in histograms.items():
            plt.stairs(counts, np.arange(257) - 0.5, label=name)
        plt.axvline(SATURATION_THRESHOLD, linestyle="--", label=f"T = {SATURATION_THRESHOLD}")
        plt.xlabel("HSV S value")
        plt.ylabel("Pixel count")
        plt.legend()
        plt.tight_layout()
        plt.show()


def detect_roi_candidates(s, threshold):
    height, width = s.shape
    mask = np.where(s >= threshold, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bounds = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > 300]
    bounds.sort(key=lambda rect: rect[0])
    if len(bounds) < 2:
        return len(bounds), "fewer_than_two_contours", []
    if height <= 120:
        return len(bounds), "empty_crop", []

    # 与 chapter 3.py 保持一致：左右最外候选，横向扩边，右框偏移 -15，
    # 纵向从第 120 行裁到图底。右边界按实际数组切片裁到图宽。
    boxes = []
    for bound, x_shift in ((bounds[0], 0), (bounds[-1], -15)):
        x, _, contour_width, _ = bound
        x1 = max(0, x - 20 + x_shift)
        x2 = min(width, x1 + contour_width + 40 + 25)
        boxes.append((x1, 120, x2, height))
    return len(bounds), "pair_available", boxes


def make_review_panel(preview, scale, title, boxes=()):
    panel = cv2.copyMakeBorder(preview, 28, 0, 0, 0, cv2.BORDER_CONSTANT, value=(29, 29, 29))
    cv2.putText(panel, title, (7, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.51, (255, 255, 255), 1, cv2.LINE_AA)
    for side, (x1, y1, x2, y2), color in zip(("L", "R"), boxes, ((0, 255, 0), (0, 220, 255))):
        p1 = (round(x1 * scale), 28 + round(y1 * scale))
        p2 = (min(preview.shape[1] - 1, round((x2 - 1) * scale)),
              28 + min(preview.shape[0] - 1, round((y2 - 1) * scale)))
        cv2.rectangle(panel, p1, p2, color, 2)
        cv2.putText(panel, side, (p1[0] + 3, p1[1] + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)
    return panel


def export_review(folder, output_dir):
    paths = list_images(folder)
    review_dir = output_dir / "review_images"
    review_dir.mkdir(exist_ok=True)
    fields = (
        "image", "review_image", "threshold", "candidate_count", "candidate_status",
        "left_x1", "left_y1", "left_x2", "left_y2", "right_x1", "right_y1", "right_x2", "right_y2",
        "scene", "manual_pass", "manual_reason",
    )
    # 人工检查列留空。候选状态只表示程序是否给出框，不能代替定位成功。
    count_written = 0
    with (output_dir / "roi_review.csv").open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, path in enumerate(paths, 1):
            image = read_image(path)
            if image is None:
                writer.writerows({"image": path.name, "threshold": t, "candidate_status": "read_error"}
                                 for t in THRESHOLDS)
                continue

            s = s_channel(image)
            height, width = s.shape
            scale = min(460 / width, 520 / height, 1)
            preview = cv2.resize(image, (round(width * scale), round(height * scale)),
                                 interpolation=cv2.INTER_AREA)
            panels = [make_review_panel(preview, scale, f"Original | Frame {index:04d}")]
            relative_review_path = f"review_images/{index:04d}.jpg"
            rows = []

            for threshold in THRESHOLDS:
                count, status, boxes = detect_roi_candidates(s, threshold)
                label = f"T={threshold} | {count} contours"
                if not boxes:
                    label += " | no pair"
                panels.append(make_review_panel(preview, scale, label, boxes))
                row = {"image": path.name, "review_image": relative_review_path, "threshold": threshold,
                       "candidate_count": count, "candidate_status": status}
                # x2、y2 是原图坐标中裁剪区间的右边界和下边界，不包含该列或行。
                for side, box in zip(("left", "right"), boxes):
                    for coord, value in zip(("x1", "y1", "x2", "y2"), box):
                        row[f"{side}_{coord}"] = value
                rows.append(row)

            sheet = np.vstack((np.hstack(panels[:3]), np.hstack(panels[3:])))
            ok, encoded = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
            if not ok:
                raise OSError(f"无法生成审阅图：{path}")
            encoded.tofile(output_dir / relative_review_path)
            writer.writerows(rows)
            count_written += 1
            if index % 100 == 0:
                print(f"已处理 {index}/{len(paths)} 帧", flush=True)
    print(f"已生成 {count_written}/{len(paths)} 张候选框审阅图，人工核对表包含 {len(paths) * len(THRESHOLDS)} 行。")


def main():
    parser = argparse.ArgumentParser(description="统计 S 通道阈值来源，并导出双 ROI 候选框供人工核对。")
    parser.add_argument("--mode", choices=("stats", "review", "all"), default="all")
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--reference-roi-dir", type=Path)
    parser.add_argument("--validation-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--show-histogram", action="store_true", help="显示统计直方图；CSV 可用于 Origin。")
    args = parser.parse_args()
    if args.mode in ("stats", "all") and args.source_dir is None:
        parser.error("统计模式需要 --source-dir 指定用于确定阈值的图像目录")
    if args.mode in ("review", "all") and args.validation_dir is None:
        parser.error("验证模式需要 --validation-dir 指定独立图像目录")
    if args.mode == "all":
        source_files = {path.resolve() for path in list_images(args.source_dir)}
        validation_files = {path.resolve() for path in list_images(args.validation_dir)}
        if source_files & validation_files:
            parser.error("确定阈值和验证阈值的图像文件须相互独立")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.mode in ("review", "all") and (args.output_dir / "roi_review.csv").exists():
        parser.error("目标目录已有 roi_review.csv，请为本次验证指定新的 --output-dir，以保留已有人工核对记录。")
    if args.mode in ("stats", "all"):
        datasets = {"source_frames": args.source_dir}
        if args.reference_roi_dir is not None:
            datasets["historical_roi"] = args.reference_roi_dir
        write_statistics(datasets, args.output_dir, args.show_histogram)
    if args.mode in ("review", "all"):
        export_review(args.validation_dir, args.output_dir)
    print(f"输出目录：{args.output_dir}")


if __name__ == "__main__":
    main()
