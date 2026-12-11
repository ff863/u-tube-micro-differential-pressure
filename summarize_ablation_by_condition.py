"""按 Sheet1 的工况分组，统计平均 IoU 和消融后下降的帧数。"""

import argparse
from contextlib import closing
from pathlib import Path
import re
from statistics import mean

from openpyxl import load_workbook


WORKBOOK = Path("消融试验_整图双轮廓.xlsx")
CONDITIONS = {"3": "反光", "4": "阴影", "5": "气泡", "2": "高光", "1": "正常"}


def frame_number(value):
    """将 Excel 中的 0974、974 和 974.0 对齐到同一帧。"""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return int(str(value).strip())


def read_iou(sheet):
    """读取逐帧 IoU，每一列对应 Excel 表头中的一个试验组。"""
    rows = sheet.values
    header = next(rows, ())
    if not header or header[0] != "帧号":
        raise ValueError("「逐帧IoU」的 A1 应为「帧号」。")
    columns = [(i, str(name).strip()) for i, name in enumerate(header[1:], 1) if name]
    if not columns:
        raise ValueError("「逐帧IoU」中找不到试验组列。")

    scores = {}
    for row in rows:
        if row[0] in (None, ""):
            continue
        frame = frame_number(row[0])
        if frame in scores:
            raise ValueError(f"「逐帧IoU」中帧号 {frame} 重复。")
        values = [row[i] for i, _ in columns]
        if any(not isinstance(value, (int, float)) or not 0 <= value <= 1 for value in values):
            raise ValueError(f"帧 {frame} 的 IoU 必须是 0 到 1 之间的数值。")
        scores[frame] = values
    if not scores:
        raise ValueError("「逐帧IoU」中没有数据。")
    return [name for _, name in columns], scores


def read_conditions(sheet):
    """从 Sheet1 的 A、B 两列读取帧号和工况编号。"""
    labels = {}
    for frame_cell, label_cell in sheet.iter_rows(min_row=2, max_col=2, values_only=True):
        if frame_cell in (None, ""):
            continue
        frame = frame_number(frame_cell)
        if frame in labels:
            raise ValueError(f"「Sheet1」中帧号 {frame} 重复。")

        # 多工况可写成 34 或 3 4，此帧计入反光和阴影。
        if isinstance(label_cell, float) and label_cell.is_integer():
            label_cell = int(label_cell)
        codes = re.sub(r"[\s,，、/]+", "", str(label_cell))
        if not codes or any(code not in CONDITIONS for code in codes) or len(set(codes)) != len(codes):
            raise ValueError(f"帧 {frame} 的工况编号无效：{label_cell!r}，请检查「Sheet1」。")
        labels[frame] = codes
    return labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xlsx", nargs="?", type=Path, default=WORKBOOK, help="要统计的 Excel 文件")
    parser.add_argument("--labels-file", type=Path, help="含有工况标签 Sheet1 的工作簿")
    args = parser.parse_args()

    try:
        with closing(load_workbook(args.xlsx, read_only=True, data_only=True)) as book:
            if "逐帧IoU" not in book:
                raise ValueError("工作簿缺少「逐帧IoU」工作表。")
            groups, scores = read_iou(book["逐帧IoU"])
        with closing(load_workbook(args.labels_file or args.xlsx, read_only=True, data_only=True)) as book:
            if "Sheet1" not in book:
                raise ValueError("工况标签工作簿缺少「Sheet1」工作表。")
            labels = read_conditions(book["Sheet1"])

        if "完整组" not in groups:
            raise ValueError("「逐帧IoU」需要有「完整组」列，供逐帧比较。")
        complete_index = groups.index("完整组")

        missing_labels = sorted(scores.keys() - labels.keys())
        missing_scores = sorted(labels.keys() - scores.keys())
        if missing_labels or missing_scores:
            raise ValueError(
                f"两张表的帧号未全部匹配。缺少工况的帧：{missing_labels}；"
                f"缺少 IoU 的帧：{missing_scores}。"
            )
    except (OSError, ValueError) as error:
        parser.exit(1, f"统计失败：{error}\n")

    frames_by_condition = {
        code: [frame for frame, codes in labels.items() if code in codes]
        for code in CONDITIONS
    }
    columns = [f"{name}（{len(frames_by_condition[code])} 帧）" for code, name in CONDITIONS.items()]
    print(f"已匹配 {len(scores)} 帧。表中数值为平均 IoU，括号内为下降帧数/该工况总帧数。")
    print("| 试验组 | " + " | ".join(columns) + " |")
    print("|---|" + "---:|" * len(columns))
    for i, group in enumerate(groups):
        cells = []
        for frames in frames_by_condition.values():
            if not frames:
                cells.append("—")
                continue
            cell = f"{mean(scores[frame][i] for frame in frames):.3f}"
            if i != complete_index:
                # 用同一帧的原始 IoU 比较，避免四舍五入掩盖变化。
                lower_count = sum(scores[frame][i] < scores[frame][complete_index] for frame in frames)
                cell += f"（{lower_count}/{len(frames)}）"
            cells.append(cell)
        print(f"| {group} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
