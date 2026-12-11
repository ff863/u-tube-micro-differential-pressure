# U 形管气体微差压视觉测量

本项目包含基于饱和度先验和亮度增益均衡的 U 形管视觉测量代码，以及阈值验证、曲线数据导出和消融统计脚本。主流程从原图定位左右液柱，依次进行 V 通道亮度均衡、超红特征（ExR）增强、Otsu 分割、形态学闭运算和最大轮廓筛选，再拟合两侧液位，换算实际高度差和气体压差。

## 文件

| 脚本 | 用途 |
| --- | --- |
| [`chapter 3.py`](chapter%203.py) | 批量读取原图并输出液位高度差（mm）和压差（Pa）。可选保存左右 ROI。 |
| [`test.py`](test.py) | 统计 S 通道像素分布，导出阈值验证的候选 ROI 和人工核对表。 |
| [`retinex_vertical_v_profile.py`](retinex_vertical_v_profile.py) | 导出 ROI 中心列的原始 V 值、估计光照和均衡后 V 值，供 Origin 绘图。 |
| [`ablation_five_groups.py`](ablation_five_groups.py) | 比较完整组与四个单模块消融组，保存逐帧、逐侧 IoU。提供人工读数和工况标签后，可导出高度差误差。 |
| [`summarize_ablation_by_condition.py`](summarize_ablation_by_condition.py) | 将逐帧 IoU 与工况标签按帧号对齐，统计各组平均 IoU 和下降帧数。 |

## 依赖

在仓库根目录使用 Python 3.9 或以上版本运行。

```bash
python -m pip install numpy opencv-python openpyxl
```

`test.py` 使用 `--show-histogram` 时需要额外安装 `matplotlib`。

## 运行示例

将下面的 `data/` 路径替换成自己的输入。仓库提供代码和使用说明，原始图像、视频、人工掩膜、工况标签与人工读数需自行准备。

### 液位和压差测量

```bash
python "chapter 3.py" --input-dir data/originals --output-dir outputs/roi
```

主流程默认采用饱和度阈值 120 和 `7×7` 高斯核。两侧同一图像坐标基准的行坐标差按 `0.1865 mm/pixel` 换算为高度差，再按 `ΔP = ρgΔH × 10⁻³` 换算压差，其中 `ρ = 1000 kg/m³`、`g = 9.81 m/s²`，`ΔH` 以 mm 计。符号由左侧行坐标减右侧行坐标确定。

### 阈值验证与曲线数据

```bash
python test.py --mode all --source-dir data/threshold_source --validation-dir data/threshold_validation --output-dir outputs/threshold_validation
python retinex_vertical_v_profile.py --input data/roi/09851.jpg --output outputs/09851_v_profile.csv
```

阈值统计使用的图像与验证图像分开放置。`test.py` 输出 `s_summary.csv`、`s_histogram.csv`、`roi_review.csv` 和候选框预览。定位成功由人工核对，两侧 ROI 均完整覆盖液柱，且没有纳入大面积无关背景。V 通道脚本按默认中心列导出 CSV，`--column` 可指定其他列。运行曲线导出前应先创建输出目录。

### 消融实验与分工况统计

实验脚本按论文的 61 帧数据组织。以帧号 `0985` 为例，原图使用 `0985.jpg`，历史左右 ROI 使用 `09851.jpg` 和 `09852.jpg`，对应人工掩膜使用 `09851_pseudo.png` 和 `09852_pseudo.png`。阈值 150 用于将历史裁框上的人工掩膜回配到原图。完整组与保留定位的消融组默认使用阈值 120。

```bash
python ablation_five_groups.py --original-dir data/originals --roi-dir data/roi --mask-dir data/masks --output outputs/ablation_iou.xlsx
python summarize_ablation_by_condition.py outputs/ablation_iou.xlsx --labels-file data/conditions.xlsx
```

工况工作簿的 `Sheet1` 中，A 列为帧号，B 列为工况编号。工况顺序为反光（3）、阴影（4）、气泡（5）、高光（2）、正常（1）。

如需同时计算液位高度差误差，传入 `--manual-file` 和 `--labels-file`。人工读数文件使用「高度测量」工作表，从第 3 行起读取 C 列帧号和 D 列人工高度差（mm）。

```bash
python ablation_five_groups.py --original-dir data/originals --roi-dir data/roi --mask-dir data/masks --output outputs/ablation_iou.xlsx --manual-file data/manual_heights.xlsx --labels-file data/conditions.xlsx --height-output outputs/ablation_height.xlsx
```

在支持 OpenCV 图形窗口的环境中，`--show` 可查看五组二值图与拟合液位线。
