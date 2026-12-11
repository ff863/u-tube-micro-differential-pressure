import argparse
from pathlib import Path

import cv2
import numpy as np


SATURATION_THRESHOLD = 120
GAUSSIAN_KERNEL = (7, 7)
SCALE_MM_PER_PIXEL = 0.1865
LIQUID_DENSITY_KG_M3 = 1000.0
GRAVITY_M_S2 = 9.81


def locate_liquid_roi(image, sat_thresh=SATURATION_THRESHOLD, min_area=300, padding=20, crop_top=120):
    h, w = image.shape[:2]
    if h <= crop_top:
        raise ValueError("图像高度不足，无法裁剪液柱 ROI")

    # 提取饱和度通道并二值化
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    s_channel = hsv[:, :, 1]
    mask = np.where(s_channel >= sat_thresh, 255, 0).astype(np.uint8)

    # 查找并筛选轮廓
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_contours = [c for c in contours if cv2.contourArea(c) > min_area]

    if len(valid_contours) < 2:
        raise ValueError(f"仅找到{len(valid_contours)}个有效轮廓，需要至少2个")

    # 按x坐标排序
    valid_contours.sort(key=lambda c: cv2.boundingRect(c)[0])

    def extract_roi(contour, x_shift=0):
        """提取带padding的ROI"""
        x, y, roi_w, roi_h = cv2.boundingRect(contour)
        x1 = max(0, x - padding + x_shift)
        x2 = min(w, x1 + roi_w + 2 * padding + 25)
        roi = image[crop_top:h, x1:x2].copy()

        return roi, x1, x2 - x1

    # 提取最左和最右轮廓的ROI
    left_roi, left_x, left_w = extract_roi(valid_contours[0])
    right_roi, right_x, right_w = extract_roi(valid_contours[-1],x_shift=-15)


    # 绘制标注
    result_img = image.copy()
    cv2.rectangle(result_img, (left_x, crop_top), (left_x + left_w, h), (0, 255, 0), 1)
    cv2.rectangle(result_img, (right_x, crop_top), (right_x + right_w, h), (255, 0, 0), 1)

    return left_roi, right_roi, result_img


# def brightness_equalization(roi, sigma_scale=0.005, eps=1e-6,kernel_size=5, apply_morphology=True,kurtosis_thresh=2.5):
#
#     # ── 1. SSR 估计光照分量 L ─────────────────────────────────────────────────
#     hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
#     v = hsv[:, :, 2].astype(np.float32)
#
#     h = v.shape[0]
#     sigma = sigma_scale * h
#     ksize = int(6 * sigma) | 1
#
#     L = cv2.GaussianBlur(v, (ksize, ksize), sigma)   # 光照估计图
#
#     # ── 2. 梯度峰度判断 ───────────────────────────────────────────────────────
#     grad_x = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
#     grad_y = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
#     grad_mag = np.sqrt(grad_x**2 + grad_y**2).ravel()
#
#     # fisher=True → 超额峰度，正态分布=0；镜面高斯斑会使峰度偏低
#     kurt = scipy_kurtosis(grad_mag, fisher=True, bias=False)
#
#     use_compensation = (kurt < kurtosis_thresh)   # True→补偿，False→跳过
#
#     # ── 3. 按判断结果选择工作图像 ──────────────────────────────────────────────
#     if use_compensation:
#         # 正常光照不均：做亮度补偿，通道比例不变
#         L_mean = L.mean()
#         gain = L_mean / (L + eps)                          # (H, W)
#         bgr = roi.astype(np.float32)
#         compensated = np.clip(bgr * gain[:, :, np.newaxis], 0, 255).astype(np.uint8)
#         work_img = compensated
#     else:
#         # 镜面反射场景：L 估计失真，跳过补偿直接用原图
#         work_img = roi
#
#     # ── 4. ExR 特征 + Otsu ────────────────────────────────────────────────────
#     b, g, r = cv2.split(work_img.astype(np.float32))
#     exr_feature = 2 * r - g - b
#     exr_norm = cv2.normalize(exr_feature, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
#
#     _, mask_raw = cv2.threshold(exr_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
#     # 接在 mask_raw 之后，按需保留
#     binary_mask = mask_raw.copy()
#     if apply_morphology:
#         k_h_w = (kernel_size * 5) | 1
#         kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (k_h_w, 1))
#         k_v_h = (kernel_size * 4) | 1
#         kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, k_v_h))
#         binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel_v)
#         binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel_h)
#
#     contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#     refined_mask = np.zeros_like(binary_mask)
#     if contours:
#         largest_contour = max(contours, key=cv2.contourArea)
#         if cv2.contourArea(largest_contour) > 50:
#             cv2.drawContours(refined_mask, [largest_contour], -1, 255, thickness=cv2.FILLED)
#         binary_mask = refined_mask
#
#     return binary_mask
def brightness_equalization(roi, sigma_scale=0.005, eps=1e-6,kernel_size=5,apply_morphology=True):
    # 提取亮度通道
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    v_original = hsv[:, :, 2].astype(np.float32)

    # 估计光照背景
    h = v_original.shape[0]
    sigma = sigma_scale * h
    ksize = GAUSSIAN_KERNEL[0]  # 确保为奇数
    illumination = cv2.GaussianBlur(v_original, (ksize, ksize), sigma)

    # 计算反射分量并保持平均亮度
    L_mean = illumination.mean()
    reflectance = v_original / (illumination + eps) * L_mean

    # 归一化到[0, 255]
    r_min, r_max = reflectance.min(), reflectance.max()
    v_equalized = ((reflectance - r_min) / (r_max - r_min + eps) * 255).astype(np.uint8)

    # 重构图像
    hsv[:, :, 2] = v_equalized
    equalized = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    b, g, r = cv2.split(equalized.astype(np.float32))
    exr_feature = 2 * r - g - b
    exr_norm = cv2.normalize(exr_feature, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    # Otsu 初步分割
    _, mask_raw = cv2.threshold(exr_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 第四步：形态学与连通域优化

    binary_mask = mask_raw
    if apply_morphology:
        # 1. 强制核大小为奇数，防止中心偏移导致的 1 像素位移
        # 水平核：用于填补水平裂缝
        k_h_w = (kernel_size * 5) | 1  # 保证奇数
        kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (k_h_w, 1))
        # 竖直核：用于连接竖直断裂
        k_v_h = (kernel_size * 4) | 1  # 保证奇数
        kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, k_v_h))
        # 2. 执行闭运算 (先膨胀后腐蚀，填补空洞，不削减高度)
        # 建议先竖直后水平，或者反之，差别不大。
        # 如果反光断裂主要是竖直方向的，先做竖直闭运算更重要。
        binary_mask = cv2.morphologyEx(mask_raw, cv2.MORPH_CLOSE, kernel_v)
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel_h)
    # 4. 使用连通域筛选代替开运算进行去噪 (无损去噪)
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    refined_mask = np.zeros_like(binary_mask)
    if contours:
        # 找到面积最大的轮廓 (假设液柱是最大的红色物体)
        largest_contour = max(contours, key=cv2.contourArea)

        # 增加一个面积阈值，防止只有噪点时误判
        if cv2.contourArea(largest_contour) > 50:
            cv2.drawContours(refined_mask, [largest_contour], -1, 255, thickness=cv2.FILLED)

        binary_mask = refined_mask
    # return roi,equalized,exr_norm,mask_raw,binary_mask
    return binary_mask

def process_and_display(left_roi, right_roi):
    """处理左右ROI"""
    # left_eq, _, _, _ = brightness_equalization(left_roi)
    # right_eq, _, _, _ = brightness_equalization(right_roi)

    left_eq = brightness_equalization(left_roi)
    right_eq = brightness_equalization(right_roi)
    return left_eq, right_eq

def process_pic(img):

    # 读取并定位ROI
    # original_image = cv2.imread(file_path)
    left_roi, right_roi, annotated = locate_liquid_roi(img)
    # cv2.imshow("!1", left_roi)
    # cv2.imshow("!2", right_roi)
    # cv2.imshow("!3", left_eq)
    # cv2.imshow("4",right_eq)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()

    # 亮度均衡
    left_eq, right_eq = process_and_display(left_roi, right_roi)

    return left_eq, right_eq

def horizontal_concatenate_images(*images, target_height=None, bg_color=(255, 255, 255)):

    # 检查是否有输入图像
    if len(images) == 0:
        raise ValueError("必须输入至少一张图像进行拼接")

    # 内部函数：读取/标准化图像
    def _process_single_image(img_input):
        # 1. 读取图像
        if isinstance(img_input, str):
            img = cv2.imread(img_input)
            if img is None:
                raise ValueError(f"无法读取图像：{img_input}")
        elif isinstance(img_input, np.ndarray):
            img = img_input.copy()
        else:
            raise TypeError(f"不支持的图像类型：{type(img_input)}，仅支持路径str或numpy数组")

        # 2. 统一通道数（转为3通道BGR）
        if len(img.shape) == 2:  # 灰度图转彩色
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif len(img.shape) == 3 and img.shape[2] == 1:  # 单通道转3通道
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif len(img.shape) == 3 and img.shape[2] == 4:  # RGBA转BGR
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)

        return img

    # 步骤1：处理所有输入图像（读取+统一通道）
    processed_imgs = []
    heights = []
    widths = []

    for img in images:
        processed_img = _process_single_image(img)
        processed_imgs.append(processed_img)
        h, w = processed_img.shape[:2]
        heights.append(h)
        widths.append(w)

    # 步骤2：确定统一高度
    if target_height is None:
        target_height = max(heights)  # 自动取最大高度

    # 步骤3：调整所有图像到统一高度（保持宽高比）
    resized_imgs = []
    for img in processed_imgs:
        h, w = img.shape[:2]
        # 计算缩放比例
        scale = target_height / h
        new_width = int(w * scale)
        # 缩放图像
        resized_img = cv2.resize(img, (new_width, target_height), interpolation=cv2.INTER_AREA)
        resized_imgs.append(resized_img)

    # 步骤4：水平拼接所有图像
    concatenated_img = np.hstack(resized_imgs)

    return concatenated_img

def liquid_level_calculate(image):
        # 步骤1：处理图像，转换为二值矩阵（液位区域为1，背景为0）
        if len(image.shape) == 3:
            image = image[:, :, 0]  # 取单通道
        # 反转二值化：原255（白）转0（背景），原0（黑）转1（液位）
        matrix = np.where(image == 255, 1, 0)
        height, width = matrix.shape

        # 步骤2：竖向检索每列第一个1的位置，构建液位曲线数据
        liquid_points = []
        for x in range(width):  # 遍历每一列
            # 找到当前列中第一个值为1的行索引（液位边缘）
            y_indices = np.where(matrix[:, x] == 1)[0]
            if len(y_indices) > 0:
                # 取第一个出现的1的行索引（最上方的液位边缘）
                liquid_points.append((x, y_indices[0]))

        if not liquid_points:
            return -1  # 未检测到液位

        # 提取x和y坐标（x为列索引，y为液位行索引）
        # x_coords = np.array([p[0] for p in liquid_points], dtype=np.float64)
        y_coords = np.array([p[1] for p in liquid_points], dtype=np.float64)

        # 步骤3：用最小一乘法拟合水平线（y = c），使绝对距离之和最小
        end=round(float(np.median(y_coords)), 6)
        return end


        # if result.success:
        #     # 拟合直线的y值即为液位坐标
        #     return end
        # else:
        #     return None   # 拟合失败


#
# def liquid_level_calculate(image):
#     # 步骤1：转为二值矩阵
#     if len(image.shape) == 3:
#         image = image[:, :, 0]
#     binary = (image> 128).astype(np.float32)  # 液柱=1
#
#     # 步骤2：行投影（每行的液柱像素数）
#     row_projection = np.sum(binary, axis=1)
#
#
#     # 步骤3：只关注有效液柱区域（投影值超过宽度20%的行）
#     width = binary.shape[1]
#     valid_threshold = width * 0.2
#     valid_rows = np.where(row_projection > valid_threshold)[0]
#
#     if len(valid_rows) == 0:
#         return -1
#
#     liquid_top = valid_rows[0]  # 液面大致位置（整像素）
#
#     # 步骤4：亚像素精度细化
#     # 在液面上下各取若干行，对投影曲线做梯度
#     window = 5
#     start = max(0, liquid_top - window)
#     end   = min(len(row_projection), liquid_top + window)
#     local_proj = row_projection[start:end]
#
#     # 计算梯度
#     gradient = np.gradient(local_proj)
#
#     # 梯度最大值位置 = 液面精确位置
#     peak_offset = np.argmax(gradient)
#
#     # 如果输出类似：
#     # [0, 0, 2, 3, 5, 8, 20, 45, 60, 60, 60...]
#     # 说明液面顶部确实有少量像素被阈值过滤掉了
#     # 亚像素：用抛物线插值细化峰值位置
#     if 0 < peak_offset < len(gradient) - 1:
#         y0 = gradient[peak_offset - 1]
#         y1 = gradient[peak_offset]
#         y2 = gradient[peak_offset + 1]
#         # 抛物线顶点公式
#         subpixel_offset = 0.5 * (y0 - y2) / (y0 - 2*y1 + y2 + 1e-6)
#         liquid_y = start + peak_offset + subpixel_offset
#     else:
#         liquid_y = start + peak_offset
#
#     return round(liquid_y, 4)

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    # file_path = r"C:\Users\15325\Py            charmProjects\1108\roi test img\total step\full_step_spilt\IMG_0986_right_mask_img.jpg"

    for img_path in sorted(args.input_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
            continue
        # 读取图像
        # print(img_path)
        img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        name = img_path.stem
        if img is None:
            print(f"{name}：图像读取失败")
            continue
        try:
            left_img, right_img, _ = locate_liquid_roi(img)
        except ValueError as error:
            print(f"{name}：{error}")
            continue

        if args.output_dir is not None:
            left_save_path = args.output_dir / f"{name}1.jpg"
            right_save_path = args.output_dir / f"{name}2.jpg"
            for path, roi in ((left_save_path, left_img), (right_save_path, right_img)):
                success, image_data = cv2.imencode(".jpg", roi)
                if not success:
                    raise OSError(f"无法编码 ROI：{path}")
                image_data.tofile(path)
        # print(f"saved {left_save_path}")

        left_mask, right_mask = process_and_display(left_img, right_img)
        left_row = liquid_level_calculate(left_mask)
        right_row = liquid_level_calculate(right_mask)
        if left_row < 0 or right_row < 0:
            print(f"{name}：至少一侧液位缺测")
            continue
        height_diff_mm = (left_row - right_row) * SCALE_MM_PER_PIXEL
        pressure_diff_pa = LIQUID_DENSITY_KG_M3 * GRAVITY_M_S2 * height_diff_mm * 1e-3
        print(f"{name}：液位高度差 {height_diff_mm:.6f} mm，压差 {pressure_diff_pa:.6f} Pa")


        # left_eq,right_eq=process_pic(img)
        #
        # pixel_diff=liquid_level_calculate(left_eq)-liquid_level_calculate(right_eq)
        # a=int(liquid_level_calculate(left_eq)+120)
        # b=int(liquid_level_calculate(right_eq)+120)
        # height_diff = round(pixel_diff * 0.18648018648, 6)
        # print(f"{name}_height_diff:{height_diff}mm")
        # height,width,_=img.shape
        # d=width//2
        # cv2.line(img,(0,a),(d,a),(0,0,255),1)
        # cv2.line(img,(d,b),(width,b),(255,0,255),1)
        # cv2.putText(img,f"{height_diff}mm",(100,100),cv2.FONT_HERSHEY_COMPLEX,1,(0,0,255),1,cv2.LINE_AA)
        # cv2.imshow("1",img)
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()
        # output_path=os.path.join(OUTPUT_DIR, f"{name}_output.jpg")
        # print(output_path)
        # cv2.imwrite(output_path,img)
