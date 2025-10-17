import os
import glob
import cv2
import numpy as np
import pytesseract

# Thiết lập đường dẫn cho Tesseract (nếu cần). Hãy chỉnh lại nếu Tesseract ở đường dẫn khác.
pytesseract.pytesseract.tesseract_cmd = r'E:\\CodeEngine\\tesseract\\tesseract.exe'


def detect_yellow_and_symbols(image_path: str, out_dir: str, save_debug: bool = True, keep_rois_norm=None):
    """
    - Phát hiện các vùng màu vàng ("chấm vàng") bằng HSV mask và lưu kết quả.
    - Nhận diện ký hiệu/chữ y tế bằng Tesseract (OCR) và lưu ảnh annotate + file .txt nội dung OCR.
    - Giữ nguyên các vùng ROI không xoá (keep_rois_norm): danh sách toạ độ chuẩn hoá [x0, y0, x1, y1] theo tỉ lệ 0..1
    """
    img = cv2.imread(image_path)
    if img is None:
        return

    base = os.path.splitext(os.path.basename(image_path))[0]

    # 1) Phát hiện vùng vàng
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # Ngưỡng màu vàng mở rộng để bắt trọn các chấm vàng nhạt/đậm gần panel
    lower_yellow1 = np.array([18, 60, 70])
    upper_yellow1 = np.array([45, 255, 255])
    lower_yellow2 = np.array([10, 100, 80])  # bắt thêm tông vàng-cam
    upper_yellow2 = np.array([25, 255, 255])
    mask1 = cv2.inRange(hsv, lower_yellow1, upper_yellow1)
    mask2 = cv2.inRange(hsv, lower_yellow2, upper_yellow2)
    mask = cv2.bitwise_or(mask1, mask2)

    # Làm sạch mask: mở -> đóng -> giãn nhẹ để nối chuỗi chấm
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel, iterations=3)

    # 2) Xoá các chấm vàng bằng cách làm mờ các vùng vàng
    img_no_yellow = img.copy()
    img_no_yellow[mask > 0] = (0, 0, 0)  # Xoá vùng vàng bằng cách đổi màu các pixel vàng thành đen

    # 3) Tạo ảnh highlight vùng vàng
    yellow_highlight = cv2.bitwise_and(img, img, mask=mask)

    # Vẽ bbox quanh các cụm vàng để tiện xem
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    annotated = img.copy()
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 10:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 255), 2)

    H, W = img.shape[:2]

    # 1b) Tự động phát hiện vùng ô chữ vàng phía dưới (thường ở trái hoặc phải) để giữ lại
    auto_keep = []
    yellow_rect = None
    try:
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        best_area = 0
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            area = w * h
            cy = y + h / 2.0
            # ưu tiên cụm lớn, nằm ở nửa dưới ảnh
            if area > best_area and cy > H * 0.55:
                best_area = area
                best = (x, y, w, h)
        if best and best_area > (H * W * 0.01):  # tối thiểu 1% diện tích ảnh
            x, y, w, h = best
            padx = int(0.008 * W)  # padding nhỏ, bám sát chữ vàng
            pady_top = int(0.015 * H)
            pady_bot = int(0.008 * H)
            x0 = max(0, x - padx)
            y0 = max(0, y - pady_top)   # nới nhiều về phía trên để không cắt hàng đầu
            x1 = min(W, x + w + padx)
            y1 = min(H, y + h + pady_bot)
            yellow_rect = (x0, y0, x1, y1)
            auto_keep.append((x0 / W, y0 / H, x1 / W, y1 / H))
    except Exception:
        pass

    # 1c) Tự động phát hiện panel xám đồng nhất ở góc dưới bên phải để giữ lại
    panel_rect = None
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (7, 7), 0)
        # Ước lượng độ biến thiên cục bộ (low-variance = vùng đồng nhất)
        mean = cv2.boxFilter(blur, ddepth=cv2.CV_32F, ksize=(31, 31))
        sqmean = cv2.boxFilter((blur.astype(np.float32) ** 2), ddepth=cv2.CV_32F, ksize=(31, 31))
        var = cv2.absdiff(sqmean, mean * mean)
        var_norm = cv2.normalize(var, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        # Ngưỡng vùng ít chi tiết
        lowtex = (var_norm < 15).astype(np.uint8) * 255
        # Ưu tiên phần tư dưới-phải
        mask_q = np.zeros_like(lowtex)
        mask_q[int(H*0.55):, int(W*0.55):] = 255
        lowtex_br = cv2.bitwise_and(lowtex, mask_q)
        lowtex_br = cv2.morphologyEx(lowtex_br, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8), iterations=2)
        cnts2, _ = cv2.findContours(lowtex_br, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best2 = None
        best2_area = 0
        for c in cnts2:
            x, y, w, h = cv2.boundingRect(c)
            area = w * h
            # panel thường gần cạnh phải-dưới và theo dạng chữ nhật lớn
            if area > best2_area and x > W*0.6 and y > H*0.55 and w*h > (H*W*0.03):
                best2_area = area
                best2 = (x, y, w, h)
        if best2 is not None:
            x, y, w, h = best2
            padx = int(0.015 * W)
            pady = int(0.015 * H)
            x0 = max(0, x - padx)
            y0 = max(0, y - pady)
            x1 = min(W, x + w + padx)
            y1 = min(H, y + h + pady)
            panel_rect = (x0, y0, x1, y1)
            auto_keep.append((x0 / W, y0 / H, x1 / W, y1 / H))
    except Exception:
        pass

    # 1d) Hợp nhất khung panel xám với khung chữ vàng để ô giữ vừa khít panel + chữ
    if yellow_rect is not None and panel_rect is not None:
        x0 = min(yellow_rect[0], panel_rect[0])
        y0 = min(yellow_rect[1], panel_rect[1])
        x1 = max(yellow_rect[2], panel_rect[2])
        y1 = max(yellow_rect[3], panel_rect[3])
        padw = int(0.008 * W)
        padh = int(0.008 * H)
        x0 = max(0, x0 - padw)
        y0 = max(0, y0 - padh)
        x1 = min(W, x1 + padw)
        y1 = min(H, y1 + padh)
        auto_keep = [(x0 / W, y0 / H, x1 / W, y1 / H)]

    # 4) OCR ký hiệu/chữ y tế (trên ảnh đã xóa vùng vàng)
    custom_config = r'--oem 3 --psm 6'
    ocr_text = pytesseract.image_to_string(img_no_yellow, config=custom_config)

    # Nếu muốn bbox chữ, dùng image_to_data
    data = pytesseract.image_to_data(img_no_yellow, config=custom_config, output_type=pytesseract.Output.DICT)
    for i in range(len(data['text'])):
        txt = data['text'][i] if data['text'][i] is not None else ''
        # conf có thể là str hoặc int/float tùy phiên bản; ép về float an toàn
        try:
            conf = float(data['conf'][i])
        except Exception:
            conf = -1.0
        if txt.strip() and conf > 60:
            x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 200, 0), 2)
            cv2.putText(annotated, txt[:20], (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1)

    # Lưu kết quả
    os.makedirs(out_dir, exist_ok=True)

    cv2.imwrite(os.path.join(out_dir, f'{base}_yellow_mask.png'), mask)
    cv2.imwrite(os.path.join(out_dir, f'{base}_yellow_highlight.png'), yellow_highlight)
    cv2.imwrite(os.path.join(out_dir, f'{base}_annotated.png'), annotated)
    # Tạo REMOVE MASK tổng hợp: màu vàng + pixel nhiều màu (không xám) + bbox OCR, rồi INPAINT để xoá
    # 1) Pixel không xám (annotation thường có màu rực): dùng kênh S HSV + chênh lệch kênh RGB
    hsv2 = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s = hsv2[:, :, 1]
    high_sat = (s > 60).astype(np.uint8) * 255
    b, g, r = cv2.split(img)
    not_gray = ((cv2.absdiff(r, g) > 15) | (cv2.absdiff(r, b) > 15) | (cv2.absdiff(g, b) > 15)).astype(np.uint8) * 255

    # 2) Gộp mask vàng + mask màu đậm
    remove_mask = cv2.bitwise_or(mask, high_sat)
    remove_mask = cv2.bitwise_or(remove_mask, not_gray)

    # 3) Gộp thêm bbox chữ từ OCR
    for i in range(len(data['text'])):
        txt = data['text'][i] if data['text'][i] is not None else ''
        try:
            conf = float(data['conf'][i])
        except Exception:
            conf = -1.0
        if txt.strip() and conf > 60:
            x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
            pad = 2
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(img.shape[1] - 1, x + w + pad), min(img.shape[0] - 1, y + h + pad)
            cv2.rectangle(remove_mask, (x0, y0), (x1, y1), 255, thickness=-1)
    # 3b) Giữ nguyên các ROI người dùng/auto muốn giữ lại (không xoá)
    keep_full = []
    if keep_rois_norm:
        keep_full.extend(keep_rois_norm)
    if len(auto_keep) > 0:
        keep_full.extend(auto_keep)
    if keep_full:
        H, W = remove_mask.shape[:2]
        for (nx0, ny0, nx1, ny1) in keep_full:
            x0 = max(0, min(W - 1, int(nx0 * W)))
            y0 = max(0, min(H - 1, int(ny0 * H)))
            x1 = max(0, min(W, int(nx1 * W)))
            y1 = max(0, min(H, int(ny1 * H)))
            if x1 > x0 and y1 > y0:
                remove_mask[y0:y1, x0:x1] = 0


    # 4) Làm mượt và inpaint
    kernel = np.ones((3, 3), np.uint8)
    remove_mask = cv2.morphologyEx(remove_mask, cv2.MORPH_DILATE, kernel, iterations=1)
    # 4b) Xoá mask trong các ROI giữ lại lần nữa (sau khi giãn nở) để đảm bảo không bị dính lại do dilation
    if keep_full:
        H, W = remove_mask.shape[:2]
        for (nx0, ny0, nx1, ny1) in keep_full:
            x0 = max(0, min(W - 1, int(nx0 * W)))
            y0 = max(0, min(H - 1, int(ny0 * H)))
            x1 = max(0, min(W, int(nx1 * W)))
            y1 = max(0, min(H, int(ny1 * H)))
            if x1 > x0 and y1 > y0:
                remove_mask[y0:y1, x0:x1] = 0

    # 4c) Quét dải sát bên trái panel để xoá hẳn các chấm vàng còn sót kế bảng
    #     Chỉ xoá các pixel có độ bão hoà/không xám nhằm tránh ảnh hưởng mô siêu âm
    if keep_full:
        # ưu tiên ROI panel ở góc phải-dưới (lớn nhất)
        px0 = py0 = px1 = py1 = None
        best_area = 0
        Hk, Wk = remove_mask.shape[:2]
        for (nx0, ny0, nx1, ny1) in keep_full:
            x0 = max(0, min(Wk - 1, int(nx0 * Wk)))
            y0 = max(0, min(Hk - 1, int(ny0 * Hk)))
            x1 = max(0, min(Wk, int(nx1 * Wk)))
            y1 = max(0, min(Hk, int(ny1 * Hk)))
            area = max(0, x1 - x0) * max(0, y1 - y0)
            if x0 > Wk*0.6 and y0 > Hk*0.5 and area > best_area:
                best_area = area
                px0, py0, px1, py1 = x0, y0, x1, y1
        if best_area > 0:
            band_w = max(6, int(0.025 * Wk))  # băng xoá ~2.5% chiều ngang ảnh
            bx0 = max(0, px0 - band_w)
            bx1 = px0
            by0 = max(0, py0 - int(0.02 * Hk))
            by1 = min(Hk, py1 + int(0.02 * Hk))
            if bx1 > bx0 and by1 > by0:
                # Chỉ đánh dấu xoá tại nơi có màu rực hoặc bão hoà cao (tránh mô xám)
                hsv3 = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
                s3 = hsv3[:, :, 1]
                b3, g3, r3 = cv2.split(img)
                not_gray3 = ((cv2.absdiff(r3, g3) > 15) | (cv2.absdiff(r3, b3) > 15) | (cv2.absdiff(g3, b3) > 15)).astype(np.uint8) * 255
                cand = ((s3 > 45).astype(np.uint8) * 255)
                cand = cv2.bitwise_or(cand, not_gray3)
                sub = cand[by0:by1, bx0:bx1]
                remove_mask[by0:by1, bx0:bx1] = cv2.bitwise_or(remove_mask[by0:by1, bx0:bx1], sub)

    # 3c) Loại bỏ mask ở viền ngoài để tránh inpaint gây mờ/gợn ở bốn góc
    border_margin = 0.02  # 2% mỗi cạnh; tăng lên 0.03-0.05 nếu vẫn thấy mờ ở viền
    if border_margin > 0:
        H, W = remove_mask.shape[:2]
        mY = max(1, int(border_margin * H))
        mX = max(1, int(border_margin * W))
        remove_mask[:mY, :] = 0
        remove_mask[-mY:, :] = 0
        remove_mask[:, :mX] = 0
        remove_mask[:, -mX:] = 0

    cleaned = cv2.inpaint(img, remove_mask, 4, cv2.INPAINT_TELEA)

    # Lưu thêm mask xoá và ảnh sạch
    cv2.imwrite(os.path.join(out_dir, f'{base}_remove_mask.png'), remove_mask)
    cv2.imwrite(os.path.join(out_dir, f'{base}_clean.png'), cleaned)

    cv2.imwrite(os.path.join(out_dir, f'{base}_no_yellow.png'), img_no_yellow)

    with open(os.path.join(out_dir, f'{base}_ocr.txt'), 'w', encoding='utf-8') as f:
        f.write(ocr_text)


def run_on_folder(in_dir: str = 'out_png', out_dir: str = 'out_detect'):
    os.makedirs(out_dir, exist_ok=True)
    images = glob.glob(os.path.join(in_dir, '*.png'))

    # ROI giữ nguyên mặc định (chuẩn hoá theo tỉ lệ 0..1)
    # 1) Ô chữ vàng góc dưới bên phải
    # 2) Cụm thông số góc phải bên trên
    keep_rois = [
        (0.78, 0.62, 0.995, 0.985),  # bottom-right panel: thu nhỏ nhẹ để giải phóng góc trái-trên của bảng
        (0.75, 0.02, 0.98, 0.34),    # top-right parameters (giữ nguyên)
    ]

    for img_path in images:
        detect_yellow_and_symbols(img_path, out_dir, keep_rois_norm=keep_rois)


if __name__ == '__main__':
    # Mặc định quét thư mục out_png và lưu ra out_detect
    run_on_folder('out_png', 'out_detect')
