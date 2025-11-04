import os
import cv2
import json
import numpy as np
import mediapipe as mp
import tensorflow as tf
import torch
from ultralytics import YOLO
from tensorflow.keras.preprocessing.image import img_to_array

from deepface import DeepFace

# ---- Quiet mode ----
QUIET = True  # <- để True là im lặng; chuyển False nếu muốn bật log lại
def qprint(*args, **kwargs):
    if not QUIET:
        print(*args, **kwargs)

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_DIR = os.path.join(HERE, "models")        # chạy local sẽ dùng ./models
MODEL_DIR = os.getenv("MODEL_DIR", DEFAULT_MODEL_DIR) 
def MPATH(*parts):
    return os.path.join(MODEL_DIR, *parts)

def _require(path, label):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"[{label}] not found: {path}")
    return path
DETECTOR_BACKEND = "mtcnn"
MODEL_NAME = "Facenet512"
METRIC = "cosine"

# Load mô hình helmet
helmet_model = YOLO(_require(MPATH("helmetYolos.pt"), "helmet"))
# Load mô hình shoe (mới)
shoe_model = YOLO(_require(MPATH("modelShoe.pt"), "shoe"))
# ==== ⚙️ CONFIG ====
OUTPUT_FOLDER = "check"
RESIZED_SHAPE = (512, 1024)
# Thresholds
THRESH_HELMET_CONF = 0.75
THRESH_SMILE_CONF = 0.3
THRESH_NAMETAG_RATIO = 0.02
THRESH_NAMETAG_AREA = 1500
# NORMAL RANGE to find skin
HSV_SKIN_LOOSE = (np.array([4, 30, 60], dtype=np.uint8), np.array([18, 255, 255], dtype=np.uint8))
YCRCB_SKIN = (np.array([0, 133, 77], dtype=np.uint8), np.array([255, 173, 127], dtype=np.uint8))
HSV_SKIN_TIGHT = (np.array([4, 57, 60], dtype=np.uint8), np.array([18, 200, 255], dtype=np.uint8))

MIN_SKIN_AREA_GLOVE_FULL = 0.005
MIN_SKIN_AREA_GLOVE_TIP = 0.001

DRAW_THICK = 2
TEXT_SCALE = 0.45   # tăng/giảm cỡ chữ overlay (mặc định bạn đang dùng ~0.45–0.9)
TEXT_THICK = 3     # độ dày nét chữ
# ==== CAM (orange) detection (nhạt hơn + ROI cao hơn) ====
# H nới rộng (2→38), S/V hạ thấp để ăn cam nhạt/thiếu sáng
HSV_ORANGE_LOW  = (2, 8, 25)
HSV_ORANGE_HIGH = (38, 255, 255)

# Tỉ lệ ROI (trên ảnh 'shirt' đã resize trong evaluate_shirt_color_hsv_direct)
# Mở cao: lấy từ 20% đến 70% chiều cao ảnh (trước 0.28→0.52)
CAM_ROI_TOP_FRAC    = 0.24
CAM_ROI_BOTTOM_FRAC = 0.60
CAM_ROI_SHIFT_DOWN_PX = 8  # đẩy xuống nhẹ để tránh cổ/da


# ==== Ngưỡng riêng cho nhãn 'shoe' (lọc theo confidence) ====
THRESH_SHOE_CONF = 0.45      # ví dụ 0.45; chỉnh theo dataset của bạn
# ==== SHIRT-BLUE (dải ngay dưới CAM) ====
# Rộng hơn và hạ ngưỡng S/V để ăn được xanh đậm/thiếu sáng
SHIRT_BLUE_LOW  = (88, 15, 8)      # H rộng xuống ~88, S>=15, V>=8 (rất tối vẫn ăn)
SHIRT_BLUE_HIGH = (145, 255, 255)  # H mở lên ~145 để bao trùm xanh-lam

# Nới lỏng yêu cầu diện tích cụm xanh trong dải
SHIRT_BLUE_MIN_AREA_RATIO = 0.007  # trước 0.010
SHIRT_BLUE_MIN_PIXELS     = 200    # trước 300

# Morphology nhẹ để nối vùng xanh tối (hơi rời rạc)
SHIRT_BLUE_MORPH_K     = 3
SHIRT_BLUE_MORPH_ITERS = 2
# ==== Nametag detector (YOLO) ====
# Gợi ý: đặt env NAMETAG_MODEL hoặc sửa path dưới đây tới best.pt của bạn
NAMETAG_MODEL_PATH = os.getenv("NAMETAG_MODEL", MPATH("nametag.pt"))
NAMETAG_CLASS_NAME = os.getenv("NAMETAG_CLASS", "nametag").lower()  # tên lớp trong model
NAMETAG_DET_CONF = float(os.getenv("NAMETAG_DET_CONF", "0.60"))     # yêu cầu ≥ 60%

# === FaceID: chuẩn hoá kích thước đầu vào cho Facenet512 ===
FACE_TGT_SIZE = (160, 160)  # Facenet512 expectation

try:
    nametag_model = YOLO(NAMETAG_MODEL_PATH)
    qprint(f"[Nametag] Loaded model: {NAMETAG_MODEL_PATH}")
except Exception as e:
    nametag_model = None
    qprint(f"[Nametag] WARNING: can't load model at {NAMETAG_MODEL_PATH}: {e}")

def _clean_mask(mask, k=3, iters=1):
    kernel = np.ones((k, k), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=iters)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=iters)
    return mask
def make_skin_mask_hsv_ycrcb(bgr_img):
    """Tạo mask da bằng cách giao giữa HSV và YCrCb, kèm lọc nhiễu."""
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    ycc = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2YCrCb)
    hsv_mask = cv2.inRange(hsv, *HSV_SKIN_LOOSE)
    ycc_mask = cv2.inRange(ycc, *YCRCB_SKIN)
    mask = cv2.bitwise_and(hsv_mask, ycc_mask)
    mask = _clean_mask(mask, k=3, iters=1)
    return mask, hsv
def median_hsv_on_mask(hsv_img, mask):
    """Tính median (H,S,V) trên các pixel mask>0. Trả về None nếu không có điểm."""
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    sel = hsv_img[ys, xs, :]
    med = np.median(sel, axis=0)
    return np.array(med, dtype=np.uint8)
def hsv_in_range(hsv_color, rng):
    lo, hi = rng
    return bool(np.all(hsv_color >= lo) and np.all(hsv_color <= hi))

# === MediaPipe Hands ===
mp_holistic = mp.solutions.holistic.Holistic(
    static_image_mode=True,
    model_complexity=2,
    enable_segmentation=False,
    refine_face_landmarks=False,
    min_detection_confidence=0.5
)
def build_hand_mask(image, dilate_px=6):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    res = mp_holistic.process(rgb)
    h, w = image.shape[:2]
    hand_mask = np.zeros((h, w), np.uint8)
    hand_hulls = []
    for hand_landmarks in [res.left_hand_landmarks, res.right_hand_landmarks]:
        if hand_landmarks:
            pts = np.array([(int(p.x * w), int(p.y * h)) for p in hand_landmarks.landmark], dtype=np.int32)
            if len(pts) >= 3:
                hull = cv2.convexHull(pts)
                cv2.fillConvexPoly(hand_mask, hull, 255)
                hand_hulls.append(hull)
    if dilate_px and dilate_px > 0:
        k = np.ones((dilate_px, dilate_px), np.uint8)
        hand_mask = cv2.dilate(hand_mask, k, 1)
    return hand_mask, hand_hulls
def save_hand_debug(*args, **kwargs):
    # no-op: không tạo folder, không lưu ảnh
    return

def any_overlap_skin_on_hand(test_image_shape, crop_box, local_mask, hand_mask, tip_offset_y=0):
    """
    Đưa mask da (local trong crop) lên hệ toạ độ toàn ảnh rồi AND với hand_mask.
    """
    H, W = test_image_shape[:2]
    x1 = crop_box["x1"]
    y1 = crop_box["y1"] + tip_offset_y
    h_local, w_local = local_mask.shape[:2]
    canvas = np.zeros((H, W), np.uint8)
    x2 = min(W, x1 + w_local)
    y2 = min(H, y1 + h_local)
    cx1 = max(0, x1); cy1 = max(0, y1)
    lx1 = 0 if x1 >= 0 else -x1
    ly1 = 0 if y1 >= 0 else -y1
    lw = max(0, x2 - cx1)
    lh = max(0, y2 - cy1)
    if lw <= 0 or lh <= 0:
        return False
    canvas[cy1:cy1+lh, cx1:cx1+lw] = local_mask[ly1:ly1+lh, lx1:lx1+lw]
    inter = cv2.bitwise_and(canvas, hand_mask)
    return np.count_nonzero(inter) > 0
def hand_mask_local_for_crop(test_image_shape, crop_box, hand_mask, mask_shape, tip_offset_y=0):
    """
    Trả về hand-mask (local) có cùng kích thước với mask da local.
    """
    H, W = test_image_shape[:2]
    x1 = crop_box["x1"]
    y1 = crop_box["y1"] + tip_offset_y
    h_local, w_local = mask_shape[:2]
    canvas = np.zeros((h_local, w_local), dtype=np.uint8)
    gx1 = max(0, x1)
    gy1 = max(0, y1)
    gx2 = min(W, x1 + w_local)
    gy2 = min(H, y1 + h_local)
    if gx2 <= gx1 or gy2 <= gy1:
        return canvas
    lx1 = 0 if x1 >= 0 else -x1
    ly1 = 0 if y1 >= 0 else -y1
    lw = gx2 - gx1
    lh = gy2 - gy1
    canvas[ly1:ly1+lh, lx1:lx1+lw] = hand_mask[gy1:gy1+lh, gx1:gx1+lw]
    return canvas
# Load mô hình phát hiện nụ cười
smile_model  = tf.keras.models.load_model(_require(MPATH("smilemain.h5"), "smile"))



def evaluate_shirt_color_hsv_direct(img, save_path=None, return_viz=True, verbose=True):
    """
    Luôn trả về viz để có thể vẽ ROI vùng xét cam dù không detect ra cam.
    viz có thể gồm:
      - "roi_rect": (x1,y1,x2,y2)  # vùng ngực dùng để tìm cam (trong crop áo)
      - "cam_bbox": (x1,y1,x2,y2)  # bbox cam (nếu có)
      - "blue_band": (x1,y1,x2,y2) # dải ngay dưới cam để xét xanh (nếu có)
      - "blue_bbox": (x1,y1,x2,y2) # bbox cụm xanh lớn nhất (nếu có)
      - "cam_ok", "blue_ok"
      - "debug": dict  # các số liệu thô để in/log
    """
    H0, W0 = img.shape[:2]

    # ==== Resize nội bộ (giữ tỉ lệ) ====
    w_target = 800
    h_target = int(H0 * w_target / W0)
    img_rs = cv2.resize(img, (w_target, h_target))
    hsv = cv2.cvtColor(img_rs, cv2.COLOR_BGR2HSV)

    # ==== Tham số dải cam ====
    lower_orange = np.array(HSV_ORANGE_LOW,  dtype=np.uint8)
    upper_orange = np.array(HSV_ORANGE_HIGH, dtype=np.uint8)

    # ==== Xác định ROI ngực theo tỉ lệ (trên ảnh đã resize) ====
    top    = int(h_target * CAM_ROI_TOP_FRAC)    + CAM_ROI_SHIFT_DOWN_PX
    bottom = int(h_target * CAM_ROI_BOTTOM_FRAC) + CAM_ROI_SHIFT_DOWN_PX
    left   = int(w_target * 0.01)
    right  = int(w_target * 0.99)
    top = max(0, min(top, h_target - 2))
    bottom = max(top + 1, min(bottom, h_target))

    roi = hsv[top:bottom, left:right]
    roi_area = max(1, roi.shape[0] * roi.shape[1])

    # ==== Mask cam trong ROI ====
    kernel = np.ones((5, 5), np.uint8)
    roi_mask = cv2.inRange(roi, lower_orange, upper_orange)
    roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # ==== Biến debug ====
    debug_info = {
        "roi": {"left": int(left), "top": int(top), "right": int(right), "bottom": int(bottom),
                "w": int(right-left), "h": int(bottom-top), "area": int(roi_area)},
        "orange_range": {"low": tuple(int(x) for x in HSV_ORANGE_LOW),
                         "high": tuple(int(x) for x in HSV_ORANGE_HIGH)},
        "blue_range": {"low": tuple(int(x) for x in SHIRT_BLUE_LOW),
                       "high": tuple(int(x) for x in SHIRT_BLUE_HIGH)},
        "cam": {
            "num_contours": int(len(contours)) if contours is not None else 0,
            "area_ratio_thresh": 0.010,
            "aspect_ratio_thresh": 0.10,
            "pixel_ratio_thresh": 0.005
        },
        "blue": {
            "min_area_ratio_thresh": float(SHIRT_BLUE_MIN_AREA_RATIO),
            "min_pixels_thresh": int(SHIRT_BLUE_MIN_PIXELS)
        }
    }

    # ==== Biến mặc định (trong hệ toạ độ ảnh RESIZE) ====
    cam_bbox_abs   = None
    blue_band_abs  = None
    blue_bbox_abs  = None
    cam_match      = False
    bottom_match   = False
    blue_area_max  = 0.0
    blue_area_ratio = 0.0

    # ==== Nếu có contour cam, kiểm định & lấy bbox ====
    if contours:
        largest_cnt = max(contours, key=cv2.contourArea)
        cam_area = cv2.contourArea(largest_cnt)
        x, y, w_box, h_box = cv2.boundingRect(largest_cnt)
        cam_area_ratio   = cam_area / roi_area
        aspect_ratio     = (w_box / h_box) if h_box > 0 else 0.0
        cam_pixel_ratio  = float(np.sum(roi_mask > 0)) / roi_area

        cond_area    = cam_area_ratio >= 0.010   # trước 0.02
        cond_aspect  = aspect_ratio   >= 0.50    # trước 1.0
        cond_density = cam_pixel_ratio>= 0.005   # trước 0.01

        debug_info["cam"].update({
            "bbox": {"x": int(x), "y": int(y), "w": int(w_box), "h": int(h_box)},
            "cam_area": float(cam_area),
            "cam_area_ratio": float(cam_area_ratio),
            "aspect_ratio": float(aspect_ratio),
            "cam_pixel_ratio": float(cam_pixel_ratio),
            "cond_area": bool(cond_area),
            "cond_aspect": bool(cond_aspect),
            "cond_density": bool(cond_density)
        })

        if cond_area and cond_aspect and cond_density:
            cam_match = True
            x_abs = x + left
            y_abs = y + top
            cam_bbox_abs = (x_abs, y_abs, x_abs + w_box, y_abs + h_box)

            # ==== Dải xanh ngay dưới cam ====
            band_h = max(20, int(0.8 * h_box))
            y1b = min(h_target, y_abs + h_box)
            y2b = min(h_target, y1b + band_h)
            blue_band_abs = (x_abs, y1b, x_abs + w_box, y2b)

            # BLUE mask & hình thái
            BLUE_low  = np.array(SHIRT_BLUE_LOW,  dtype=np.uint8)
            BLUE_high = np.array(SHIRT_BLUE_HIGH, dtype=np.uint8)
            blue_band_hsv = hsv[y1b:y2b, x_abs:x_abs + w_box]

            if blue_band_hsv.size > 0:
                blue_mask = cv2.inRange(blue_band_hsv, BLUE_low, BLUE_high)
                if SHIRT_BLUE_MORPH_K and SHIRT_BLUE_MORPH_ITERS:
                    k = np.ones((SHIRT_BLUE_MORPH_K, SHIRT_BLUE_MORPH_K), np.uint8)
                    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_OPEN,  k, iterations=1)
                    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, k, iterations=SHIRT_BLUE_MORPH_ITERS)

                band_hh, band_ww = blue_mask.shape[:2]
                band_area = max(1, band_hh * band_ww)

                cnts_b, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cnts_b:
                    cmax = max(cnts_b, key=cv2.contourArea)
                    blue_area_max = float(cv2.contourArea(cmax))
                    bx, by, bw, bh = cv2.boundingRect(cmax)
                    blue_bbox_abs = (x_abs + bx, y1b + by, x_abs + bx + bw, y1b + by + bh)
                    blue_area_ratio = blue_area_max / band_area

                    # pass theo kích thước cụm
                    bottom_match = (
                        blue_area_max >= SHIRT_BLUE_MIN_PIXELS or
                        blue_area_ratio >= SHIRT_BLUE_MIN_AREA_RATIO
                    )

            debug_info["blue"].update({
                "band": {"x1": int(blue_band_abs[0]) if blue_band_abs else None,
                         "y1": int(blue_band_abs[1]) if blue_band_abs else None,
                         "x2": int(blue_band_abs[2]) if blue_band_abs else None,
                         "y2": int(blue_band_abs[3]) if blue_band_abs else None},
                "blue_area_max": float(blue_area_max),
                "blue_area_ratio": float(blue_area_ratio),
                "bottom_match": bool(bottom_match)
            })
    else:
        debug_info["cam"]["note"] = "no_contours"

    # ==== Kết luận tổng ====
    result = "pass" if (cam_match and bottom_match) else "fail"
    debug_info["final"] = {"cam_ok": bool(cam_match), "blue_ok": bool(bottom_match), "result": result}

    # ==== Map ngược về toạ độ CROP (không resize) ====
    sx = W0 / w_target
    sy = H0 / h_target

    roi_rect_crop = (int(left * sx), int(top * sy), int(right * sx), int(bottom * sy))
    viz = {
        "roi_rect": roi_rect_crop,
        "cam_ok": bool(cam_match),
        "blue_ok": bool(bottom_match),
        "blue_area_max": float(blue_area_max),
        "blue_area_ratio": float(blue_area_ratio),
        "debug": debug_info
    }

    if cam_bbox_abs is not None:
        viz["cam_bbox"] = (
            int(cam_bbox_abs[0] * sx), int(cam_bbox_abs[1] * sy),
            int(cam_bbox_abs[2] * sx), int(cam_bbox_abs[3] * sy)
        )
    if blue_band_abs is not None:
        viz["blue_band"] = (
            int(blue_band_abs[0] * sx), int(blue_band_abs[1] * sy),
            int(blue_band_abs[2] * sx), int(blue_band_abs[3] * sy)
        )
    if blue_bbox_abs is not None:
        viz["blue_bbox"] = (
            int(blue_bbox_abs[0] * sx), int(blue_bbox_abs[1] * sy),
            int(blue_bbox_abs[2] * sx), int(blue_bbox_abs[3] * sy)
        )

    # ==== (tuỳ chọn) Lưu ảnh debug ====
    if save_path:
        debug_img = img_rs.copy()
        # Vẽ ROI vùng xét cam (luôn có)
        cv2.rectangle(debug_img, (left, top), (right, bottom), (128, 128, 128), 1)
        # Vẽ cam bbox nếu có
        if cam_bbox_abs is not None:
            cv2.rectangle(debug_img,
                          (cam_bbox_abs[0], cam_bbox_abs[1]),
                          (cam_bbox_abs[2], cam_bbox_abs[3]),
                          (0, 165, 255), 2)
        # Vẽ dải blue nếu có
        if blue_band_abs is not None:
            cv2.rectangle(debug_img,
                          (blue_band_abs[0], blue_band_abs[1]),
                          (blue_band_abs[2], blue_band_abs[3]),
                          (255, 0, 0), 1)
        # Vẽ bbox cụm xanh lớn nhất nếu có
        if blue_bbox_abs is not None:
            cv2.rectangle(debug_img,
                          (blue_bbox_abs[0], blue_bbox_abs[1]),
                          (blue_bbox_abs[2], blue_bbox_abs[3]),
                          (255, 0, 0), 2)
        cv2.imwrite(save_path, debug_img)

    # ==== IN DEBUG ====
    if verbose:
        qprint("[Shirt] ---- DEBUG ----")
        qprint(f" ROI: {debug_info['roi']}")
        qprint(f" Orange HSV range: {debug_info['orange_range']}")
        qprint(f" Blue  HSV range: {debug_info['blue_range']}")
        qprint(f" Cam contours: {debug_info['cam'].get('num_contours', 0)}")
        if "bbox" in debug_info["cam"]:
            qprint(f" Cam bbox={debug_info['cam']['bbox']}, "
                  f"area_ratio={debug_info['cam']['cam_area_ratio']:.4f}, "
                  f"aspect={debug_info['cam']['aspect_ratio']:.3f}, "
                  f"pixel_ratio={debug_info['cam']['cam_pixel_ratio']:.4f}, "
                  f"conds(area/aspect/density)=({debug_info['cam']['cond_area']},"
                  f"{debug_info['cam']['cond_aspect']},{debug_info['cam']['cond_density']})")
        else:
            qprint(" Cam: no valid bbox/conditions")
        if blue_band_abs is not None:
            qprint(f" Blue band: {debug_info['blue']['band']}, "
                  f"blue_area_max={debug_info['blue']['blue_area_max']:.1f}, "
                  f"blue_area_ratio={debug_info['blue']['blue_area_ratio']:.4f}, "
                  f"bottom_match={debug_info['blue']['bottom_match']}")
        qprint(f" => cam_ok={viz['cam_ok']}, blue_ok={viz['blue_ok']} => SHIRT={result.upper()}")
        qprint("-----------------------")

    return (result, viz) if return_viz else result


# ==== 📌 POSE CROP ====
def crop_pose(image_path, save_folder):
    if isinstance(image_path, np.ndarray):
        image = image_path
    else:
        image = cv2.imread(image_path)
        if image is None:
            qprint(f"❌ Không thể đọc ảnh: {image_path}")
            return {}, {}, image_path, None
    # Resize ảnh gốc về RESIZED_SHAPE
    image = cv2.resize(image, RESIZED_SHAPE)
    h, w, _ = image.shape
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(static_image_mode=True)
    results = pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    if not results.pose_landmarks:
        qprint(f"❌ Không phát hiện người trong ảnh: {image_path}")
        return {}, {}, image, None
    landmarks = results.pose_landmarks.landmark
    def get_point(lm):
        return int(lm.x * w), int(lm.y * h)
    crops = {}
    crop_images = {}
    def save_crop(label, x1, y1, x2, y2):
        if 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h:
            crop = image[y1:y2, x1:x2]
            crops[label] = {"x1": x1, "y1": y1, "x2": x2, "y2": y2}
            crop_images[label] = crop
    ls, rs = landmarks[11], landmarks[12]
    la, ra = landmarks[27], landmarks[28]
    lh, rh = landmarks[23], landmarks[24]
    def crop_hand(label, ids, margin_left=0.2, margin_right=0.2, margin_top=0.2, margin_bottom=0.2):
        pts = [landmarks[i] for i in ids]
        xs = [int(p.x * w) for p in pts]
        ys = [int(p.y * h) for p in pts]
       
        # Tính tâm của các điểm
        center_x = sum(xs) / len(xs)
        center_y = sum(ys) / len(ys)
       
        # Tính kích thước khung dựa trên khoảng cách các điểm
        width = max(xs) - min(xs)
        height = max(ys) - min(ys)
       
        # Tính margin riêng cho từng hướng (dựa trên tỷ lệ width và height)
        margin_x_left = width * margin_left
        margin_x_right = width * margin_right
        margin_y_top = height * margin_top
        margin_y_bottom = height * margin_bottom
       
        # Tạo khung cắt với tâm ở giữa
        x_min = int(center_x - width / 2 - margin_x_left)
        x_max = int(center_x + width / 2 + margin_x_right)
        y_min = int(center_y - height / 2 - margin_y_top)
        y_max = int(center_y + height / 2 + margin_y_bottom)
       
        # Đảm bảo khung nằm trong ảnh
        x_min = max(0, x_min)
        y_min = max(0, y_min)
        x_max = min(w, x_max)
        y_max = min(h, y_max)
       
        save_crop(label, x_min, y_min, x_max, y_max)
    # ====== CẤU HÌNH ROI TỪNG TAY ======
    LEFT_HAND_IDS = [15, 17, 19, 21] # mp: pinky/middle/index/thumb tips (tay trái)
    RIGHT_HAND_IDS = [16, 18, 20, 22] # tay phải
    # Margin riêng (tỷ lệ theo kích thước bbox tay)
    LEFT_GLOVE_MARGINS = dict(margin_left=2.5, margin_right=0.6,
                            margin_top=1.6, margin_bottom=1.8)
    RIGHT_GLOVE_MARGINS = dict(margin_left=0.6, margin_right=2,
                            margin_top=1.6, margin_bottom=1.6)
    HAND_VIS_THRESH = 0.40
    HAND_MIN_RATIO = 0.70
    def _enough_hand_points(lms, idxs):
        ok = 0
        for i in idxs:
            lm = lms[i]
            vis = getattr(lm, "visibility", 0.0)
            prs = getattr(lm, "presence", 0.0)
            if max(vis, prs) >= HAND_VIS_THRESH:
                ok += 1
        return (ok / len(idxs)) >= HAND_MIN_RATIO
    # LEFT
    if _enough_hand_points(landmarks, LEFT_HAND_IDS):
        crop_hand("left_glove", LEFT_HAND_IDS, **LEFT_GLOVE_MARGINS)
    # RIGHT
    if _enough_hand_points(landmarks, RIGHT_HAND_IDS):
        crop_hand("right_glove", RIGHT_HAND_IDS, **RIGHT_GLOVE_MARGINS)
    x_ls, y_ls = get_point(ls)
    x_rs, y_rs = get_point(rs)
    shirt_x1 = min(x_ls, x_rs) - 20
    shirt_x2 = max(x_ls, x_rs) + 20
    base_y1 = min(y_ls, y_rs) - 50
    base_y2 = int((lh.y + rh.y) / 2 * h) # giữa hai hông
    # Tham số kéo dài xuống dưới
    BOTTOM_EXTRA_PX = 40 # kéo thêm 80 px xuống dưới
    BOTTOM_EXTRA_RATIO = 0.0 # hoặc kéo theo tỉ lệ chiều cao ảnh (vd 0.08 nghĩa là 8% ảnh)
    extra_bottom = int(BOTTOM_EXTRA_PX + BOTTOM_EXTRA_RATIO * h)
    # Clamp không dùng hàm mới: kẹp trong [0, h]
    shirt_y1 = 0 if base_y1 < 0 else (h if base_y1 > h else base_y1)
    shirt_y2 = base_y2 + extra_bottom
    shirt_y2 = 0 if shirt_y2 < 0 else (h if shirt_y2 > h else shirt_y2)
    save_crop("shirt", shirt_x1, shirt_y1, shirt_x2, shirt_y2)
    lx, ly = get_point(lh)
    rx, ry = get_point(rh)
    ankle_y = max(get_point(la)[1], get_point(ra)[1])
    save_crop("pants", min(lx, rx) - 80, min(ly, ry), max(lx, rx) + 80, ankle_y - 10)
    head_ids = [0, 1, 2, 3, 4, 5, 6, 7, 8]
    head_points = [get_point(landmarks[i]) for i in head_ids]
    xs = [p[0] for p in head_points]
    ys = [p[1] for p in head_points]
    margin_x, margin_y = 80, 200
    extra_top_margin = 30
    x1 = max(min(xs) - margin_x, 0)
    y1 = max(min(ys) - margin_y - extra_top_margin, 0)
    x2 = min(max(xs) + margin_x, w)
    y2 = min(max(ys) + margin_y, h)
    save_crop("helmet", x1, y1, x2, y2)
    x_min = min(xs); x_max = max(xs)
    y_min = min(ys); y_max = max(ys)
    face_w = x_max - x_min
    face_h = y_max - y_min
    mx = int(face_w * 2)
    my = int(face_h * 9)
    fx1 = max(x_min - mx, 0)
    fx2 = min(x_max + mx, w)
    fy1 = max(y_min - my, 0)
    fy2 = min(y_max + my, h)
    save_crop("faceid", fx1, fy1, fx2, fy2)
    face_width = x_max - x_min
    face_height = y_max - y_min
    margin_x = int(face_width * 0.15)
    margin_y = int(face_height * 3)
    fx1 = max(x_min - margin_x, 0)
    fx2 = min(x_max + margin_x, w)
    fy1 = max(y_min - margin_y, 0)
    fy2 = min(y_max + margin_y, h)
    save_crop("face_smile", fx1, fy1, fx2, fy2)

    return crops, crop_images, image, landmarks
def detect_smile(face_img, threshold=THRESH_SMILE_CONF):
    """
    Phát hiện nụ cười từ ảnh mặt đã crop (grayscale 32x32).
    """
    if face_img is None:
        return "no_smile"
    gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    array_img = img_to_array(resized)
    array_img = array_img.astype("float") / 255.0
    array_img = np.expand_dims(array_img, axis=0)
    prediction = smile_model.predict(array_img, verbose=0)
    confidence = float(prediction[0][0])
    label_map = {0: "no_smile", 1: "smile"}
    predicted_label = int(round(confidence))
    predicted_class = label_map[predicted_label]
    qprint(f"🙂 Smile confidence: {confidence:.2%} → {predicted_class}")
    return "smile" if confidence > threshold else "no_smile"

HAND_IDXS = {
    "left_glove": [15, 17, 19, 21],
    "right_glove": [16, 18, 20, 22],
}
def hand_has_enough_points(landmarks, idxs, vis_thresh=0.40, ratio=0.7):
    """
    Trả True nếu có ít nhất một tỉ lệ số landmark trong 'idxs' có visibility/presence >= vis_thresh.
    """
    valid_count = 0
    for i in idxs:
        lm = landmarks[i]
        vis = getattr(lm, "visibility", 0.0) or 0.0
        pres = getattr(lm, "presence", 0.0) or 0.0
        if (vis >= vis_thresh) or (pres >= vis_thresh):
            valid_count += 1
    return valid_count >= int(len(idxs) * ratio)

def _deepface_extract_best_face_rgb(img_bgr, save_path=None, target_size=(160, 160)):


    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        tmp_path = tmp.name
    cv2.imwrite(tmp_path, img_bgr)

    try:
        faces = DeepFace.extract_faces(
            img_path=tmp_path,
            detector_backend=DETECTOR_BACKEND,  # "mtcnn"
            align=True,
            enforce_detection=True
        )
        best = max(faces, key=lambda f: f.get("confidence", 0.0))
        face = best["face"]  # RGB float [0..1] hoặc uint8
        if face.dtype != np.uint8:
            face = (face * 255).astype("uint8")

        # Chuẩn hoá kích thước giống nhau
        if target_size is not None:
            face = cv2.resize(face, target_size, interpolation=cv2.INTER_AREA)

        if save_path:
            # Lưu aligned face (đã resize) để debug
            face_bgr = cv2.cvtColor(face, cv2.COLOR_RGB2BGR)
            cv2.imwrite(save_path, face_bgr)

        os.remove(tmp_path)
        return face  # RGB aligned, size = target_size

    except Exception as e:
        qprint(f"[FaceID] Error extracting face: {e}")
        try: os.remove(tmp_path)
        except: pass
        return None

def _verify_faces_rgb(face_ref_rgb, face_probe_rgb):
    """
    Verify bằng DeepFace, metric 'cosine'.
    """
    DeepFace.build_model(MODEL_NAME)
    res = DeepFace.verify(
        img1_path=face_ref_rgb,
        img2_path=face_probe_rgb,
        model_name=MODEL_NAME,
        detector_backend="skip",
        distance_metric=METRIC,
        enforce_detection=False
    )
    dist = float(res.get("distance", 1.0))
    thr = float(res.get("threshold", max(dist, 1e-6)))
    sim = max(0.0, 1.0 - dist / max(thr, 1e-6))
    return sim * 100.0, dist, thr

import uuid
def _short_id(n=8):
    return uuid.uuid4().hex[:n]
# ================== CẤU HÌNH CHO SHOE VÀ PANTS ==================
CONF = 0.25
IOU = 0.45
IMG_SIZE = 640
DEVICE_FORCE = None
# ==== KHUNG CROP (x1,y1,x2,y2) trên ẢNH GỐC ====
# - Nếu None: không lọc theo khung (giữ tất cả shoe/no_shoe).
# - Nếu đặt toạ độ: chỉ giữ bbox giày THỎA điều kiện nằm trong khung (theo tuỳ chọn bên dưới).
CROP_REGION = None  # Có thể đặt giá trị nếu cần, ví dụ (200, 5, 1350, 1200)
CROP_REGION_FRAC = (0.02, 0.02, 0.98, 0.98)
FILTER_MODE = "center_in" # "center_in" (tâm nằm trong khung) hoặc "fully_inside" (bbox nằm trọn trong khung)
# ==== Màu xanh dương đậm (HSV) ====
HSV_BLUE_LOW  = (100, 120, 25)
HSV_BLUE_HIGH = (125, 255, 170)
# ==== Hậu xử lý & ngưỡng diện tích (anchor bằng giày) ====
KERNEL_SIZE = 5
MORPH_ITERS_OPEN = 1
MORPH_ITERS_CLOSE = 2
MIN_CC_AREA_FRAC_ROI = 0.02
MIN_OVERLAP_FRAC_SHOE = 0.01
REACH_FRAC_SHOEH = 0.10
MIN_TOTAL_PANTS_FRAC_IMG = 0.005
MIN_CC_AREA_ABS = 300
# ==== Fallback cấp 2 (không có giày sau khi lật) ====
MIN_GLOBAL_BLUE_FRAC_IMG = 0.01
MIN_GLOBAL_BLUE_HEIGHT_FRAC = 0.20
PRIORITIZE_LOWER_HEMISPHERE = True
# Vẽ overlay
PANTS_OVERLAY_ALPHA = 0.45
PANTS_OVERLAY_COLOR = (255, 0, 0) # BGR
DOWN_DOMINANT_RATIO_MIN = 1.15
DOWN_DOMINANT_AREA_MIN = 2000
# ================== TIỆN ÍCH ==================
def resolve_crop_region_px(img_w, img_h):
    """Trả về (x1,y1,x2,y2) theo pixel từ CROP_REGION hoặc CROP_REGION_FRAC."""
    if CROP_REGION is not None:
        x1,y1,x2,y2 = CROP_REGION
        return rect_clip(int(x1), int(y1), int(x2), int(y2), img_w, img_h)
    if CROP_REGION_FRAC is not None:
        fx1, fy1, fx2, fy2 = CROP_REGION_FRAC
        x1, y1 = int(fx1 * img_w), int(fy1 * img_h)
        x2, y2 = int(fx2 * img_w), int(fy2 * img_h)
        return rect_clip(x1, y1, x2, y2, img_w, img_h)
    return None

def pick_device():
    if DEVICE_FORCE is not None:
        return DEVICE_FORCE
    return 0 if torch.cuda.is_available() else "cpu"
def clamp(v, lo, hi):
    return max(lo, min(hi, v))
def rect_clip(x1, y1, x2, y2, w, h):
    return clamp(x1, 0, w - 1), clamp(y1, 0, h - 1), clamp(x2, 0, w - 1), clamp(y2, 0, h - 1)
def transform_rect_rotate_180(rect, img_w, img_h):
    """Xoay khung (x1,y1,x2,y2) 180° quanh tâm ảnh."""
    if rect is None:
        return None
    x1, y1, x2, y2 = rect
    nx1 = img_w - x2
    ny1 = img_h - y2
    nx2 = img_w - x1
    ny2 = img_h - y1
    return (nx1, ny1, nx2, ny2)
def point_in_rect(x, y, rect):
    x1, y1, x2, y2 = rect
    return (x >= x1) and (x <= x2) and (y >= y1) and (y <= y2)
def box_fully_inside_rect(b, rect):
    bx1, by1, bx2, by2 = b
    x1, y1, x2, y2 = rect
    return (bx1 >= x1) and (by1 >= y1) and (bx2 <= x2) and (by2 <= y2)
def filter_boxes_in_rect(box_list, rect, mode="center_in"):
    """Giữ lại các bbox trong box_list nếu thỏa điều kiện nằm trong rect.
    mode:
      - 'center_in': tâm bbox nằm trong khung
      - 'fully_inside': toàn bộ bbox nằm trọn trong khung
    """
    if rect is None:
        return box_list, []
    kept, dropped = [], []
    for b in box_list:
        x1, y1, x2, y2 = map(float, b["bbox"])
        if mode == "fully_inside":
            ok = box_fully_inside_rect((x1, y1, x2, y2), rect)
        else: # center_in
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            ok = point_in_rect(cx, cy, rect)
        if ok:
            kept.append(b)
        else:
            dropped.append(b)
    return kept, dropped
def make_blue_mask(hsv_img):
    mask = cv2.inRange(hsv_img,
                       np.array(HSV_BLUE_LOW, dtype=np.uint8),
                       np.array(HSV_BLUE_HIGH, dtype=np.uint8))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (KERNEL_SIZE, KERNEL_SIZE))
    if MORPH_ITERS_OPEN > 0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=MORPH_ITERS_OPEN)
    if MORPH_ITERS_CLOSE > 0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=MORPH_ITERS_CLOSE)
    return mask
def connected_components(mask):
    return cv2.connectedComponentsWithStats(mask, connectivity=8)
def roi_from_shoe_box_full_height(img_w, img_h, x1, y1, x2, y2, x_margin_ratio=0.30):
    # Mở ngang theo tỉ lệ bbox, dọc chạm mép ảnh
    bw = x2 - x1
    x1e = int(x1 - x_margin_ratio * bw)
    x2e = int(x2 + x_margin_ratio * bw)
    return rect_clip(x1e, 0, x2e, img_h - 1, img_w, img_h)
def component_intersects_box(comp_bbox, box_in_roi):
    cx, cy, cw, ch = comp_bbox
    bx1, by1, bx2, by2 = box_in_roi
    cx1, cy1, cx2, cy2 = cx, cy, cx + cw, cy + ch
    ix1, iy1 = max(cx1, bx1), max(cy1, by1)
    ix2, iy2 = min(cx2, bx2), min(cy2, by2)
    return (ix2 > ix1) and (iy2 > iy1)
# --------- Pants từ giày (anchor) ---------
def detect_blue_pants_from_shoes(img_bgr, shoe_boxes, im_annotated):
    H, W = img_bgr.shape[:2]
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    global_mask = np.zeros((H, W), dtype=np.uint8)
    area_up_total = 0
    area_down_total = 0
    per_shoe_info = []
    for sb in shoe_boxes:
        x1, y1, x2, y2 = map(int, sb["bbox"])
        rx1, ry1, rx2, ry2 = roi_from_shoe_box_full_height(W, H, x1, y1, x2, y2)
        roi = hsv[ry1:ry2, rx1:rx2]
        if roi.size == 0:
            per_shoe_info.append({
                "shoe_bbox_xyxy": [x1, y1, x2, y2],
                "roi": [rx1, ry1, rx2, ry2],
                "found": False,
                "reason": "Empty ROI"
            })
            continue
        mask = make_blue_mask(roi)
        roi_h, roi_w = mask.shape[:2]
        # bbox giày (tọa độ ROI)
        bx1, by1 = x1 - rx1, y1 - ry1
        bx2, by2 = x2 - rx1, y2 - ry1
        bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
        # ngưỡng
        min_area_roi = max(int(MIN_CC_AREA_FRAC_ROI * roi_h * roi_w), MIN_CC_AREA_ABS)
        min_overlap_shoe = int(MIN_OVERLAP_FRAC_SHOE * bw * bh)
        reach_delta = int(REACH_FRAC_SHOEH * bh)
        num, labels, stats, _ = connected_components(mask)
        comp_kept_mask = np.zeros_like(mask)
        chosen_components = []
        for cid in range(1, num):
            x, y, w, h, area = stats[cid, 0], stats[cid, 1], stats[cid, 2], stats[cid, 3], stats[cid, 4]
            if area < min_area_roi:
                continue
            if not component_intersects_box((x, y, w, h), (bx1, by1, bx2, by2)):
                continue
            comp_mask = (labels == cid).astype(np.uint8)
            overlap_mask = comp_mask[by1:by2, bx1:bx2]
            if overlap_mask.size == 0:
                continue
            overlap_area = int(overlap_mask.sum())
            if overlap_area < min_overlap_shoe:
                continue
            up_reach = (y < max(0, by1 - reach_delta))
            down_reach = (y + h > min(roi_h - 1, by2 + reach_delta))
            if not (up_reach or down_reach):
                continue
            direction = "up" if up_reach and (not down_reach) else ("down" if down_reach and (not up_reach) else ("up" if (by1 - y) >= ((y + h) - by2) else "down"))
            comp_kept_mask |= comp_mask
            chosen_components.append({
                "component_bbox_in_roi": [int(x), int(y), int(w), int(h)],
                "component_area": int(area),
                "overlap_area_with_shoe": int(overlap_area),
                "direction": direction
            })
            if direction == "up":
                area_up_total += area
            else:
                area_down_total += area
        found = comp_kept_mask.any()
        if found:
            global_mask[ry1:ry2, rx1:rx2] = np.where(comp_kept_mask > 0, 255, global_mask[ry1:ry2, rx1:rx2])
        per_shoe_info.append({
            "shoe_bbox_xyxy": [x1, y1, x2, y2],
            "roi": [rx1, ry1, rx2, ry2],
            "found": bool(found),
            "components": chosen_components
        })
    pants_pixels = int((global_mask > 0).sum())
    min_total_pixels = int(MIN_TOTAL_PANTS_FRAC_IMG * H * W)
    dominant_direction = "none"
    if area_up_total == 0 and area_down_total == 0:
        dominant_direction = "none"
    elif area_down_total > 0 and (area_down_total >= DOWN_DOMINANT_AREA_MIN) and (area_down_total / max(1, area_up_total) >= DOWN_DOMINANT_RATIO_MIN):
        dominant_direction = "down"
    elif area_up_total > 0:
        dominant_direction = "up"
    annotated = im_annotated.copy()
    if pants_pixels >= min_total_pixels:
        color_layer = np.zeros_like(annotated, dtype=np.uint8)
        color_layer[:, :] = PANTS_OVERLAY_COLOR
        mask_bool = global_mask > 0
        annotated[mask_bool] = cv2.addWeighted(annotated[mask_bool], 1 - PANTS_OVERLAY_ALPHA,
                                               color_layer[mask_bool], PANTS_OVERLAY_ALPHA, 0)
        cv2.putText(annotated, f"PANTS-BLUE: TRUE ({dominant_direction})",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2, cv2.LINE_AA)
        pants_found = True
    else:
        pants_found = False
    return annotated, {
        "mode": "shoe_anchored",
        "pants_found": bool(pants_found),
        "pants_pixel_count": int(pants_pixels),
        "min_total_pixels_threshold": int(min_total_pixels),
        "area_up_total": int(area_up_total),
        "area_down_total": int(area_down_total),
        "dominant_direction": dominant_direction,
        "per_shoe": per_shoe_info,
        "mask_shape": [int(H), int(W)]
    }, (global_mask if pants_found else None)
# --------- Pants toàn ảnh (fallback cấp 2, không cần giày) ---------
def detect_blue_pants_global(img_bgr, im_annotated):
    H, W = img_bgr.shape[:2]
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mask = make_blue_mask(hsv)
    num, labels, stats, _ = connected_components(mask)
    min_area_img = int(MIN_GLOBAL_BLUE_FRAC_IMG * H * W)
    min_h_pix = int(MIN_GLOBAL_BLUE_HEIGHT_FRAC * H)
    chosen_mask = np.zeros((H, W), dtype=np.uint8)
    chosen_components = []
    total_area = 0
    for cid in range(1, num):
        x, y, w, h, area = stats[cid, 0], stats[cid, 1], stats[cid, 2], stats[cid, 3], stats[cid, 4]
        if area < min_area_img:
            continue
        if h < min_h_pix:
            continue
        if PRIORITIZE_LOWER_HEMISPHERE:
            below = max(0, (y + h) - H // 2)
            if below < 0.3 * h:
                continue
        comp_mask = (labels == cid).astype(np.uint8)
        chosen_mask |= comp_mask
        chosen_components.append({
            "bbox": [int(x), int(y), int(w), int(h)],
            "area": int(area),
            "touch_bottom": bool(y + h >= H - 2),
            "touch_top": bool(y <= 1)
        })
        total_area += area
    annotated = im_annotated.copy()
    pants_found = chosen_mask.any()
    if pants_found:
        color_layer = np.zeros_like(annotated, dtype=np.uint8)
        color_layer[:, :] = PANTS_OVERLAY_COLOR
        mask_bool = chosen_mask > 0
        annotated[mask_bool] = cv2.addWeighted(annotated[mask_bool], 1 - PANTS_OVERLAY_ALPHA,
                                               color_layer[mask_bool], PANTS_OVERLAY_ALPHA, 0)
    else:
        cv2.putText(annotated, "PANTS-BLUE: FALSE (global)",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)
    return annotated, {
        "mode": "global_fallback",
        "pants_found": bool(pants_found),
        "pants_pixel_count": int((chosen_mask > 0).sum()),
        "min_area_pixels_threshold": int(min_area_img),
        "min_height_pixels_threshold": int(min_h_pix),
        "components": chosen_components,
        "mask_shape": [int(H), int(W)]
    }, (chosen_mask if pants_found else None)
# ================== PROCESS LOWER IMAGE ==================
def _apply_shoe_conf_threshold(boxes):
    """Giữ mọi box trừ khi là 'shoe' với confidence < THRESH_SHOE_CONF."""
    if THRESH_SHOE_CONF is None:
        return boxes
    kept = []
    for b in boxes:
        if b.get("class_name") == "shoe" and b.get("confidence", 0.0) < THRESH_SHOE_CONF:
            continue
        kept.append(b)
    return kept

def process_lower_image(img_lower):
    device = pick_device()
    img_bgr_orig = img_lower
    H0, W0 = img_bgr_orig.shape[:2]

    # KHÔNG vẽ gì: dùng ảnh gốc (hoặc bản xoay) làm output cuối
    clean_base = img_bgr_orig.copy()

    # resolve khung pixel theo ảnh gốc (vẫn dùng để lọc bbox, nhưng KHÔNG vẽ)
    crop_region_px = resolve_crop_region_px(W0, H0)

    # ---- Lượt 1: detect trên ảnh gốc ----
    res_list = shoe_model.predict(
        source=img_bgr_orig,
        imgsz=IMG_SIZE,
        conf=CONF,
        iou=IOU,
        device=device,
        verbose=False
    )
    if not res_list:
        # Không có kết quả: fail shoe/pants, trả ảnh gốc sạch
        return "fail", "fail", clean_base

    res = res_list[0]
    names = res.names

    # Thu thập bbox shoe/no_shoe (KHÔNG vẽ)
    def collect_shoes(result_obj):
        out = []
        if result_obj.boxes is not None and len(result_obj.boxes) > 0:
            boxes = result_obj.boxes.xyxy.cpu().numpy()
            confs  = result_obj.boxes.conf.cpu().numpy()
            clses  = result_obj.boxes.cls.cpu().numpy().astype(int)
            for b, c, k in zip(boxes, confs, clses):
                cls_name = names.get(int(k), str(int(k))).lower()
                if cls_name in ("shoe", "no_shoe"):
                    out.append({
                        "bbox": [float(b[0]), float(b[1]), float(b[2]), float(b[3])],
                        "confidence": float(c),
                        "class_id": int(k),
                        "class_name": cls_name
                    })
        return out

    shoe_boxes_all = collect_shoes(res)

    # Lọc theo KHUNG (chỉ logic, KHÔNG vẽ)
    shoe_boxes, _ = filter_boxes_in_rect(
        shoe_boxes_all,
        crop_region_px,
        mode=FILTER_MODE
    )
    shoe_boxes = _apply_shoe_conf_threshold(shoe_boxes)  # <<< THÊM DÒNG NÀY
    used_global_fallback = False
    img_bgr_used = img_bgr_orig  # ảnh base cho logic (KHÔNG annotated)

    # ---- Fallback 1: không thấy giày -> xoay 180° detect lại ----
    if len(shoe_boxes) == 0:
        img_bgr_rot = cv2.rotate(img_bgr_orig, cv2.ROTATE_180)
        crop_region_rot = transform_rect_rotate_180(crop_region_px, W0, H0) if crop_region_px is not None else None

        res_list2 = shoe_model.predict(
            source=img_bgr_rot,
            imgsz=IMG_SIZE,
            conf=CONF,
            iou=IOU,
            device=device,
            verbose=False
        )
        if res_list2:
            res2 = res_list2[0]
            names2 = res2.names
            sb2_all = []
            if res2.boxes is not None and len(res2.boxes) > 0:
                boxes = res2.boxes.xyxy.cpu().numpy()
                confs = res2.boxes.conf.cpu().numpy()
                clses = res2.boxes.cls.cpu().numpy().astype(int)
                for b, c, k in zip(boxes, confs, clses):
                    cls_name = names2.get(int(k), str(int(k))).lower()
                    if cls_name in ("shoe", "no_shoe"):
                        sb2_all.append({
                            "bbox": [float(b[0]), float(b[1]), float(b[2]), float(b[3])],
                            "confidence": float(c),
                            "class_id": int(k),
                            "class_name": cls_name
                        })
            sb2, _ = filter_boxes_in_rect(sb2_all, crop_region_rot, mode=FILTER_MODE)
            sb2 = _apply_shoe_conf_threshold(sb2)  # <<< THÊM DÒNG NÀY

            if len(sb2) > 0:
                img_bgr_used = img_bgr_rot
                shoe_boxes = sb2
                clean_base = img_bgr_rot.copy()  # xuất ảnh sạch nhưng đã xoay
            else:
                # ---- Fallback 2: không có giày -> dò quần toàn ảnh (global), KHÔNG vẽ ----
                _, pants_meta, _ = detect_blue_pants_global(img_bgr=img_bgr_rot, im_annotated=img_bgr_rot.copy())
                used_global_fallback = True
                # Trả ảnh sạch (xoay) làm output
                pants_status = "pass" if pants_meta["pants_found"] else "fail"
                return "fail", pants_status, img_bgr_rot.copy()
        else:
            # Không có res2: vẫn chạy global trên ảnh xoay
            _, pants_meta, _ = detect_blue_pants_global(img_bgr=img_bgr_rot, im_annotated=img_bgr_rot.copy())
            used_global_fallback = True
            pants_status = "pass" if pants_meta["pants_found"] else "fail"
            return "fail", pants_status, img_bgr_rot.copy()

    if used_global_fallback:
        # Đã return ở trên, đề phòng (không vào được đây)
        return "fail", "fail", clean_base

    # Có giày -> xét quần theo giày (chỉ lấy meta, bỏ ảnh annotated)
    _, pants_meta, _ = detect_blue_pants_from_shoes(
        img_bgr=img_bgr_used,
        shoe_boxes=shoe_boxes,
        im_annotated=img_bgr_used.copy()  # truyền vào nhưng sẽ BỎ kết quả ảnh vẽ
    )

    # KHÔNG xoay ảnh để hiển thị dù 'down' dominant — chỉ dùng cho logic nếu cần
    # (giữ nguyên clean_base)

    # Đánh giá shoe/pants
    num_shoe   = sum(1 for sb in shoe_boxes if sb["class_name"] == "shoe")
    has_no_shoe = any(sb["class_name"] == "no_shoe" for sb in shoe_boxes)
    shoe_status  = "pass" if (num_shoe >= 2 and not has_no_shoe) else "fail"
    pants_status = "pass" if pants_meta["pants_found"] else "fail"

    # Trả ảnh LOWER sạch, không overlay
    return shoe_status, pants_status, clean_base

def _nametag_roi_in_shirt(shirt_crop, viz):
    """
    Trả về (x1,y1,x2,y2) ROI trong tọa độ CROP ÁO để dò nametag.
    - Nếu có 'cam_bbox' trong viz: ROI = toàn bề ngang, từ đáy CAM + 4px tới đáy áo.
    - Nếu KHÔNG có cam: ROI = 3/4 dưới của CROP ÁO.
    """
    H, W = shirt_crop.shape[:2]
    if viz is not None and viz.get("cam_bbox"):
        x1c, y1c, x2c, y2c = viz["cam_bbox"]
        y1 = min(H - 1, max(0, y2c + 4))
        return (0, y1, W, H)
    # fallback: 3/4 dưới (tức từ 25%H đến H)
    y1 = int(0.25 * H)
    return (0, y1, W, H)


def _mask_white_gray_hsv_lab(bgr_img_roi,
                             s_max=40, v_min=200,  # HSV
                             l_min=200, ab_tol=12, # Lab
                             morph_k=3, morph_iters=1):
    """
    Trả về (mask, white_ratio, largest_area, best_box_local or None)
    """
    hsv = cv2.cvtColor(bgr_img_roi, cv2.COLOR_BGR2HSV)
    mask_hsv = cv2.inRange(
        hsv,
        np.array([0, 0, v_min], dtype=np.uint8),
        np.array([179, s_max, 255], dtype=np.uint8)
    )
    lab = cv2.cvtColor(bgr_img_roi, cv2.COLOR_BGR2Lab)
    Lc, ac, bc = cv2.split(lab)
    a_lo, a_hi = 128 - ab_tol, 128 + ab_tol
    b_lo, b_hi = 128 - ab_tol, 128 + ab_tol

    mask_lab_L  = cv2.inRange(Lc, np.array([l_min], np.uint8), np.array([255], np.uint8))
    mask_lab_a  = cv2.inRange(ac, np.array([a_lo], np.uint8), np.array([a_hi], np.uint8))
    mask_lab_b  = cv2.inRange(bc, np.array([b_lo], np.uint8), np.array([b_hi], np.uint8))
    mask_lab_ab = cv2.bitwise_and(mask_lab_a, mask_lab_b)

    mask = cv2.bitwise_and(mask_hsv, cv2.bitwise_and(mask_lab_L, mask_lab_ab))

    if morph_k and morph_iters:
        k = np.ones((morph_k, morph_k), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k, iterations=morph_iters)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=morph_iters)

    band_area = float(mask.size) if mask.size else 1.0
    white_ratio = float(np.count_nonzero(mask)) / band_area if band_area > 0 else 0.0

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest_area = 0.0
    best_box_local = None
    if contours:
        cmax = max(contours, key=cv2.contourArea)
        largest_area = float(cv2.contourArea(cmax))
        if largest_area > 0:
            xx, yy, ww, hh = cv2.boundingRect(cmax)
            best_box_local = (xx, yy, xx + ww, yy + hh)

    return mask, white_ratio, largest_area, best_box_local
def detect_nametag_with_model_and_mask(shirt_crop, viz,
                                       det_conf_th=NAMETAG_DET_CONF,
                                       ratio_thresh=THRESH_NAMETAG_RATIO,
                                       area_thresh=THRESH_NAMETAG_AREA,
                                       show=False):
    """
    1) Xác định ROI trong CROP ÁO:
       - dưới CAM nếu có CAM
       - nếu không có CAM -> 3/4 dưới áo
    2) Chạy YOLO nametag trên ROI, lọc detection có conf >= det_conf_th và class == NAMETAG_CLASS_NAME
    3) Với từng bbox: tính mask trắng/xám-trắng (HSV+Lab) trong bbox.
       Nếu largest_area >= area_thresh và white_ratio >= ratio_thresh -> PASS.
       Trả về bbox tốt nhất (ưu tiên conf cao, sau đó largest_area).
    """
    if nametag_model is None or shirt_crop is None or shirt_crop.size == 0:
        return "fail", None, {"reason": "model_or_input_invalid"}

    rx1, ry1, rx2, ry2 = _nametag_roi_in_shirt(shirt_crop, viz)
    if rx2 - rx1 < 8 or ry2 - ry1 < 8:
        return "fail", None, {"reason": "roi_too_small"}

    roi = shirt_crop[ry1:ry2, rx1:rx2]
    # chạy detect với conf thấp (ví dụ 0.25) để lấy đủ, rồi tự lọc ≥ 0.60
    res_list = nametag_model.predict(
        source=roi, imgsz=IMG_SIZE if 'IMG_SIZE' in globals() else 640,
        conf=0.25, iou=0.45, device=pick_device(), verbose=False
    )
    if not res_list:
        return "fail", None, {"reason": "no_result"}

    res = res_list[0]
    if res.boxes is None or len(res.boxes) == 0:
        return "fail", None, {"reason": "no_boxes"}

    names = res.names
    cands = []
    for b, c, k in zip(res.boxes.xyxy.cpu().numpy(),
                       res.boxes.conf.cpu().numpy(),
                       res.boxes.cls.cpu().numpy().astype(int)):
        cls_name = names.get(int(k), str(int(k))).lower()
        if cls_name != NAMETAG_CLASS_NAME:
            continue
        if float(c) < det_conf_th:
            continue
        x1, y1, x2, y2 = [int(v) for v in b]
        x1 = max(0, min(roi.shape[1]-1, x1))
        y1 = max(0, min(roi.shape[0]-1, y1))
        x2 = max(0, min(roi.shape[1],   x2))
        y2 = max(0, min(roi.shape[0],   y2))
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue

        sub = roi[y1:y2, x1:x2]
        _, wr, la, best_local = _mask_white_gray_hsv_lab(
            sub, s_max=40, v_min=200, l_min=200, ab_tol=12, morph_k=3, morph_iters=1
        )
        hits = (la >= area_thresh) and (wr >= ratio_thresh)
        cands.append({
            "conf": float(c),
            "roi_box": (x1, y1, x2, y2),
            "white_ratio": float(wr),
            "largest_area": float(la),
            "pass": bool(hits)
        })

    if not cands:
        return "fail", None, {"reason": "no_candidates"}

    # Ưu tiên pass trước (conf ↓), nếu không có pass thì fail theo conf cao nhất
    cands.sort(key=lambda d: (not d["pass"], -d["conf"], -d["largest_area"]))
    best = cands[0]
    gx1, gy1, gx2, gy2 = best["roi_box"]
    # map về CROP ÁO
    box_in_shirt = (rx1 + gx1, ry1 + gy1, rx1 + gx2, ry1 + gy2)

    status = "pass" if best["pass"] else "fail"
    meta = {
        "det_conf": best["conf"],
        "white_ratio": best["white_ratio"],
        "largest_area": best["largest_area"],
        "from": "under_cam" if (viz and viz.get('cam_bbox')) else "bottom_3of4"
    }
    return status, box_in_shirt, meta

def run_inference(img_upper, img_lower=None, img_face=None):
    """
    Hàm xử lý inference: bỏ arms, hợp nhất gloves, in metrics, sử dụng crop_pose.
    Input: img_upper (bắt buộc), img_lower (tùy chọn), img_face (tùy chọn cho FaceID ref).
    Output: output_path (ảnh vẽ), results (dict).
    """
    results = {}
    box_errors = []
    colors = {"crop": (0, 255, 0), "fail": (0, 0, 255)}
    # Xử lý upper với crop_pose
    test_boxes, test_crops, test_image, test_landmarks = crop_pose(img_upper, OUTPUT_FOLDER)
    if not test_landmarks:
        # Không phát hiện bất kỳ landmark nào ở ảnh upper → báo lỗi để app.py render error.html
        return None, {
            "_error": (
                "nobody dectected"
            )
        }
    # Hand mask
    hand_mask, hand_hulls = build_hand_mask(test_image)
    save_hand_debug(test_image, hand_mask, hand_hulls, test_image, OUTPUT_FOLDER)
    # ===== FACEID: extract/align/resize y hệt cho PROBE & REF =====
    sid = _short_id()
    if isinstance(img_upper, str):
        try:
            probe_input_for_extract = cv2.imread(img_upper)  # ảnh gốc từ file
        except Exception:
            probe_input_for_extract = test_image            # fallback: ảnh đã resize
    else:
        # img_upper là ndarray người dùng truyền vào -> chính là gốc
        probe_input_for_extract = img_upper.copy()

    probe_face_rgb = None
    ref_face_rgb = None
    faceid_status = "unknown"

    try:
        probe_face_rgb = _deepface_extract_best_face_rgb(
        probe_input_for_extract,
        save_path=None,
        target_size=FACE_TGT_SIZE
    )

        if img_face is not None:
            ref_face_rgb = _deepface_extract_best_face_rgb(
            img_face,
            save_path=None,
            target_size=FACE_TGT_SIZE
        )
            
        else:
            qprint("[FaceID] Không có img_face (ref) → unknown")

        # 2) Verify (đã align sẵn → detector_backend='skip')
        if (probe_face_rgb is not None) and (ref_face_rgb is not None):
            sim_pct, dist, thr = _verify_faces_rgb(ref_face_rgb, probe_face_rgb)
            # verified = (sim_pct >= FACEID_TRUE_PCT * 100.0) if 0 <= FACEID_TRUE_PCT <= 1 else (sim_pct >= FACEID_TRUE_PCT)
            verified = (dist <= thr)
            qprint(f"[FaceID] Verified={verified} | Similarity={sim_pct:.2f}% | Distance={dist:.4f} | Threshold={thr:.4f}")
            faceid_status = "true" if verified else "unknown"
        else:
            qprint("[FaceID] Không extract được mặt (probe/ref) → unknown")
            faceid_status = "unknown"

    except Exception as e:
        qprint(f"[FaceID] Lỗi verify: {e}")
        faceid_status = "unknown"

    results["faceid"] = faceid_status


    # ==== Helmet (YOLO) ====
    try:
        det = helmet_model(test_image)[0]
        detected = False
        helmet_conf = 0.0
        if det is not None:
            names = det.names
            for bx in det.boxes:
                cls_id = int(bx.cls[0].item())
                cls_name = names[cls_id].lower()
                conf = float(bx.conf[0])
                if "helmet" in cls_name and conf >= THRESH_HELMET_CONF:
                    detected = True
                    helmet_conf = conf
                    break
        results["helmet"] = "pass" if detected else "fail"
        qprint(f"[Helmet Metrics] Confidence: {helmet_conf:.2f}, Threshold: {THRESH_HELMET_CONF}")
        if not detected and "helmet" in test_boxes:
            b = test_boxes["helmet"]
            box_errors.append({"label": "helmet", "box": (b["x1"], b["y1"], b["x2"], b["y2"]), "color": colors["fail"]})
    except Exception as e:
        qprint(f"Helmet error: {e}")
        results["helmet"] = "error"
    # ==== Shirt ====
    if "shirt" in test_crops:
        res_shirt, viz = evaluate_shirt_color_hsv_direct(
            test_crops["shirt"],
            save_path=None,
            return_viz=True,
            verbose=False   # <-- Bật in debug ngay trong hàm
        )
        results["shirt"] = res_shirt

        # In tóm tắt + toạ độ đã map ra ảnh tổng (global)
        try:
            sb = test_boxes["shirt"]
            def to_global(rect):
                x1, y1, x2, y2 = rect
                return (sb["x1"] + x1, sb["y1"] + y1, sb["x1"] + x2, sb["y1"] + y2)

            qprint("[Shirt] ==== SUMMARY (global coords) ====")
            if viz is not None:
                if viz.get("roi_rect"):
                    qprint(" ROI (global):", to_global(viz["roi_rect"]))
                if viz.get("cam_bbox"):
                    qprint(" CAM bbox (global):", to_global(viz["cam_bbox"]))
                if viz.get("blue_band"):
                    qprint(" BLUE band (global):", to_global(viz["blue_band"]))
                if viz.get("blue_bbox"):
                    qprint(" BLUE largest bbox (global):", to_global(viz["blue_bbox"]))
                qprint(f" Flags: cam_ok={viz.get('cam_ok')}, blue_ok={viz.get('blue_ok')}, "
                    f"blue_area_max={viz.get('blue_area_max'):.1f}, blue_area_ratio={viz.get('blue_area_ratio'):.4f}")
            qprint(" Result:", res_shirt.upper())
            qprint("========================================")


        except Exception as e_dbg:
            qprint(f"[Shirt] Debug qprint failed: {e_dbg}")


        # === NEW: dùng YOLO + mask trắng/xám ===
        nt_status, nt_box_in_shirt, nt_meta = detect_nametag_with_model_and_mask(
            test_crops["shirt"], viz,
            det_conf_th=NAMETAG_DET_CONF,
            ratio_thresh=THRESH_NAMETAG_RATIO,
            area_thresh=THRESH_NAMETAG_AREA
        )
        results["nametag"] = nt_status
        qprint(f"[Nametag] status={nt_status} | meta={nt_meta}")

        # VẼ KHUNG XANH KHI PASS
        if nt_status == "pass" and nt_box_in_shirt is not None:
            sb = test_boxes["shirt"]
            (gx1, gy1), (gx2, gy2) = (sb["x1"] + nt_box_in_shirt[0], sb["y1"] + nt_box_in_shirt[1]),                      (sb["x1"] + nt_box_in_shirt[2], sb["y1"] + nt_box_in_shirt[3])
            cv2.rectangle(test_image, (gx1, gy1), (gx2, gy2), (0, 255, 0), 2)
            cv2.putText(test_image, "nametag", (gx1, max(12, gy1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)


    # ==== Gloves (ONE-HAND PASS - chọn bên có area lớn hơn; vẽ FAIL bằng khung CROP) ====
    MIN_HAND_PIXELS = 60
    TIP_FRACTION_Y = 2.0 / 3.0

    def _eval_one_hand(label, idxs):
        """
        Trả (status, dbg, err_list)
        - status: 'pass' / 'fail'
        - dbg:
            - 'effective_area': số pixel hand-mask ∩ crop (dùng so sánh bên trái/phải)
            - 'has_hand': True nếu có đủ landmark tay
            - 'draw': True nếu nên vẽ khung khi FAIL (chỉ vẽ khi có landmark)
            - các số liệu skin_full/tip như trước
        - err_list: (không dùng để vẽ nữa)
        Luật:
        * Không đủ landmark        -> status='fail', draw=False (không vẽ)
        * Không có crop/box        -> status='fail', draw=False
        * overlap == 0 / < MIN     -> status='fail', draw=True  (có landmark)
        * Có tay & không lộ da     -> 'pass'
        * Có tay & lộ da           -> 'fail', draw=True
        """
        err_list = []
        dbg = {"label": label, "effective_area": 0, "has_hand": False, "draw": False}

        # 1) Landmark tay đủ?
        has_hand = hand_has_enough_points(test_landmarks, idxs, vis_thresh=0.40, ratio=0.70)
        dbg["has_hand"] = bool(has_hand)

        # 2) Có crop + box?
        crop = test_crops.get(label)
        if crop is None or crop.size == 0 or label not in test_boxes:
            dbg.update(note="no_crop_or_box", draw=False)
            return "fail", dbg, err_list

        # Nếu KHÔNG có landmark → fail nhưng KHÔNG vẽ
        if not has_hand:
            dbg.update(note="no_landmarks", draw=False)
            return "fail", dbg, err_list

        # 3) Overlap (hand-mask ∩ crop)
        h0, w0 = crop.shape[:2]
        local_hand_mask = hand_mask_local_for_crop(
            test_image.shape, test_boxes[label], hand_mask, mask_shape=crop.shape, tip_offset_y=0
        )
        overlap_pixels_local = int(np.count_nonzero(local_hand_mask))
        dbg["effective_area"] = overlap_pixels_local

        if overlap_pixels_local == 0:
            dbg.update(note="zero_overlap", draw=True)
            return "fail", dbg, err_list
        if overlap_pixels_local < MIN_HAND_PIXELS:
            dbg.update(note="low_hand_overlap", draw=True)
            return "fail", dbg, err_list

        # 4) Kiểm tra lộ da (FULL + TIP) — như trước
        mask_full, hsv_full = make_skin_mask_hsv_ycrcb(crop)
        skin_ratio_full = float(np.count_nonzero(mask_full)) / max(1, mask_full.size)
        median_full = median_hsv_on_mask(hsv_full, mask_full)
        median_is_skin_full = (median_full is not None) and hsv_in_range(median_full, HSV_SKIN_TIGHT)

        tip_y = int(h0 * TIP_FRACTION_Y)
        roi_tip = crop[tip_y:, :] if tip_y < h0 else crop
        mask_tip, hsv_tip = make_skin_mask_hsv_ycrcb(roi_tip)
        skin_ratio_tip = float(np.count_nonzero(mask_tip)) / max(1, mask_tip.size)
        median_tip = median_hsv_on_mask(hsv_tip, mask_tip)
        median_is_skin_tip = (median_tip is not None) and hsv_in_range(median_tip, HSV_SKIN_TIGHT)

        full_is_candidate = (skin_ratio_full >= MIN_SKIN_AREA_GLOVE_FULL) and median_is_skin_full
        tip_is_candidate  = (skin_ratio_tip  >= MIN_SKIN_AREA_GLOVE_TIP ) and median_is_skin_tip

        fail_full = any_overlap_skin_on_hand(
            test_image.shape, test_boxes[label], mask_full, hand_mask, tip_offset_y=0
        ) if full_is_candidate else False
        fail_tip = any_overlap_skin_on_hand(
            test_image.shape, test_boxes[label], mask_tip, hand_mask, tip_offset_y=tip_y
        ) if tip_is_candidate else False

        dbg.update({
            "skin_ratio_full": skin_ratio_full,
            "median_full": None if median_full is None else tuple(int(x) for x in median_full.tolist()),
            "median_full_is_skin": bool(median_is_skin_full),
            "skin_ratio_tip": skin_ratio_tip,
            "median_tip": None if median_tip is None else tuple(int(x) for x in median_tip.tolist()),
            "median_tip_is_skin": bool(median_is_skin_tip),
            "fail_full": bool(fail_full),
            "fail_tip": bool(fail_tip),
        })

        if fail_full or fail_tip:
            dbg["draw"] = True   # có landmark + lộ da → vẽ khung FAIL
            return "fail", dbg, err_list

        return "pass", dbg, err_list


    def _get_area_if_available(status, dbg):
        return int(dbg.get("effective_area", 0))


    # --- Đánh giá 2 tay ---
    l_status, l_dbg, _ = _eval_one_hand("left_glove",  HAND_IDXS["left_glove"])
    r_status, r_dbg, _ = _eval_one_hand("right_glove", HAND_IDXS["right_glove"])
    area_l = _get_area_if_available(l_status, l_dbg)
    area_r = _get_area_if_available(r_status, r_dbg)

    if area_l < 0 and area_r < 0:
        results["glove"] = "fail"
        results["glove_side_used"] = "none"
    else:
        if area_r > area_l:
            use_label, use_status, use_dbg = "right_glove", r_status, r_dbg
        else:
            use_label, use_status, use_dbg = "left_glove",  l_status, l_dbg

        results["glove"] = use_status
        # results["glove_side_used"] = "left" if use_label == "left_glove" else "right"
        # results["glove_left_area"]  = int(max(area_l, 0))
        # results["glove_right_area"] = int(max(area_r, 0))

        # CHỈ vẽ khung fail nếu có landmark tay (use_dbg["draw"] == True)
        if use_status == "fail" and use_dbg.get("draw", False) and use_label in test_boxes:
            b = test_boxes[use_label]
            cv2.rectangle(test_image, (b["x1"], b["y1"]), (b["x2"], b["y2"]), colors["fail"], DRAW_THICK)
            cv2.putText(test_image, "glove: fail", (b["x1"], max(12, b["y1"] - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, TEXT_SCALE, colors["fail"], TEXT_THICK)


        # Không thêm skin-box vào box_errors nữa (đảm bảo chỉ vẽ khung crop khi fail)


        def _fmt_num(x, p=4):
            try:
                return f"{float(x):.{p}f}"
            except Exception:
                return "NA"

        def _print_one(side_label, status, dbg):
            if dbg is None or dbg.get("note") in {"no_crop_or_box"}:
                qprint(f" {side_label}: SKIP ({dbg and dbg.get('note')})")
                return
            area_eff = dbg.get("effective_area")
            skin_full = _fmt_num(dbg.get("skin_ratio_full"), 4)
            fail_full = dbg.get("fail_full")
            fail_tip  = dbg.get("fail_tip")
            qprint(
                f" {side_label}: status={status}, effective_area={area_eff}, "
                f"skin_full={skin_full}, fail_full={fail_full}, fail_tip={fail_tip}"
            )


        _print_one("L", l_status, l_dbg)
        _print_one("R", r_status, r_dbg)
        chosen_side = "left" if use_label == "left_glove" else "right"
        qprint(f"[Glove] area_l={area_l}, area_r={area_r} → chosen={chosen_side} → {results['glove']}")



    face_crop = test_crops.get("face_smile")
    if face_crop is not None:
        smile_result = detect_smile(face_crop)
        results["smile"] = "pass" if smile_result == "smile" else "fail"
    else:
        results["smile"] = "fail"
    # Xử lý img_lower nếu có
    if img_lower is not None:
        # Kiểm tra và resize img_lower_annotated để khớp với chiều rộng của test_image
        shoe_status, pants_status, img_lower_annotated = process_lower_image(img_lower)
        if img_lower_annotated is None or img_lower_annotated.size == 0:
            qprint("[ERROR] img_lower_annotated is None or empty, skipping concatenation")
            results["shoe"] = "fail"
            results["pants"] = "fail"
        else:
            # Đảm bảo img_lower_annotated có cùng chiều rộng với test_image
            target_width = test_image.shape[1]  # Chiều rộng của test_image (1024)
            if img_lower_annotated.shape[1] != target_width:
                # Resize img_lower_annotated để khớp với chiều rộng của test_image
                h, w = img_lower_annotated.shape[:2]
                target_height = int(h * target_width / w)  # Giữ tỉ lệ
                img_lower_annotated = cv2.resize(img_lower_annotated, (target_width, target_height))
                qprint(f"[INFO] Resized img_lower_annotated to width={target_width}, height={target_height}")
            # Kiểm tra loại dữ liệu
            if img_lower_annotated.dtype != test_image.dtype:
                img_lower_annotated = img_lower_annotated.astype(test_image.dtype)
                qprint(f"[INFO] Converted img_lower_annotated dtype to {test_image.dtype}")
            # Ghép ảnh
            try:
                offset_y = test_image.shape[0]
                test_image = cv2.vconcat([test_image, img_lower_annotated])
                results["shoe"] = shoe_status
                results["pants"] = pants_status
            except cv2.error as e:
                qprint(f"[ERROR] Failed to concatenate images: {e}")
                results["shoe"] = "fail"
                results["pants"] = "fail"
    else:
        results["pants"] = "fail"
        results["shoe"] = "fail"
    DRAW_UPPER_CROPS = False  # <- đặt False để không vẽ khung xanh lá

    if DRAW_UPPER_CROPS:
        for label, box in test_boxes.items():
            cv2.rectangle(test_image, (box["x1"], box["y1"]), (box["x2"], box["y2"]), colors["crop"], DRAW_THICK)
            cv2.putText(test_image, f"crop_{label}", (box["x1"], box["y1"] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors["crop"], DRAW_THICK)

    ALLOW_FAIL_DRAW = {"shirt", "helmet", "glove_skin"}
    for err in box_errors:
        if err["label"] in ALLOW_FAIL_DRAW or err["label"].endswith("_skin"):
            cv2.rectangle(test_image, (err["box"][0], err["box"][1]), (err["box"][2], err["box"][3]), colors["fail"], DRAW_THICK)
            tag = err["label"].replace("_skin", "")
            cv2.putText(test_image, f"{tag}: fail", (err["box"][0], err["box"][1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors["fail"], DRAW_THICK)
    # Ẩn các trường debug găng tay khỏi kết quả trả về
    for k in ("glove_left_area", "glove_right_area", "glove_side_used"):
        results.pop(k, None)

    output_path = os.path.join(OUTPUT_FOLDER, "test_result.jpg")
    cv2.imwrite(output_path, test_image)
    return output_path, results