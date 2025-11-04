# app.py
import os
import re
import uuid
import traceback
from io import BytesIO

from flask import Flask, request, jsonify, send_from_directory, url_for
import numpy as np
import cv2
from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS

from process import run_inference

APP_ROOT = os.path.abspath(os.path.dirname(__file__))
from datetime import datetime
import unicodedata
import string

# Thư mục ghi kết quả; mặc định /app/check (đã được bind-mount ra host)
CHECK_DIR = os.getenv("CHECK_DIR", os.path.join(APP_ROOT, "check"))
os.makedirs(CHECK_DIR, exist_ok=True)

def _slugify(s: str) -> str:
    # bỏ dấu/normalization và chỉ giữ a-z0-9-_
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    allowed = string.ascii_lowercase + string.digits + "-_"
    s = s.lower().replace(".", "-").replace("@", "-at-")
    return "".join(ch if ch in allowed else "-" for ch in s).strip("-") or "user"

def _now_stamp():
    # dùng TZ=Asia/Ho_Chi_Minh đã set trong environment -> datetime.now() sẽ theo local tz của container
    return datetime.now().strftime("%Y%m%d-%H%M%S")


app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False

# ---------- Health ----------
@app.get("/healthz")
@app.get("/health")
def health():
    return jsonify(status="ok")

# ---------- Serve result images ----------
@app.get("/files/<path:filepath>")
def files(filepath: str):
    return send_from_directory(APP_ROOT, filepath, as_attachment=False)

# ---------- Helpers ----------
def _valid_email(s: str) -> bool:
    return bool(s) and (re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", s) is not None)

def _client_ip():
    xff = request.headers.get("X-Forwarded-For", "")
    if xff:
        return xff.split(",")[0].strip()
    return request.remote_addr or "0.0.0.0"

def _exif_gps_from_bytes(img_bytes):
    """
    Trả: {'lat': float, 'lon': float} nếu ảnh có EXIF GPS; ngược lại None.
    Lưu ý: ảnh gửi qua chat app thường bị mất EXIF.
    """
    try:
        im = Image.open(BytesIO(img_bytes))
        exif = im._getexif()
        if not exif:
            return None
        exif_dict = {TAGS.get(k, k): v for k, v in exif.items()}
        gps_info = exif_dict.get('GPSInfo')
        if not gps_info:
            return None
        gps_data = {GPSTAGS.get(k, k): v for k, v in gps_info.items()}

        def _to_deg(value):
            d = float(value[0][0]) / float(value[0][1])
            m = float(value[1][0]) / float(value[1][1])
            s = float(value[2][0]) / float(value[2][1])
            return d + (m / 60.0) + (s / 3600.0)

        lat = lon = None
        if 'GPSLatitude' in gps_data and 'GPSLatitudeRef' in gps_data:
            lat = _to_deg(gps_data['GPSLatitude'])
            if gps_data['GPSLatitudeRef'] in ['S', 's']:
                lat = -lat
        if 'GPSLongitude' in gps_data and 'GPSLongitudeRef' in gps_data:
            lon = _to_deg(gps_data['GPSLongitude'])
            if gps_data['GPSLongitudeRef'] in ['W', 'w']:
                lon = -lon
        if lat is not None and lon is not None:
            return {"lat": float(lat), "lon": float(lon)}
        return None
    except Exception:
        return None

def _decode_image_from_form(file_storage):
    """Đọc file từ form-data -> (img_bgr, raw_bytes, original_filename)"""
    if not file_storage:
        return None, None, None
    data = file_storage.read()
    if not data:
        return None, None, file_storage.filename
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img, data, file_storage.filename
import json
import math

def _parse_location_field(s: str):
    """
    Nhận chuỗi location từ form và trả {"lat": float, "lon": float} hoặc None.
    Hỗ trợ: "lat,lon" | "lat lon" | JSON {"lat":..,"lon":..}
    """
    if not s:
        return None

    # 1) JSON
    try:
        obj = json.loads(s)
        if isinstance(obj, dict) and "lat" in obj and "lon" in obj:
            lat, lon = float(obj["lat"]), float(obj["lon"])
            if math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180:
                return {"lat": lat, "lon": lon}
            return None
    except Exception:
        pass

    # 2) "lat,lon" hoặc "lat lon"
    s2 = s.strip().replace(",", " ")
    parts = [p for p in s2.split() if p]
    if len(parts) == 2:
        try:
            lat, lon = float(parts[0]), float(parts[1])
            if math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180:
                return {"lat": lat, "lon": lon}
        except Exception:
            return None

    return None

# ---------- Inference (JSON) ----------
# ---------- Inference (JSON) ----------
@app.post("/infer")
def infer():
    """
    Form-data BẮT BUỘỘC:
      - email: text
      - upper: file ảnh
    Tuỳ chọn:
      - lower: file ảnh
      - face : file ảnh
      - location: "lat,lon" | "lat lon" | JSON {"lat":..,"lon":..}
    """
    try:
        # 1) Email (bắt buộc)
        email = request.form.get("email", "").strip()
        if not _valid_email(email):
            return jsonify(ok=False, error="Missing or invalid 'email'"), 400

        # 2) Files
        upper_fs = request.files.get("upper")
        lower_fs = request.files.get("lower")
        face_fs  = request.files.get("face")
        if not upper_fs:
            return jsonify(ok=False, error="Missing file field 'upper'"), 400

        # 3) Decode + giữ bytes để đọc EXIF
        img_upper, upper_bytes, upper_name = _decode_image_from_form(upper_fs)
        img_lower, _, lower_name = _decode_image_from_form(lower_fs) if lower_fs else (None, None, None)
        img_face,  _, face_name  = _decode_image_from_form(face_fs)  if face_fs  else (None, None, None)

        if img_upper is None:
            return jsonify(ok=False, error="Cannot decode 'upper' image"), 400

        # 4) Vị trí: ƯU TIÊN location do client gửi (1 biến), sau đó EXIF, cuối cùng IP
        client = {"ip": _client_ip()}
        raw_loc = request.form.get("location", "")
        loc = _parse_location_field(raw_loc)
        if loc:
            client.update(loc)
        else:
            gps = _exif_gps_from_bytes(upper_bytes or b"")
            if gps:
                client.update(gps)

        # 5) Gọi pipeline
        out_path_rel, results = run_inference(img_upper, img_lower=img_lower, img_face=img_face)

        # ==== Đặt tên theo email + timestamp ====
        user_slug = _slugify(email.split("@")[0])
        ts = _now_stamp()
        rand8 = uuid.uuid4().hex[:8]
        new_name = f"{user_slug}_{ts}_{rand8}.jpg"
        out_abs_new = os.path.join(CHECK_DIR, new_name)

        # ==== Lấy ảnh đầu ra về CHECK_DIR ====
        moved = False
        if out_path_rel:
            out_path_rel = out_path_rel.replace("\\", "/").lstrip("/")
            out_abs_old = os.path.join(APP_ROOT, out_path_rel)
            if os.path.isfile(out_abs_old):
                try:
                    # di chuyển để tiết kiệm IO (nếu cùng volume)
                    os.replace(out_abs_old, out_abs_new)
                    moved = True
                except Exception:
                    pass
                if not moved:
                    # fallback: copy bằng cách đọc/ghi
                    img_out = cv2.imread(out_abs_old)
                    if img_out is not None:
                        cv2.imwrite(out_abs_new, img_out)
                        moved = True

        # Nếu pipeline không trả ảnh hợp lệ -> lưu ảnh input cho chắc
        if not moved:
            cv2.imwrite(out_abs_new, img_upper)

        # Đường dẫn tương đối để serve qua /files
        rel_for_files = os.path.relpath(out_abs_new, APP_ROOT).replace("\\", "/")
        file_url = url_for("files", filepath=rel_for_files, _external=True)

        return jsonify(
            ok=True,
            email=email,
            client=client,   # ví dụ: {"lat":..., "lon":..., "ip":"..."}
            inputs={
                "upper": True,
                "lower": img_lower is not None,
                "face":  img_face  is not None,
            },
            results=results or {},
            file_path=rel_for_files,     # ví dụ: "check/nguyen_20251027-101512_ab12cd34.jpg"
            file_url=file_url            # ví dụ: "http://SERVER_IP:5000/files/check/....jpg"
        ), 200

    except Exception as e:
        return jsonify(ok=False, error=str(e), traceback=traceback.format_exc()), 500


# ---------- JSON error handlers ----------
@app.errorhandler(404)
def _404(_):
    return jsonify(ok=False, error="Not Found"), 404

@app.errorhandler(405)
def _405(_):
    return jsonify(ok=False, error="Method Not Allowed"), 405

@app.errorhandler(500)
def _500(_):
    return jsonify(ok=False, error="Internal Server Error"), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")))
