import time
import csv
import os
import numpy as np
import cv2
from scipy.optimize import least_squares

import serial
from vmbpy import VmbSystem, PixelFormat, OPENCV_PIXEL_FORMATS   # pip install vmbpy  (Allied Vision resmi Python API'si)

# ================== AYARLAR ==================
PORT = 'COM10'
BAUD = 250000

GRID_SIZE = 7             # 7x7 = 49 nokta
STEP_MM = 13                # Her nokta arasÄ± mesafe (mm)
DWELL_SEC = 3               # Her noktada bekleme (titreÅŸim sÃ¶nsÃ¼n diye)
FEEDRATE = 1050

HOMING_WAIT_SEC = 40

# mm -> derece dÃ¶nÃ¼ÅŸÃ¼m oranlarÄ± (gimbal mekaniÄŸinden / Ã¶lÃ§Ã¼len arcsec tablosundan)
# Teorik: 5mm = 1 derece azimut, 2.5mm = 1 derece elevasyon.
# Kendi arcsec Ã¶lÃ§Ã¼mÃ¼nÃ¼z varsa (Ã¶rn. 2.923 arcsec/step gibi) buradaki
# DEG_PER_MM_X / DEG_PER_MM_Y deÄŸerlerini Ã¶lÃ§Ã¼len efektif deÄŸerle gÃ¼ncelleyin.
DEG_PER_MM_X = 1.0 / 5.0     # azimut
DEG_PER_MM_Y = 1.0 / 2.5     # elevasyon

SAVE_DIR = "grid_49_capture"
# ================================================


# ---------------------------------------------------------------
# GIMBAL (Marlin / G-code) YARDIMCI FONKSÄ°YONLARI
# ---------------------------------------------------------------
def send(ser, cmd):
    ser.write((cmd + '\n').encode())
    ser.flush()


def wait_move_done(ser):
    send(ser, 'M400')


def build_scan_plan(grid_size, step):
    """N x N boustrophedon (Z-tarama) planÄ±. Home (0,0) grid'in TAM MERKEZÄ° olacak
    ÅŸekilde simetrik kurulur: X,Y in [-half, ..., +half]."""
    half = step * (grid_size - 1) / 2.0
    x_positions = [-half + i * step for i in range(grid_size)]
    y_positions = [+half - j * step for j in range(grid_size)]

    plan = []
    current_x, current_y = 0.0, 0.0
    point_no = 1

    for row in range(grid_size):
        y_target = y_positions[row]
        row_x = x_positions if row % 2 == 0 else list(reversed(x_positions))

        for col, x_target in enumerate(row_x):
            dx = x_target - current_x
            dy = (y_target - current_y) if col == 0 else 0.0

            label = f"P{point_no:02d}_{x_target:.1f}_{y_target:.1f}"
            plan.append({"dx": dx, "dy": dy, "label": label,
                         "mm_x": x_target, "mm_y": y_target,
                         "row": row, "col": col})

            current_x += dx
            current_y += dy
            point_no += 1

    return plan


# ---------------------------------------------------------------
# KAMERA (Vimba / vmbpy)
# ---------------------------------------------------------------
class VimbaCamera:
    def __init__(self):
        self._vmb_cm = VmbSystem.get_instance()
        self._vmb_cm.__enter__()
        cams = self._vmb_cm.get_all_cameras()
        if not cams:
            raise RuntimeError("Vimba: hiÃ§bir kamera bulunamadÄ±.")
        self.cam = cams[0]
        self.cam.__enter__()

        supported_formats = self.cam.get_pixel_formats()
        if PixelFormat.Mono8 in supported_formats:
            self.cam.set_pixel_format(PixelFormat.Mono8)
        elif PixelFormat.Mono16 in supported_formats:
            self.cam.set_pixel_format(PixelFormat.Mono16)

    def capture_photo(self):
        frame = self.cam.get_frame()
        if frame.get_pixel_format() not in OPENCV_PIXEL_FORMATS:
            src_fmt = frame.get_pixel_format()
            convertible_formats = src_fmt.get_convertible_formats()

            if PixelFormat.Mono8 in convertible_formats:
                frame = frame.convert_pixel_format(PixelFormat.Mono8)
            elif PixelFormat.Mono16 in convertible_formats:
                frame = frame.convert_pixel_format(PixelFormat.Mono16)
            else:
                raise RuntimeError(
                    f"Kamera piksel formati {src_fmt}; OpenCV uyumlu formata donusturulemiyor."
                )

        img = frame.as_opencv_image()

        # BazÄ± Vimba/vmbpy sÃ¼rÃ¼mlerinde mono gÃ¶rÃ¼ntÃ¼ (H,W,1) ÅŸeklinde,
        # yani ndim==3 ama tek kanallÄ± geliyor. cvtColor sadece gerÃ§ek
        # 3 veya 4 kanallÄ± (BGR/BGRA) gÃ¶rÃ¼ntÃ¼lerde uygulanmalÄ±.
        if img.ndim == 3:
            if img.shape[2] == 1:
                img = img[:, :, 0]           # (H,W,1) -> (H,W)
            elif img.shape[2] in (3, 4):
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        return img

    def close(self):
        try:
            self.cam.__exit__(None, None, None)
        finally:
            self._vmb_cm.__exit__(None, None, None)


# ---------------------------------------------------------------
# LAZER MERKEZÄ° TESPÄ°TÄ° (sub-piksel, aÄŸÄ±rlÄ±klÄ± centroid)
# ---------------------------------------------------------------
def find_laser_centroid(img):
    img_f = img.astype(np.float32)

    _, otsu_mask = cv2.threshold(img.astype(np.uint8), 0, 255,
                                  cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if not np.any(otsu_mask):
        raise RuntimeError("Lazer noktasÄ± bulunamadÄ±.")

    threshold = np.percentile(img_f[otsu_mask > 0], 50)
    mask = img_f >= threshold
    if not np.any(mask):
        raise RuntimeError("Lazer noktasÄ± bulunamadÄ± (eÅŸik Ã¼stÃ¼ piksel yok).")

    ys, xs = np.nonzero(mask)
    weights = img_f[ys, xs]

    xu = float(np.sum(xs * weights) / np.sum(weights))
    yu = float(np.sum(ys * weights) / np.sum(weights))
    return xu, yu


# ---------------------------------------------------------------
# TARAMA YÃœRÃœTME (gimbal hareket + fotoÄŸraf + centroid)
# ---------------------------------------------------------------
def run_scan(ser, camera, plan):
    results = []

    WINDOW_NAME = "Lazer Tarama - Canli Goruntu"
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)   # kullanÄ±cÄ± pencereyi elle boyutlandÄ±rabilir
    cv2.resizeWindow(WINDOW_NAME, 900, 700)

    for step in plan:
        parts = []
        if step["dx"] != 0:
            parts.append(f"X{step['dx']}")
        if step["dy"] != 0:
            parts.append(f"Y{step['dy']}")

        if parts:
            send(ser, "G1 " + " ".join(parts) + f" F{FEEDRATE}")
            wait_move_done(ser)

        print(f"[{step['label']}] mm=({step['mm_x']:.1f},{step['mm_y']:.1f}) "
              f"-> {DWELL_SEC}sn bekleniyor...")
        time.sleep(DWELL_SEC)

        img = camera.capture_photo()
        fname = os.path.join(SAVE_DIR, f"{step['label']}.png")
        cv2.imwrite(fname, img)

        try:
            xu, yu = find_laser_centroid(img)
        except RuntimeError as e:
            print(f"  UYARI: {step['label']} -> {e}")
            xu, yu = float('nan'), float('nan')

        print(f"  -> piksel = ({xu:.2f}, {yu:.2f})")

        # ---- CanlÄ± gÃ¶rÃ¼ntÃ¼ penceresi ----
        display = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
        if not np.isnan(xu):
            cv2.drawMarker(display, (int(round(xu)), int(round(yu))),
                            (0, 0, 255), markerType=cv2.MARKER_CROSS,
                            markerSize=25, thickness=2)
        cv2.putText(display, f"{step['label']}  px=({xu:.1f},{yu:.1f})",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow(WINDOW_NAME, display)
        cv2.waitKey(1)   # pencereyi yenile, bloklamadan devam et
        # ----------------------------------

        results.append({
            **step, "xu": xu, "yu": yu, "image_path": fname,
        })

    cv2.destroyWindow(WINDOW_NAME)
    return results


# ---------------------------------------------------------------
# FÄ°T: fx, fy, cx, cy, k1, k2, p1, p2 (ortak, tek seferde)
# ---------------------------------------------------------------
def project(params, xprime, yprime):
    fx, fy, cx, cy, k1, k2, p1, p2 = params
    r2 = xprime**2 + yprime**2

    x_dist = xprime * (1 + k1*r2 + k2*r2**2) + 2*p1*xprime*yprime + p2*(r2 + 2*xprime**2)
    y_dist = yprime * (1 + k1*r2 + k2*r2**2) + p1*(r2 + 2*yprime**2) + 2*p2*xprime*yprime

    xu = fx * x_dist + cx
    yu = fy * y_dist + cy
    return xu, yu


def fit_camera_params(results):
    valid = [r for r in results if not np.isnan(r["xu"])]
    if len(valid) < 8:
        raise RuntimeError("Fit iÃ§in yeterli geÃ§erli nokta yok (en az 8 gerekir).")

    theta_x = np.array([r["mm_x"] * DEG_PER_MM_X for r in valid])
    theta_y = np.array([r["mm_y"] * DEG_PER_MM_Y for r in valid])
    xprime = np.tan(np.radians(theta_x))
    yprime = np.tan(np.radians(theta_y))

    xu_meas = np.array([r["xu"] for r in valid])
    yu_meas = np.array([r["yu"] for r in valid])

    def residuals(params):
        xu_pred, yu_pred = project(params, xprime, yprime)
        return np.concatenate([xu_meas - xu_pred, yu_meas - yu_pred])

    # Ä°lk kaba tahmin (sensÃ¶r 2048x2048 varsayÄ±mÄ±yla, distorsiyon=0)
    x0 = [2290, 2290, 1024, 1024, 0, 0, 0, 0]

    result = least_squares(residuals, x0, method='lm', max_nfev=20000)
    fx, fy, cx, cy, k1, k2, p1, p2 = result.x

    rms = np.sqrt(np.mean(result.fun**2))
    return {
        "fx": fx, "fy": fy, "cx": cx, "cy": cy,
        "k1": k1, "k2": k2, "p1": p1, "p2": p2,
        "rms_px": rms,
    }


# ---------------------------------------------------------------
# GÃ–RSELLEÅžTÄ°RME: birleÅŸik fotoÄŸraf + barrel/pincushion grid
# ---------------------------------------------------------------
def save_composite(results, img_shape, out_path):
    """TÃ¼m noktalarÄ± tek gÃ¶rÃ¼ntÃ¼de iÅŸaretler ve grid komÅŸularÄ±nÄ± Ã§izgiyle
    birleÅŸtirir -> mesh eÄŸriliÄŸi (barrel/pincushion) gÃ¶zle gÃ¶rÃ¼lÃ¼r hale gelir."""
    composite = np.zeros(img_shape, dtype=np.uint8)
    composite_color = cv2.cvtColor(composite, cv2.COLOR_GRAY2BGR)

    grid_size = max(r["row"] for r in results) + 1
    point_map = {(r["row"], r["col"]): r for r in results}

    # SatÄ±r ve sÃ¼tun komÅŸularÄ±nÄ± Ã§izgiyle baÄŸla (gerÃ§ek/Ã¶lÃ§Ã¼len mesh)
    for r in results:
        if np.isnan(r["xu"]):
            continue
        pt = (int(round(r["xu"])), int(round(r["yu"])))

        for d_row, d_col in [(0, 1), (1, 0)]:
            neighbor = point_map.get((r["row"] + d_row, r["col"] + d_col))
            if neighbor is not None and not np.isnan(neighbor["xu"]):
                pt2 = (int(round(neighbor["xu"])), int(round(neighbor["yu"])))
                cv2.line(composite_color, pt, pt2, (0, 255, 255), 1)

        cv2.drawMarker(composite_color, pt, (0, 0, 255),
                        markerType=cv2.MARKER_CROSS, markerSize=14, thickness=2)

    cv2.imwrite(out_path, composite_color)
    print(f"BirleÅŸik grid gÃ¶rÃ¼ntÃ¼sÃ¼ kaydedildi: {out_path}")


def save_distortion_comparison(results, fit_params, img_shape, out_path):
    """Ã–lÃ§Ã¼len (gerÃ§ek, sarÄ±) mesh ile distorsiyonsuz-ideal (yeÅŸil, dÃ¼z kare) mesh'i
    Ã¼st Ã¼ste Ã§izer. Ã–lÃ§Ã¼len mesh kenarlara doÄŸru Ä°Ã‡E kavis yapÄ±yorsa PINCUSHION,
    DIÅžA kavis yapÄ±yorsa BARREL distorsiyonu demektir."""
    composite = np.zeros(img_shape, dtype=np.uint8)
    composite_color = cv2.cvtColor(composite, cv2.COLOR_GRAY2BGR)

    fx, fy, cx, cy = fit_params["fx"], fit_params["fy"], fit_params["cx"], fit_params["cy"]

    point_map = {(r["row"], r["col"]): r for r in results}

    # --- Ä°deal (distorsiyonsuz) mesh: yeÅŸil, dÃ¼z Ã§izgiler ---
    for r in results:
        theta_x = r["mm_x"] * DEG_PER_MM_X
        theta_y = r["mm_y"] * DEG_PER_MM_Y
        xp, yp = np.tan(np.radians(theta_x)), np.tan(np.radians(theta_y))
        ideal_x = fx * xp + cx
        ideal_y = fy * yp + cy
        r["ideal_pt"] = (int(round(ideal_x)), int(round(ideal_y)))

    for r in results:
        pt = r["ideal_pt"]
        for d_row, d_col in [(0, 1), (1, 0)]:
            neighbor = point_map.get((r["row"] + d_row, r["col"] + d_col))
            if neighbor is not None:
                cv2.line(composite_color, pt, neighbor["ideal_pt"], (0, 255, 0), 1)

    # --- Ã–lÃ§Ã¼len (gerÃ§ek, sarÄ±) mesh ---
    for r in results:
        if np.isnan(r["xu"]):
            continue
        pt = (int(round(r["xu"])), int(round(r["yu"])))
        for d_row, d_col in [(0, 1), (1, 0)]:
            neighbor = point_map.get((r["row"] + d_row, r["col"] + d_col))
            if neighbor is not None and not np.isnan(neighbor["xu"]):
                pt2 = (int(round(neighbor["xu"])), int(round(neighbor["yu"])))
                cv2.line(composite_color, pt, pt2, (0, 255, 255), 1)
        cv2.drawMarker(composite_color, pt, (0, 0, 255),
                        markerType=cv2.MARKER_CROSS, markerSize=10, thickness=1)

    cv2.putText(composite_color, "Yesil=ideal (distorsiyonsuz)  Sari=olcum (gercek)",
                (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    cv2.imwrite(out_path, composite_color)
    print(f"Barrel/pincushion karÅŸÄ±laÅŸtÄ±rma gÃ¶rÃ¼ntÃ¼sÃ¼ kaydedildi: {out_path}")


def save_csv(results, out_path):
    fieldnames = ["label", "mm_x", "mm_y", "row", "col", "xu", "yu", "image_path"]
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in fieldnames})
    print(f"CSV kaydedildi: {out_path}")


# ---------------------------------------------------------------
# ANA PROGRAM
# ---------------------------------------------------------------
def main():
    os.makedirs(SAVE_DIR, exist_ok=True)

    ser = serial.Serial(PORT, BAUD, timeout=1)
    camera = VimbaCamera()

    send(ser, 'M503')
    print(f"Home bekleniyor ({HOMING_WAIT_SEC} sn)...")
    time.sleep(HOMING_WAIT_SEC)
    send(ser, 'G91')

    plan = build_scan_plan(GRID_SIZE, STEP_MM)
    print(f"\n=== {GRID_SIZE}x{GRID_SIZE} tarama baÅŸlÄ±yor ({len(plan)} nokta) ===\n")

    results = run_scan(ser, camera, plan)

    print(f"\n=== Tarama tamamlandÄ±, {len(results)} nokta iÅŸlendi ===\n")

    save_csv(results, os.path.join(SAVE_DIR, "sonuclar.csv"))

    sample_img = camera.capture_photo()
    img_shape = sample_img.shape

    save_composite(results, img_shape, os.path.join(SAVE_DIR, "composite_mesh.png"))

    try:
        fit_params = fit_camera_params(results)

        print("\n=== KALÄ°BRASYON SONUCU ===")
        print(f"fx = {fit_params['fx']:.3f}")
        print(f"fy = {fit_params['fy']:.3f}")
        print(f"cx = {fit_params['cx']:.3f}")
        print(f"cy = {fit_params['cy']:.3f}")
        print(f"k1 = {fit_params['k1']:.6f}")
        print(f"k2 = {fit_params['k2']:.6f}")
        print(f"p1 = {fit_params['p1']:.6f}")
        print(f"p2 = {fit_params['p2']:.6f}")
        print(f"RMS reprojection hatasÄ± = {fit_params['rms_px']:.4f} piksel")

        if fit_params["k1"] < 0:
            print("\nYorum: k1 < 0 -> BARREL (fÄ±Ã§Ä±) distorsiyonu baskÄ±n.")
        elif fit_params["k1"] > 0:
            print("\nYorum: k1 > 0 -> PINCUSHION (yastÄ±k) distorsiyonu baskÄ±n.")

        save_distortion_comparison(results, fit_params, img_shape,
                                    os.path.join(SAVE_DIR, "barrel_pincushion.png"))

        with open(os.path.join(SAVE_DIR, "kalibrasyon_sonuc.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            for k, v in fit_params.items():
                writer.writerow([k, v])

    except RuntimeError as e:
        print(f"\nFit yapÄ±lamadÄ±: {e}")

    send(ser, 'M17')
    send(ser, 'M84 S0')

    print("\nGimbal son konumda bekliyor. Kapatmak iÃ§in CTRL+C.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("KapatÄ±lÄ±yor...")
    finally:
        camera.close()
        ser.close()


if __name__ == "__main__":
    main()
