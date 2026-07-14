import threading
import math
import random
import time
import os
from collections import deque, Counter

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

import pygame
from pygame.locals import DOUBLEBUF, OPENGL
from OpenGL.GL import *
from OpenGL.GLU import *

current_gesture = "none"
lock = threading.Lock()
gesture_buffer = deque(maxlen=8)

# Folder tempat script ini berada, supaya path gambar aman
# meskipun script dijalankan dari direktori lain.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------
# HandLandmarker setup (Tasks API)
# ---------------------------------------------------------------------
def create_landmarker():
    base_options = mp_python.BaseOptions(model_asset_path="hand_landmarker.task")
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    return vision.HandLandmarker.create_from_options(options)

def fingers_up(lm, label):
    fingers = []
    if label == "Right":
        fingers.append(lm[4].x < lm[3].x)
    else:
        fingers.append(lm[4].x > lm[3].x)
    for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        fingers.append(lm[tip].y < lm[pip].y)
    return fingers

def detect_gesture(fingers, lm):
    total = sum(fingers)
    if total == 0:
        return "fist"
    if total == 5:
        return "open"

    # Jempol tegak (Thumb Up): Hanya jempol yang keluar
    if fingers[0] and not any(fingers[1:]):
        return "thumb_up"

    # OK Sign: Jempol & telunjuk turun/menekuk, 3 jari lainnya naik
    if not fingers[0] and not fingers[1] and fingers[2] and fingers[3] and fingers[4]:
        return "ok"

    # 3 Jari (Telunjuk + Tengah + Manis naik, jempol & kelingking turun)
    if not fingers[0] and fingers[1] and fingers[2] and fingers[3] and not fingers[4]:
        return "three"

    # 4 Jari (Telunjuk + Tengah + Manis + Kelingking naik, jempol turun)
    if not fingers[0] and fingers[1] and fingers[2] and fingers[3] and fingers[4]:
        return "four"

    # Peace Sign: Telunjuk & tengah naik
    if fingers[1] and fingers[2] and not fingers[3] and not fingers[4]:
        return "peace"

    # Menunjuk (Hanya telunjuk)
    if fingers[1] and not fingers[2] and not fingers[3] and not fingers[4]:
        # Cek arah tunjukan (Sumbu X vs Sumbu Y di layar)
        dx = abs(lm[8].x - lm[6].x)
        dy = abs(lm[8].y - lm[6].y)
        if dx > dy:
            return "point_side"
        else:
            return "point_up"

    return "none"

def camera_thread():
    global current_gesture
    landmarker = create_landmarker()
    cap = cv2.VideoCapture(0)
    start_time = time.time()

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int((time.time() - start_time) * 1000)

        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        gesture = "none"
        if result.hand_landmarks:
            lm = result.hand_landmarks[0]
            label = result.handedness[0][0].category_name
            gesture = detect_gesture(fingers_up(lm, label), lm)

            h, w, _ = frame.shape
            for point in lm:
                cx, cy = int(point.x * w), int(point.y * h)
                cv2.circle(frame, (cx, cy), 3, (0, 255, 0), -1)

        gesture_buffer.append(gesture)
        smoothed = Counter(gesture_buffer).most_common(1)[0][0]

        with lock:
            current_gesture = smoothed

        cv2.putText(frame, f"Gesture: {smoothed}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Camera (preview)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

# ---------------------------------------------------------------------
# Generator bentuk 3D
# ---------------------------------------------------------------------
def heart_points_3d(n=1400, scale=0.13):
    pts = []
    for _ in range(n):
        t = random.uniform(0, 2 * math.pi)
        x = 16 * math.sin(t) ** 3
        y = 13 * math.cos(t) - 5 * math.cos(2*t) - 2 * math.cos(3*t) - math.cos(4*t)
        z = random.uniform(-2.5, 2.5)
        x += random.uniform(-0.7, 0.7)
        y += random.uniform(-0.7, 0.7)
        pts.append((x * scale, y * scale, z * scale))
    return pts

def nebula_points_3d(n=1600, radius=2.4):
    pts = []
    for _ in range(n):
        theta = random.uniform(0, math.pi)
        phi = random.uniform(0, 2 * math.pi)
        r = radius * (random.random() ** 0.5)
        x = r * math.sin(theta) * math.cos(phi)
        y = r * math.sin(theta) * math.sin(phi)
        z = r * math.cos(theta)
        pts.append((x, y, z))
    return pts

def saturn_points_3d(planet_n=700, ring_n=900, planet_r=1.0, ring_r_in=1.5, ring_r_out=2.3):
    pts = []
    for _ in range(planet_n):
        theta = random.uniform(0, math.pi)
        phi = random.uniform(0, 2 * math.pi)
        r = planet_r + random.uniform(-0.04, 0.04)
        x = r * math.sin(theta) * math.cos(phi)
        y = r * math.sin(theta) * math.sin(phi)
        z = r * math.cos(theta)
        pts.append((x, y, z, "planet"))

    tilt = math.radians(20)
    for _ in range(ring_n):
        angle = random.uniform(0, 2 * math.pi)
        r = random.uniform(ring_r_in, ring_r_out)
        x = r * math.cos(angle)
        z = r * math.sin(angle)
        y = random.uniform(-0.03, 0.03)
        y2 = y * math.cos(tilt) - z * math.sin(tilt)
        z2 = y * math.sin(tilt) + z * math.cos(tilt)
        pts.append((x, y2, z2, "ring"))
    return pts

def earth_points_3d(n=1500, r=1.2):
    pts = []
    for _ in range(n):
        theta = random.uniform(0, math.pi)
        phi = random.uniform(0, 2 * math.pi)
        x = r * math.sin(theta) * math.cos(phi)
        y = r * math.sin(theta) * math.sin(phi)
        z = r * math.cos(theta)
        # Warna acak untuk memberi tekstur lautan (biru) dan daratan (hijau)
        color = "blue" if random.random() > 0.35 else "green"
        pts.append((x, y, z, color))
    return pts

def sun_points_3d(n=1800, r=1.1):
    pts = []
    for _ in range(n):
        theta = random.uniform(0, math.pi)
        phi = random.uniform(0, 2 * math.pi)
        is_flare = random.random() > 0.8
        radius = r + random.uniform(0, 0.5) if is_flare else r
        x = radius * math.sin(theta) * math.cos(phi)
        y = radius * math.sin(theta) * math.sin(phi)
        z = radius * math.cos(theta)
        color = "red" if is_flare else "yellow"
        pts.append((x, y, z, color))
    return pts

def moon_points_3d(n=1200, r=1.2):
    pts = []
    while len(pts) < n:
        theta = random.uniform(0, math.pi)
        phi = random.uniform(0, 2 * math.pi)
        x = r * math.sin(theta) * math.cos(phi)
        y = r * math.sin(theta) * math.sin(phi)
        z = r * math.cos(theta)

        # Ciptakan efek sabit dengan memotong bola menggunakan bola lain yang digeser
        cut_x, cut_y, cut_z = x - 0.5, y, z
        dist_to_cut = math.sqrt(cut_x**2 + cut_y**2 + cut_z**2)
        if dist_to_cut > r * 0.85:
            pts.append((x, y, z))
    return pts

def text_points_3d(text="I LOVE UNPRI", scale=0.015, sample_step=2):
    font = cv2.FONT_HERSHEY_DUPLEX
    font_scale, thickness = 3, 4
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    mask = np.zeros((th + 40, tw + 40), dtype=np.uint8)
    cv2.putText(mask, text, (20, th + 10), font, font_scale, 255, thickness, cv2.LINE_AA)

    ys, xs = np.where(mask > 0)
    pts = []
    cx, cy = mask.shape[1] / 2, mask.shape[0] / 2
    for i in range(0, len(xs), sample_step):
        x = (xs[i] - cx) * scale
        y = -(ys[i] - cy) * scale
        z = random.uniform(-0.05, 0.05)
        pts.append((x, y, z))
    return pts

def image_points_3d(path, target_size=2.4, max_points=1800, depth_range=0.15):
    """
    Ubah gambar (PNG, idealnya dengan alpha channel / background transparan)
    menjadi awan partikel 3D. Setiap partikel mengambil warna asli dari
    pixel gambar tersebut, jadi hasilnya otomatis mengikuti warna aslinya.

    - target_size: lebar/tinggi maksimum bentuk di dunia 3D (biar sebanding
      dengan bentuk lain seperti hati, planet, dll).
    - max_points: batas jumlah partikel maksimum. Ini PENTING supaya gambar
      beresolusi besar (misal 3000x2800px) tidak menghasilkan ratusan ribu
      partikel yang bikin render nge-lag / kelihatan "membeku". Titik-titik
      diambil secara acak dari area gambar, bukan berurutan, supaya
      sebarannya tetap merata membentuk siluetnya.
    - depth_range: seberapa "tebal" gambar diberi kedalaman acak di sumbu Z
      supaya tidak terlihat seperti kertas datar.
    """
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Gambar tidak ditemukan: {path}")

    if img.ndim == 3 and img.shape[2] == 4:
        # Ada alpha channel -> pakai itu untuk menentukan area gambar
        alpha = img[:, :, 3]
        mask = alpha > 20
        bgr = img[:, :, :3]
    else:
        # Tidak ada alpha -> tebak warna background dari pojok-pojok gambar
        bgr = img[:, :, :3] if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        h, w = bgr.shape[:2]
        corners = np.array(
            [bgr[0, 0], bgr[0, w - 1], bgr[h - 1, 0], bgr[h - 1, w - 1]],
            dtype=np.float32,
        )
        bg_color = corners.mean(axis=0)
        diff = np.linalg.norm(bgr.astype(np.float32) - bg_color, axis=2)
        mask = diff > 30

    ys, xs = np.where(mask)
    total = len(xs)
    if total == 0:
        return []

    h, w = mask.shape
    cx, cy = w / 2.0, h / 2.0
    scale = target_size / max(w, h)

    # Ambil sampel acak, maksimal `max_points`, tidak peduli seberapa
    # besar resolusi gambarnya -> jumlah partikel selalu terkendali.
    count = min(max_points, total)
    chosen = np.random.choice(total, size=count, replace=False)

    pts = []
    for i in chosen:
        x_px, y_px = int(xs[i]), int(ys[i])
        x = (x_px - cx) * scale
        y = -(y_px - cy) * scale
        z = random.uniform(-depth_range, depth_range)
        b, g, r = bgr[y_px, x_px][0], bgr[y_px, x_px][1], bgr[y_px, x_px][2]
        pts.append((x, y, z, r / 255.0, g / 255.0, b / 255.0))
    return pts

def _safe_image_points(path, **kwargs):
    """Bungkus image_points_3d supaya program tidak crash kalau file belum ada."""
    try:
        pts = image_points_3d(path, **kwargs)
        print(f"[ok] {os.path.basename(path)} -> {len(pts)} partikel")
        return pts
    except Exception as e:
        print(f"[warn] Gagal memuat {path}: {e}")
        return []

# Cache untuk mempercepat render
_shape_cache = {
    "open": nebula_points_3d(),
    "point_side": saturn_points_3d(),
    "point_up": moon_points_3d(),
    "peace": text_points_3d("I LOVE UNPRI"),
    "fist": heart_points_3d(),
    "thumb_up": earth_points_3d(),
    "ok": sun_points_3d(),
    "three": _safe_image_points(
        os.path.join(BASE_DIR, "assets", "logo.jpeg"),
        target_size=2.4, max_points=1800, depth_range=0.15,
    ),
    "four": _safe_image_points(
        os.path.join(BASE_DIR, "assets", "UNPRI.png"),
        target_size=2.6, max_points=1800, depth_range=0.15,
    ),
}

# ---------------------------------------------------------------------
# Render loop
# ---------------------------------------------------------------------
def render_loop():
    pygame.init()
    display = (900, 700)
    pygame.display.set_mode(display, DOUBLEBUF | OPENGL)
    pygame.display.set_caption("3D Hand Particle Effects - Expanded")

    gluPerspective(45, display[0] / display[1], 0.1, 50.0)
    glTranslatef(0.0, 0.0, -6)

    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE)
    glEnable(GL_POINT_SMOOTH)
    glPointSize(3.0)

    angle = 0.0
    clock = pygame.time.Clock()

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False

        with lock:
            gesture = current_gesture

        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glPushMatrix()

        if gesture == "open":
            angle += 0.15
        else:
            angle += 0.6

        glRotatef(angle, 0, 1, 0)

        # Miringkan 23 derajat khusus untuk Bumi, sisanya 15 derajat
        if gesture == "thumb_up":
            glRotatef(23.5, 0, 0, 1)
        else:
            glRotatef(15, 1, 0, 0)

        glBegin(GL_POINTS)

        if gesture == "open":
            glColor4f(0.3, 0.5, 1.0, 0.8)
            for (x, y, z) in _shape_cache["open"]:
                glVertex3f(x, y, z)

        elif gesture == "point_side":
            for (x, y, z, kind) in _shape_cache["point_side"]:
                if kind == "planet":
                    glColor4f(1.0, 0.6, 0.2, 0.9)
                else:
                    glColor4f(1.0, 0.85, 0.4, 0.85)
                glVertex3f(x, y, z)

        elif gesture == "point_up":
            glColor4f(0.85, 0.85, 0.9, 0.9)  # Putih abu-abu (Bulan)
            for (x, y, z) in _shape_cache["point_up"]:
                glVertex3f(x, y, z)

        elif gesture == "peace":
            glColor4f(0.2, 0.7, 1.0, 0.95)
            for (x, y, z) in _shape_cache["peace"]:
                glVertex3f(x, y, z)

        elif gesture == "fist":
            glColor4f(1.0, 0.2, 0.55, 0.9)
            for (x, y, z) in _shape_cache["fist"]:
                glVertex3f(x, y, z)

        elif gesture == "thumb_up":
            for (x, y, z, color) in _shape_cache["thumb_up"]:
                if color == "blue":
                    glColor4f(0.1, 0.4, 1.0, 0.8)  # Biru lautan
                else:
                    glColor4f(0.2, 0.8, 0.2, 0.9)  # Hijau daratan
                glVertex3f(x, y, z)

        elif gesture == "ok":
            for (x, y, z, color) in _shape_cache["ok"]:
                if color == "red":
                    glColor4f(1.0, 0.2, 0.0, 0.8)  # Merah (Flare)
                else:
                    glColor4f(1.0, 0.8, 0.0, 0.9)  # Kuning (Inti)
                glVertex3f(x, y, z)

        elif gesture == "three":
            # Logo (dari assets/logo.jpeg) - warna diambil langsung dari gambar
            for (x, y, z, r, g, b) in _shape_cache["three"]:
                glColor4f(r, g, b, 0.9)
                glVertex3f(x, y, z)

        elif gesture == "four":
            # Logo UNPRI (dari assets/UNPRI.png) - warna diambil langsung dari gambar
            for (x, y, z, r, g, b) in _shape_cache["four"]:
                glColor4f(r, g, b, 0.9)
                glVertex3f(x, y, z)

        glEnd()
        glPopMatrix()

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()

if __name__ == "__main__":
    cam_thread = threading.Thread(target=camera_thread, daemon=True)
    cam_thread.start()
    time.sleep(1)
    render_loop()