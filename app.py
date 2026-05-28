import os
import socket
import requests
import ipaddress
from werkzeug.middleware.proxy_fix import ProxyFix  # optional; only use in production behind a proxy
from collections import deque
import datetime
import calendar
import time
from flask import Flask, render_template, request, jsonify, redirect, url_for, session
import sqlite3, base64, json
import numpy as np
import cv2
import statistics
from flask import send_from_directory
from random import shuffle
import mediapipe as mp
import face_recognition
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
# NEW: Library for server-side Wi-Fi scanning
import pywifi
from pywifi import const


os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
app = Flask(__name__)
app.secret_key = "super_secret_key"  # change this in production

# Histories for smoothing
yaw_history = deque(maxlen=10)
pitch_history = deque(maxlen=10)
roll_history = deque(maxlen=10)
direction_history = deque(maxlen=5)   # keep it here only once

# ---------- DB Setup ----------
DB_FILE = "attendance.db"

def init_db():
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()

    # Users (students + teachers + admins)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE,
            password TEXT,
            role TEXT CHECK(role IN ('student','teacher','admin')),
            full_name TEXT,
            section TEXT,     -- for students
            roll TEXT,        -- for students
            deptname TEXT,    -- for teachers
            designation TEXT  -- for teachers
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS allowed_ips (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            label TEXT,
            cidr TEXT,
            section TEXT
            )
        """)

    # Attendance records
    cur.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            name TEXT,
            section TEXT,
            roll TEXT,
            timestamp TEXT,
            ip TEXT,
            status TEXT,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
    """)
    
    # New tables for teacher-specific policies
    cur.execute("""
        CREATE TABLE IF NOT EXISTS teacher_allowed_ips (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            teacher_id INTEGER,
            label TEXT,
            cidr TEXT NOT NULL,
            FOREIGN KEY(teacher_id) REFERENCES users(id)
        )
    """)
    
    cur.execute("""
        CREATE TABLE IF NOT EXISTS classroom_wifi_fingerprints (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            teacher_id INTEGER,
            label TEXT,
            bssid TEXT NOT NULL,
            ssid TEXT,
            min_rssi INTEGER,
            max_rssi INTEGER
        )
    """)

    # New table for holidays
    cur.execute("""
        CREATE TABLE IF NOT EXISTS holidays (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            holiday_date TEXT UNIQUE,
            label TEXT
        )
    """)


    conn.commit()
    conn.close()

def ensure_user_columns():
    """Ensure required columns exist in 'users' table."""
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()

    # Get current columns
    cur.execute("PRAGMA table_info(users)")
    cols = {row[1] for row in cur.fetchall()}

    # Define required columns
    required = [
        ("full_name", "TEXT"),
        ("section", "TEXT"),
        ("roll", "TEXT"),
        ("deptname", "TEXT"),
        ("designation", "TEXT"),
        ("enrollment_no", "TEXT"),
        ("registration_no", "TEXT"),
        ("department", "TEXT"),
        ("stream", "TEXT"),          # e.g. CSE, ECE
        ("specialization", "TEXT"),  # e.g. AI/ML, VLSI
        ("year", "TEXT"),
        ("teacher_id", "INTEGER"), # Link student to a teacher/mentor
    ]

    # Add missing ones
    for col, ctype in required:
        if col not in cols:
            try:
                cur.execute(f"ALTER TABLE users ADD COLUMN {col} {ctype}")
            except Exception as e:
                print(f"⚠️ Could not add {col}: {e}")

    conn.commit()
    conn.close()

def ensure_attendance_columns():
    """Add geo and device columns to attendance table if missing."""
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute("PRAGMA table_info(attendance)")
    cols = {row[1] for row in cur.fetchall()}
    to_add = []
    if "ip_hostname" not in cols: to_add.append(("ip_hostname", "TEXT"))
    if "ip_city" not in cols: to_add.append(("ip_city", "TEXT"))
    if "ip_region" not in cols: to_add.append(("ip_region", "TEXT"))
    if "ip_country" not in cols: to_add.append(("ip_country", "TEXT"))
    if "ip_lat" not in cols: to_add.append(("ip_lat", "REAL"))
    if "ip_lon" not in cols: to_add.append(("ip_lon", "REAL"))
    if "ip_provider" not in cols: to_add.append(("ip_provider", "TEXT"))
    if "wifi_ssid" not in cols: to_add.append(("wifi_ssid", "TEXT"))
    if "wifi_bssid" not in cols: to_add.append(("wifi_bssid", "TEXT"))
    if "wifi_rssi" not in cols: to_add.append(("wifi_rssi", "INTEGER"))
    if "local_ip" not in cols: to_add.append(("local_ip", "TEXT"))
    if "validation_notes" not in cols: to_add.append(("validation_notes", "TEXT"))


    for col, ctype in to_add:
        try:
            cur.execute(f"ALTER TABLE attendance ADD COLUMN {col} {ctype}")
        except Exception as e:
            print(f"Could not add attendance column {col}: {e}")
    conn.commit()
    conn.close()

def ensure_wifi_fingerprint_columns():
    """Add max_rssi to classroom_wifi_fingerprints table if missing."""
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute("PRAGMA table_info(classroom_wifi_fingerprints)")
    cols = {row[1] for row in cur.fetchall()}
    if "max_rssi" not in cols:
        try:
            cur.execute("ALTER TABLE classroom_wifi_fingerprints ADD COLUMN max_rssi INTEGER")
            print("Added max_rssi column to classroom_wifi_fingerprints.")
        except Exception as e:
            print(f"Could not add max_rssi column: {e}")
    conn.commit()
    conn.close()

# ---------- Paths ----------
DETECTION_PATH = "detection"
os.makedirs(DETECTION_PATH, exist_ok=True)

def _safe_folder_name(s: str) -> str:
    return "".join(ch for ch in s if ch.isalnum() or ch in ("_", "-", ".")).strip()

def student_folder(full_name: str, section: str, roll: str) -> str:
    base = os.path.join(DETECTION_PATH, "students")
    os.makedirs(base, exist_ok=True)
    folder = f"{_safe_folder_name(roll)}_{_safe_folder_name(section)}_{_safe_folder_name(full_name)}"
    return os.path.join(base, folder)

def teacher_folder(full_name: str, dept: str, designation: str) -> str:
    base = os.path.join(DETECTION_PATH, "teachers")
    os.makedirs(base, exist_ok=True)
    folder = f"{_safe_folder_name(designation)}_{_safe_folder_name(dept)}_{_safe_folder_name(full_name)}"
    return os.path.join(base, folder)

# ---------- Helpers ----------
def decode_image_from_b64(image_b64: str):
    """dataURL -> OpenCV BGR image"""
    if "," in image_b64:
        image_b64 = image_b64.split(",", 1)[1]
    image_data = base64.b64decode(image_b64)
    arr = np.frombuffer(image_data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img

def compute_encodings_for_images(images_b64):
    encs = []
    for img_b64 in images_b64:
        img = decode_image_from_b64(img_b64)
        if img is None:
            continue
        enc = face_recognition.face_encodings(img)
        if enc:
            encs.append(enc[0])
    return encs

def save_encodings(folder: str, encodings: list):
    if not encodings:
        return False
    enc_arr = np.vstack(encodings)  # shape (n, 128)
    np.save(os.path.join(folder, "encodings.npy"), enc_arr)
    return True

def load_all_known_encodings():
    """Return (labels, encodings_arr) for all students and teachers with encodings.npy"""
    labels = []
    all_encs = []
    for subdir in ["students", "teachers"]:
        base = os.path.join(DETECTION_PATH, subdir)
        if not os.path.exists(base):
            continue
        for folder in os.listdir(base):
            fpath = os.path.join(base, folder)
            if not os.path.isdir(fpath):
                continue
            enc_path = os.path.join(fpath, "encodings.npy")
            if os.path.exists(enc_path):
                try:
                    encs = np.load(enc_path)
                    if encs.ndim == 1:
                        encs = encs[None, :]
                    all_encs.append(encs)
                    labels.extend([folder] * encs.shape[0])
                except Exception:
                    continue
    if not all_encs:
        return [], None
    stacked = np.vstack(all_encs)
    return labels, stacked

def recognize_face(image_b64, tolerance=0.5):
    """Recognize against precomputed encodings.npy (fallback to per-image if none)."""
    # Encode captured face
    img = decode_image_from_b64(image_b64)
    if img is None:
        return "NoFace"
    cap_encs = face_recognition.face_encodings(img)
    if not cap_encs:
        return "NoFace"
    captured_encoding = cap_encs[0]

    # Fast path: use encodings.npy
    labels, known_encs = load_all_known_encodings()
    if known_encs is not None and len(labels) == known_encs.shape[0] and known_encs.size > 0:
        distances = face_recognition.face_distance(known_encs, captured_encoding)
        if distances.size > 0:
            idx = int(np.argmin(distances))
            if distances[idx] <= tolerance:
                return labels[idx]
        # fallthrough to slow path if no match

    # Slow path: iterate images in students/*/* and teachers/*/*
    for subdir in ["students", "teachers"]:
        base = os.path.join(DETECTION_PATH, subdir)
        if not os.path.isdir(base):
            continue
        for person_folder in os.listdir(base):
            folder_path = os.path.join(base, person_folder)
            if not os.path.isdir(folder_path):
                continue
            for file in os.listdir(folder_path):
                if file.lower().endswith((".jpg", ".jpeg", ".png")):
                    db_img_path = os.path.join(folder_path, file)
                    try:
                        db_img = face_recognition.load_image_file(db_img_path)
                        db_encs = face_recognition.face_encodings(db_img)
                        if db_encs:
                            match = face_recognition.compare_faces(
                                [db_encs[0]], captured_encoding, tolerance=tolerance
                            )
                            if match[0]:
                                return person_folder  # folder name as label
                    except Exception:
                        continue

    return "Unknown"

def get_client_ip(req):
    """
    Determine the best client IP. Prefer X-Forwarded-For when present (common in reverse-proxy setups).
    Returns the first IP from X-Forwarded-For or X-Real-IP, otherwise request.remote_addr.
    """
    # Common headers that may contain client IP
    xff = req.headers.get("X-Forwarded-For", "")
    if xff:
        # X-Forwarded-For can be a comma-separated list: client, proxy1, proxy2
        ip = xff.split(",")[0].strip()
    else:
        ip = req.headers.get("X-Real-IP") or req.remote_addr or ""
    if ip == "::1":
        ip = "127.0.0.1"
    return ip

def is_private_ip(ip_str):
    try:
        ip_obj = ipaddress.ip_address(ip_str)
        # is_private covers RFC1918; also check loopback/reserved
        return ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_reserved
    except Exception:
        return False

def get_ip_info(ip):
    """
    Return a small dict with hostname and geo info for the given IP.
    Uses ip-api.com (free) — replace with your preferred provider if needed.
    If IP is private/loopback, we return note 'private_ip'.
    """
    info = {"hostname": None, "city": None, "region": None, "country": None,
            "lat": None, "lon": None, "provider": None, "note": None}
    if not ip:
        info["note"] = "no_ip"
        return info

    if is_private_ip(ip):
        info["note"] = "private_ip"
        return info

    # reverse DNS
    try:
        info["hostname"] = socket.gethostbyaddr(ip)[0]
    except Exception:
        info["hostname"] = None

    # Geo lookup (ip-api.com). Small payload, fast, free tier with rate-limit.
    try:
        r = requests.get(
            f"http://ip-api.com/json/{ip}?fields=status,message,country,regionName,city,lat,lon,isp,query",
            timeout=3
        )
        data = r.json()
        if data.get("status") == "success":
            info.update({
                "city": data.get("city"),
                "region": data.get("regionName"),
                "country": data.get("country"),
                "lat": data.get("lat"),
                "lon": data.get("lon"),
                "provider": data.get("isp")
            })
        else:
            info["note"] = data.get("message") or "geo_failed"
    except Exception:
        info["note"] = "geo_exception"
    return info

def ip_matches_cidrs(ip: str, cidrs: list[str]) -> bool:
    """Return True if ip is inside at least one CIDR in cidrs."""
    try:
        ip_obj = ipaddress.ip_address(ip)
    except Exception:
        return False
    for cidr in cidrs:
        try:
            if ip_obj in ipaddress.ip_network(cidr, strict=False):
                return True
        except Exception:
            continue
    return False

def get_policies_for_student(student_id):
    """Fetch all relevant policies for a student."""
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()

    # Get student's section and assigned teacher_id
    cur.execute("SELECT section, teacher_id FROM users WHERE id = ?", (student_id,))
    student_info = cur.fetchone()
    section, teacher_id = student_info if student_info else (None, None)

    # Global IP policies
    cur.execute("SELECT cidr FROM allowed_ips WHERE section IS NULL OR TRIM(section) = ''")
    global_cidrs = [row[0] for row in cur.fetchall()]

    # Section-specific IP policies
    section_cidrs = []
    if section:
        cur.execute("SELECT cidr FROM allowed_ips WHERE section = ?", (section,))
        section_cidrs = [row[0] for row in cur.fetchall()]

    # Teacher-specific IP policies
    teacher_cidrs = []
    if teacher_id:
        cur.execute("SELECT cidr FROM teacher_allowed_ips WHERE teacher_id = ?", (teacher_id,))
        teacher_cidrs = [row[0] for row in cur.fetchall()]

    # Classroom Wi-Fi fingerprints from teacher
    wifi_fingerprints = []
    if teacher_id:
        cur.execute("SELECT bssid, min_rssi, ssid FROM classroom_wifi_fingerprints WHERE teacher_id = ?", (teacher_id,))
        wifi_fingerprints = [{"bssid": r[0], "min_rssi": r[1], "ssid": r[2]} for r in cur.fetchall()]
    
    conn.close()
    
    return {
        "global_cidrs": global_cidrs,
        "section_cidrs": section_cidrs,
        "teacher_cidrs": teacher_cidrs,
        "wifi_fingerprints": wifi_fingerprints
    }


def validate_location_and_wifi(student_id, request_headers, classroom_id=None):
    """
    The new, comprehensive validation logic.
    Returns: (is_valid: bool, reason: str)
    """
    # This function is now more of a fallback, as the primary validation will happen in `check_wifi_strength`.
    # However, we keep the IP logic here for cases where Wi-Fi isn't used.
    
    # Extract data from the native app's custom headers
    public_ip = get_client_ip(request)
    local_ip = request_headers.get("X-Local-IP")
    
    policies = get_policies_for_student(student_id)
    
    # If a classroom was pre-validated, we trust that result and just return OK.
    if classroom_id:
        return True, f"OK (Pre-validated in Classroom ID: {classroom_id})"

    # If no classroom was chosen, fall back to IP-based checks.
    ip_to_check = local_ip or public_ip
    if not ip_to_check:
        return False, "No IP address could be determined."

    # 2. Teacher-specific IP rules
    if policies['teacher_cidrs']:
        if ip_matches_cidrs(ip_to_check, policies['teacher_cidrs']):
            return True, "OK (Teacher IP Policy)"
        else:
            return False, "IP not in allowed range set by your teacher."

    # 3. Section-specific IP rules
    if policies['section_cidrs']:
        if ip_matches_cidrs(ip_to_check, policies['section_cidrs']):
            return True, "OK (Section IP Policy)"
        else:
            return False, "IP not in allowed range for your section."

    # 4. Global IP rules
    if policies['global_cidrs']:
        if ip_matches_cidrs(ip_to_check, policies['global_cidrs']):
            return True, "OK (Global IP Policy)"
        else:
            return False, "IP not in allowed global range."

    # 5. No policies configured
    return True, "OK (No location policies configured)"


# ---------- Auth & Pages ----------
@app.route("/")
def home():
    #run_daily_absentee_check()
    if "user" in session:
        if session.get("role") == "admin":
            return redirect(url_for("admin_dashboard"))
        elif session.get("role") == "student":
            return redirect(url_for("student_dashboard"))
        elif session.get("role") == "teacher":
            return redirect(url_for("teacher_dashboard"))
    # no redirect, just render login/signup page
    return render_template("index.html")

# --- Sign Up (Student) ---
@app.route("/student_register", methods=["POST"])
def student_register():
    data = request.get_json(force=True)
    required = ["username", "password", "full_name", "section", "roll", "images",
                "enrollment_no", "registration_no", "department", "year"]

    for k in required:
        if k not in data:
            return jsonify({"error": f"Missing field: {k}"}), 400

    username = data["username"].strip()
    password = data["password"].strip()
    full_name = data["full_name"].strip()
    section = data["section"].strip()
    roll = data["roll"].strip()
    enrollment_no = data.get("enrollment_no", "").strip()
    registration_no = data.get("registration_no", "").strip()
    department = data.get("department", "").strip()
    year = data.get("year", "").strip()
    profile_pic_b64 = data.get("profile_pic")
    images = data["images"]

    if not images or not isinstance(images, list):
        return jsonify({"error": "images must be a non-empty list"}), 400

    # ✅ Only store basic fields in DB
    try:
        conn = sqlite3.connect(DB_FILE)
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO users
            (username, password, role, full_name, section, roll,
             enrollment_no, registration_no, department, year)
            VALUES (?,?,?,?,?,?,?,?,?,?)
        """, (username, password, "student", full_name, section, roll,
              enrollment_no, registration_no, department, data["year"]))

        conn.commit()
        user_id = cur.lastrowid
        conn.close()
    except sqlite3.IntegrityError:
        return jsonify({"error": "Username already exists"}), 400

    # ✅ Save student folder
    folder = student_folder(full_name, section, roll)
    os.makedirs(folder, exist_ok=True)

    # Save enrollment images
    saved = 0
    decoded_imgs = []
    for i, img_b64 in enumerate(images, 1):
        img = decode_image_from_b64(img_b64)
        if img is None:
            continue
        out = os.path.join(folder, f"enroll_{i:02d}.jpg")
        cv2.imwrite(out, img)
        decoded_imgs.append(img)
        saved += 1

    # Save encodings
    encs = compute_encodings_for_images(images)
    enc_saved = save_encodings(folder, encs)


    # ✅ Save profile picture if uploaded
    if profile_pic_b64:
        profile_img = decode_image_from_b64(profile_pic_b64)
        if profile_img is not None:
            cv2.imwrite(os.path.join(folder, "profile.jpg"), profile_img)

    # Auto-login new student
    session["user"] = user_id
    session["role"] = "student"
    
    return jsonify({
        "message": "Registration successful. Images + details.txt saved.",
        "images_saved": saved,
        "encodings_saved": bool(enc_saved),
        "folder": folder
    })

# --- Signup (Teacher) ---
@app.route("/teacher_register", methods=["POST"])
def teacher_register():
    data = request.get_json(force=True)
    required = ["username", "password", "full_name", "deptname", "designation", "images"]
    for k in required:
        if k not in data:
            return jsonify({"error": f"Missing field: {k}"}), 400

    username = data["username"].strip()
    password = data["password"].strip()
    full_name = data["full_name"].strip()
    dept = data["deptname"].strip()
    desig = data["designation"].strip()
    images = data["images"]

    if not images or not isinstance(images, list):
        return jsonify({"error": "images must be a non-empty list"}), 400

    # DB insert
    try:
        with sqlite3.connect(DB_FILE, timeout=10, check_same_thread=False) as conn:
            cur = conn.cursor()
            cur.execute(
                "INSERT INTO users (username, password, role, full_name, deptname, designation) VALUES (?,?,?,?,?,?)",
                (username, password, "teacher", full_name, dept, desig)
            )
            user_id = cur.lastrowid
            conn.commit()
    except sqlite3.IntegrityError:
        return jsonify({"error": "Username already exists"}), 400
    except Exception as e:
        return jsonify({"error": f"DB error: {str(e)}"}), 500

    # Save images
    folder = teacher_folder(full_name, dept, desig)
    os.makedirs(folder, exist_ok=True)

    decoded_imgs = []
    saved = 0
    for i, img_b64 in enumerate(images, 1):
        img = decode_image_from_b64(img_b64)
        if img is None:
            continue
        out = os.path.join(folder, f"enroll_{i:02d}.jpg")
        cv2.imwrite(out, img)
        decoded_imgs.append(img)
        saved += 1

    # Compute encodings from decoded BGR images -> RGB
    encs = []
    for im in decoded_imgs:
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        # locations optional but improves reliability
        boxes = face_recognition.face_locations(rgb, model="hog")
        enc_vecs = face_recognition.face_encodings(rgb, boxes)
        if enc_vecs:
            encs.append(enc_vecs[0])

    if not encs:
        # cleanup: remove folder + rollback user record to avoid orphan
        try:
            import shutil
            shutil.rmtree(folder, ignore_errors=True)
            with sqlite3.connect(DB_FILE, timeout=10, check_same_thread=False) as conn:
                cur = conn.cursor()
                cur.execute("DELETE FROM users WHERE id=?", (user_id,))
                conn.commit()
        except Exception:
            pass
        return jsonify({"error": "No face detected in enrollment images. Please retry with clear lighting."}), 400

    enc_saved = save_encodings(folder, encs)

    # Auto-login teacher
    session["user"] = user_id
    session["role"] = "teacher"

    return jsonify({
        "message": "Teacher registration successful.",
        "images_saved": saved,
        "encodings_saved": bool(enc_saved),
        "label": os.path.basename(folder)
    })

@app.route("/teacher_login", methods=["POST"])
def teacher_login():
    data = request.get_json(force=True)
    username = data.get("username")
    password = data.get("password")
    img_b64  = data.get("image")

    if not username or not password or not img_b64:
        return jsonify({"error": "Missing fields"}), 400

    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute(
        "SELECT id, full_name, deptname, designation FROM users WHERE username=? AND password=? AND role='teacher'",
        (username, password)
    )
    row = cur.fetchone()
    conn.close()
    if not row:
        return jsonify({"error": "Invalid credentials"}), 401

    user_id, full_name, dept, desig = row

    who = recognize_face(img_b64, tolerance=0.5)
    if who in ("NoFace", "Unknown"):
        return jsonify({"error": "Face not recognized"}), 400

    # expected label equals teacher folder name
    expected_label = os.path.basename(teacher_folder(full_name, dept, desig))
    if who != expected_label:
        return jsonify({"error": "Face does not match this teacher"}), 400

    session["user"] = user_id
    session["role"] = "teacher"
    return jsonify({"message": f"Welcome {full_name} ({dept}, {desig})", "role": "teacher"})

@app.route("/student_login", methods=["POST"])
def student_login():
    data = request.json
    username, password = data.get("username"), data.get("password")
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute("SELECT id, role FROM users WHERE username=? AND password=?", (username, password))
    row = cur.fetchone()
    conn.close()
    if row:
        session["user"] = row[0]
        session["role"] = row[1]
        return jsonify({"message": f"Login successful as {row[1]}"})
    return jsonify({"error": "Invalid credentials"}), 401

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("home"))

@app.route("/current_user")
def current_user():
    if "user" not in session:
        return jsonify({"logged_in": False})
    return jsonify({
        "logged_in": True,
        "user_id": session["user"],
        "role": session.get("role")
    })

# New endpoint to get the current user's full details
@app.route("/current_user_details")
def current_user_details():
    if "user" not in session:
        return jsonify({"error": "Unauthorized"}), 403

    user_id = session["user"]
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()

    cur.execute("SELECT id, username, full_name, section, roll, enrollment_no, registration_no, department, year FROM users WHERE id=?", (user_id,))
    student = cur.fetchone()
    if not student:
        conn.close()
        return jsonify({"error": "Student not found"}), 404

    student_details = {
        "id": student[0],
        "username": student[1],
        "full_name": student[2],
        "section": student[3],
        "roll": student[4],
        "enrollment_no": student[5],
        "registration_no": student[6],
        "department": student[7],
        "year": student[8],
        "profile_pic": f"/static/students/{os.path.basename(student_folder(student[2], student[3], student[4]))}/profile.jpg"
    }
    conn.close()
    return jsonify(student_details)


# --- Student Dashboard ---
@app.route("/student")
def student_dashboard():
    if "role" in session and session["role"] == "student":
        return render_template("index.html")
    return render_template("index.html")

@app.route("/admin")
def admin_dashboard():
    if "role" in session and session["role"] == "admin":
        return render_template("index.html")
    return render_template("index.html")

@app.route("/teacher_dashboard")
def teacher_dashboard():
    if "role" in session and session["role"] == "teacher":
        return render_template("index.html")
    return render_template("index.html")

@app.route("/get_students")
def get_students():
    """
    Returns hierarchical student data:
    Department -> Year -> Section -> [ {name, roll, profile} ... ]
    Data is read from the users DB (role='student'). Profile image is taken
    from DETECTION_PATH/students/<sanitized_roll>_<section>_<name>/profile.jpg
    if present; otherwise /static/default.jpg is used.
    """
    hierarchy = {}

    try:
        conn = sqlite3.connect(DB_FILE)
        cur = conn.cursor()
        # Use COALESCE to handle either 'department' or 'deptname' columns if present
        cur.execute("""
            SELECT id, full_name, section, roll, COALESCE(department, deptname, '') AS department, year
            FROM users
            WHERE role = 'student'
            ORDER BY department, year, section, roll
        """)
        rows = cur.fetchall()
    except Exception as e:
        print("get_students DB error:", e)
        try:
            conn.close()
        except:
            pass
        return jsonify(hierarchy)

    conn.close()
    
    # NEW logic for building the nested dictionary
    for user_id, full_name, section, roll, department, year in rows:
        department_key = (department or "").strip() or "UnknownDept"
        year_key = str(year).strip() if year not in (None, "") else "UnknownYear"
        section_key = (section or "").strip() or "UnknownSection"

        if department_key not in hierarchy:
            hierarchy[department_key] = {}
        if year_key not in hierarchy[department_key]:
            hierarchy[department_key][year_key] = {}
        if section_key not in hierarchy[department_key][year_key]:
            hierarchy[department_key][year_key][section_key] = []

        folder_path = student_folder(full_name, section, roll)
        folder_name = os.path.basename(folder_path)
        profile_file = os.path.join(folder_path, "profile.jpg")
        # CORRECTED URL: Use the route that serves files from the 'detection' folder
        profile_url = f"/static/students/{folder_name}/profile.jpg" if os.path.exists(profile_file) else "/static/default.jpg"

        hierarchy[department_key][year_key][section_key].append({
            "id": user_id,
            "name": full_name or folder_name,
            "roll": roll or "-",
            "profile": profile_url
        })
    return jsonify(hierarchy)

# --- Admin policy endpoints (simple JSON CRUD) ---

@app.route("/teacher/classes")
def teacher_classes():
    if "role" not in session or session["role"] != "teacher":
        return jsonify({"error": "Unauthorized"}), 403

    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute("""
        SELECT DISTINCT stream, specialization, year, section
        FROM users
        WHERE role='student'
        ORDER BY stream, year, section
    """)
    rows = cur.fetchall()
    conn.close()

    classes = []
    for s, spec, y, sec in rows:
        if not s: s = "UnknownStream"
        if not spec: spec = "General"
        if not y: y = "Year?"
        if not sec: sec = "-"
        classes.append(f"{s} ({spec}) {y} Sec {sec}")

    return jsonify(classes)

@app.route("/admin/allowed_ips", methods=["GET", "POST", "DELETE"])
def admin_allowed_ips():
    if "role" not in session or session["role"] != "admin":
        return jsonify({"error": "Unauthorized"}), 403

    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()

    if request.method == "GET":
        cur.execute("SELECT id, label, cidr, section FROM allowed_ips ORDER BY id DESC")
        rows = cur.fetchall()
        conn.close()
        return jsonify([{"id": r[0], "label": r[1], "cidr": r[2], "section": r[3]} for r in rows])

    elif request.method == "POST":
        data = request.get_json(force=True)
        label = data.get("label")
        cidr = data.get("cidr")
        section = data.get("section")  # may be None / "" for global
        if not cidr:
            conn.close()
            return jsonify({"error": "cidr required"}), 400
        cur.execute("INSERT INTO allowed_ips (label, cidr, section) VALUES (?,?,?)", (label, cidr, section))
        conn.commit()
        new_id = cur.lastrowid
        conn.close()
        return jsonify({"message": "added", "id": new_id})

    elif request.method == "DELETE":
        data = request.get_json(force=True)
        rid = data.get("id")
        if not rid:
            conn.close()
            return jsonify({"error": "id required"}), 400
        cur.execute("DELETE FROM allowed_ips WHERE id=?", (rid,))
        conn.commit()
        conn.close()
        return jsonify({"message": "deleted"})

# --- NEW: Teacher policy management endpoints ---

@app.route("/teacher/allowed_ips", methods=["GET", "POST", "DELETE"])
def teacher_allowed_ips():
    if session.get("role") != "teacher":
        return jsonify({"error": "Unauthorized"}), 403
    teacher_id = session["user"]
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()

    if request.method == "GET":
        cur.execute("SELECT id, label, cidr FROM teacher_allowed_ips WHERE teacher_id=?", (teacher_id,))
        return jsonify([{"id": r[0], "label": r[1], "cidr": r[2]} for r in cur.fetchall()])
    
    data = request.get_json(force=True)
    if request.method == "POST":
        cur.execute("INSERT INTO teacher_allowed_ips (teacher_id, label, cidr) VALUES (?,?,?)",
                    (teacher_id, data.get("label"), data.get("cidr")))
        conn.commit()
        return jsonify({"message": "IP rule added", "id": cur.lastrowid})
    
    if request.method == "DELETE":
        cur.execute("DELETE FROM teacher_allowed_ips WHERE id=? AND teacher_id=?", (data.get("id"), teacher_id))
        conn.commit()
        return jsonify({"message": "IP rule deleted"})

@app.route("/teacher/wifi_fingerprints", methods=["GET", "POST", "DELETE"])
def teacher_wifi_fingerprints():
    if session.get("role") != "teacher":
        return jsonify({"error": "Unauthorized"}), 403
    teacher_id = session["user"]
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()

    if request.method == "GET":
        cur.execute("SELECT id, label, bssid, ssid, min_rssi, max_rssi FROM classroom_wifi_fingerprints WHERE teacher_id=?", (teacher_id,))
        return jsonify([{"id": r[0], "label": r[1], "bssid": r[2], "ssid": r[3], "min_rssi": r[4], "max_rssi": r[5]} for r in cur.fetchall()])
    
    data = request.get_json(force=True)
    if request.method == "POST":
        # Capture from teacher's client, which would send its own BSSID/RSSI
        cur.execute("INSERT INTO classroom_wifi_fingerprints (teacher_id, label, bssid, ssid, min_rssi, max_rssi) VALUES (?,?,?,?,?,?)",
                    (teacher_id, data.get("label"), data.get("bssid"), data.get("ssid"), data.get("min_rssi"), data.get("max_rssi")))
        conn.commit()
        return jsonify({"message": "Wi-Fi fingerprint saved", "id": cur.lastrowid})
    
    if request.method == "DELETE":
        cur.execute("DELETE FROM classroom_wifi_fingerprints WHERE id=? AND teacher_id=?", (data.get("id"), teacher_id))
        conn.commit()
        return jsonify({"message": "Wi-Fi fingerprint deleted"})

# NEW: Server-side Wi-Fi Scan Endpoint
@app.route("/api/server_wifi_scan", methods=["GET"])
def server_wifi_scan():
    """
    Scans for Wi-Fi networks using the SERVER's wireless interface.
    NOTE: This will only work if the server running this code has a Wi-Fi card
    and is physically located in the area you want to scan. It CANNOT scan
    the Wi-Fi networks near the user's web browser.
    """
    if session.get("role") not in ['teacher', 'student']:
        return jsonify({"error": "Unauthorized"}), 403

    try:
        wifi = pywifi.PyWiFi()
        iface = wifi.interfaces()[0]  # Use the first wireless interface

        iface.scan()
        time.sleep(5)  # Wait for scan to complete
        results = iface.scan_results()

        networks = []
        for profile in results:
            networks.append({
                "ssid": profile.ssid,
                "bssid": profile.bssid,
                "signal": profile.signal # Signal strength in dBm
            })
        
        return jsonify({
            "success": True,
            "networks": networks,
            "message": f"Scan successful from server interface '{iface.name()}'."
        })

    except Exception as e:
        return jsonify({
            "success": False,
            "error": "Failed to perform server-side Wi-Fi scan.",
            "details": str(e),
            "message": "This feature requires a Wi-Fi enabled server running Linux/Windows and may need administrator privileges."
        }), 500


# ----- NEW ENDPOINTS FOR CLASSROOM FEATURE -----

@app.route("/api/classrooms", methods=["GET"])
def get_classrooms():
    if "user" not in session:
        return jsonify({"error": "Unauthorized"}), 403
    
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    # Fetch all unique classrooms that have a Wi-Fi fingerprint
    cur.execute("SELECT id, label FROM classroom_wifi_fingerprints ORDER BY label")
    classrooms = [{"id": r[0], "label": r[1]} for r in cur.fetchall()]
    conn.close()
    return jsonify(classrooms)

@app.route("/api/check_wifi_strength", methods=["POST"])
def check_wifi_strength():
    if "user" not in session or session.get("role") != "student":
        return jsonify({"error": "Unauthorized"}), 403

    data = request.get_json(force=True)
    classroom_id = data.get("classroom_id")
    if not classroom_id:
        return jsonify({"error": "Classroom ID is required"}), 400

    # 1. Get the classroom policy from the DB
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute("SELECT bssid, min_rssi, max_rssi, label FROM classroom_wifi_fingerprints WHERE id = ?", (classroom_id,))
    policy = cur.fetchone()
    conn.close()

    if not policy:
        return jsonify({"success": False, "message": "Selected classroom policy not found."})
    
    policy_bssid, policy_min_rssi, policy_max_rssi, policy_label = policy

    # 2. Perform a server-side Wi-Fi scan
    try:
        wifi = pywifi.PyWiFi()
        iface = wifi.interfaces()[0]
        iface.scan()
        time.sleep(5)  # Wait for scan to complete
        scan_results = iface.scan_results()
    except Exception as e:
        return jsonify({
            "success": False,
            "message": "Failed to perform Wi-Fi scan on server. Check server hardware/permissions.",
            "details": str(e)
        })

    # 3. Find the target network in the scan results
    found_network = None
    for profile in scan_results:
        if profile.bssid.lower() == policy_bssid.lower():
            found_network = profile
            break
    
    if not found_network:
        return jsonify({"success": False, "message": f"Classroom Wi-Fi '{policy_label}' not detected by the server."})

    # 4. Compare the detected signal strength (RSSI) with the policy range
    detected_rssi = found_network.signal
    
    if not (policy_min_rssi <= detected_rssi <= policy_max_rssi):
        return jsonify({"success": False, "message": f"Signal {detected_rssi}dBm is outside required range [{policy_min_rssi}, {policy_max_rssi}]dBm."})

    # 5. If everything matches, return success
    return jsonify({"success": True, "message": f"Connection to '{policy_label}' verified. You may proceed."})

# ---------------------------------------------


@app.route("/student_details/<folder>")
def student_details(folder):
    base = os.path.join(DETECTION_PATH, "students", folder)
    details_file = os.path.join(base, "details.txt")
    details = {}

    if os.path.exists(details_file):
        try:
            with open(details_file, "r", encoding="utf-8") as f:
                for line in f:
                    if ":" not in line:
                        continue
                    k, v = line.split(":", 1)
                    details[k.strip().lower()] = v.strip()
        except Exception:
            pass

    # ensure defaults
    result = {
        "full_name": details.get("full name") or details.get("full_name") or details.get("name") or folder,
        "roll": details.get("roll") or "-",
        "section": details.get("section") or "-",
        "department": details.get("department") or "",
        #"specialization": details.get("specialization") or "",
        "year": details.get("year") or "",
        "enrollment": details.get("enrollment no") or "",
        "registration": details.get("registration no") or ""
    }

    return jsonify(result)

# ---------- Live Verification Flow (challenge steps) ----------

ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT"]
direction_history = deque(maxlen=5)

mp_face_mesh = mp.solutions.face_mesh.FaceMesh(
    static_image_mode=False,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# --- paste/replace detect_direction ---

def _wrap180(a: float) -> float:
    """Map any angle to [-180, 180)."""
    return ((a + 180.0) % 360.0) - 180.0

def _normalize_euler(pitch: float, yaw: float, roll: float):
    """
    Normalize Euler angles:
      yaw   ∈ [-180, 180)  (left -, right +)
      pitch ∈ [-90,  90]   (down -, up +)
      roll  ∈ [-180, 180)
    """
    yaw = _wrap180(yaw)
    roll = _wrap180(roll)

    # Keep pitch consistent without collapsing it to 0
    pitch = _wrap180(pitch)

    # If pitch is upside-down (~>90 or <-90), map it into [-90, 90]
    if pitch > 90.0:
        pitch = 180.0 - pitch
    elif pitch < -90.0:
        pitch = -180.0 - pitch

    return float(pitch), float(yaw), float(roll)

def detect_direction(image_b64):
    """
    Returns dict:
      {
        "direction": "LEFT"/"RIGHT"/"UP"/"DOWN"/"STRAIGHT"/"NOFACE"/"ERROR",
        "yaw": float or None,    # degrees (normalized)
        "pitch": float or None,  # degrees (normalized)
        "roll": float or None,
        "confirmed": bool
      }
    """
    try:
        img = decode_image_from_b64(image_b64)
        if img is None:
            return {"direction": "NOFACE", "yaw": None, "pitch": None, "roll": None, "confirmed": False}

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = mp_face_mesh.process(rgb)
        if not results.multi_face_landmarks:
            return {"direction": "NOFACE", "yaw": None, "pitch": None, "roll": None, "confirmed": False}

        h, w, _ = img.shape
        face_landmarks = results.multi_face_landmarks[0]

        landmark_ids = {
            "nose_tip": 1, "chin": 152, "left_eye": 33, "right_eye": 263,
            "left_mouth": 61, "right_mouth": 291
        }
        image_points = np.array([
            [face_landmarks.landmark[landmark_ids["nose_tip"]].x * w,
             face_landmarks.landmark[landmark_ids["nose_tip"]].y * h],
            [face_landmarks.landmark[landmark_ids["chin"]].x * w,
             face_landmarks.landmark[landmark_ids["chin"]].y * h],
            [face_landmarks.landmark[landmark_ids["left_eye"]].x * w,
             face_landmarks.landmark[landmark_ids["left_eye"]].y * h],
            [face_landmarks.landmark[landmark_ids["right_eye"]].x * w,
             face_landmarks.landmark[landmark_ids["right_eye"]].y * h],
            [face_landmarks.landmark[landmark_ids["left_mouth"]].x * w,
             face_landmarks.landmark[landmark_ids["left_mouth"]].y * h],
            [face_landmarks.landmark[landmark_ids["right_mouth"]].x * w,
             face_landmarks.landmark[landmark_ids["right_mouth"]].y * h],
        ], dtype="double")

        model_points = np.array([
            (0.0, 0.0, 0.0),
            (0.0, -63.6, -12.5),
            (-43.3, 32.7, -26.0),
            (43.3, 32.7, -26.0),
            (-28.9, -28.9, -24.1),
            (28.9, -28.9, -24.1)
        ])

        focal_length = w
        cam_matrix = np.array([[focal_length, 0, w/2],
                               [0, focal_length, h/2],
                               [0, 0, 1]], dtype="double")
        dist_coeffs = np.zeros((4, 1))
        success, rvec, tvec = cv2.solvePnP(model_points, image_points, cam_matrix, dist_coeffs,
                                           flags=cv2.SOLVEPNP_ITERATIVE)
        if not success:
            return {"direction": "NOFACE", "yaw": None, "pitch": None, "roll": None, "confirmed": False}

        rmat, _ = cv2.Rodrigues(rvec)
        proj = np.hstack((rmat, tvec))
        _, _, _, _, _, _, euler = cv2.decomposeProjectionMatrix(proj)
        euler = np.squeeze(euler)
        raw_pitch, raw_yaw, raw_roll = float(euler[0]), float(euler[1]), float(euler[2])
        # print("RAW:", raw_pitch, raw_yaw, raw_roll)

        # ---- Normalize angles ----
        pitch, yaw, roll = _normalize_euler(raw_pitch, raw_yaw, raw_roll)

        # ---- Smooth with short median ----
        yaw_history.append(yaw)
        pitch_history.append(pitch)
        roll_history.append(roll)
        smooth_yaw = float(np.median(tuple(yaw_history)))
        smooth_pitch = float(np.median(tuple(pitch_history)))
        smooth_roll = float(np.median(tuple(roll_history)))

        # ---- Thresholds (no deadzone) ----
        YAW_THRESHOLD = 15.0
        PITCH_UP = 10.0
        PITCH_DOWN = 10.0
        STRONG_YAW = 28.0
        STRONG_PITCH = 22.0

        # Directly use smoothed values
        y = smooth_yaw
        p = smooth_pitch

        # Raw direction decision
        if y > YAW_THRESHOLD:
            raw_dir = "RIGHT"
        elif y < -YAW_THRESHOLD:
            raw_dir = "LEFT"
        elif p > PITCH_UP:
            raw_dir = "UP"
        elif p < -PITCH_DOWN:
            raw_dir = "DOWN"
        else:
            raw_dir = "STRAIGHT"

        # Strong instant confirmations
        if y > STRONG_YAW:
            final_dir, confirmed = "RIGHT", True
        elif y < -STRONG_YAW:
            final_dir, confirmed = "LEFT", True
        elif p > STRONG_PITCH:
            final_dir, confirmed = "UP", True
        elif p < -STRONG_PITCH:
            final_dir, confirmed = "DOWN", True
        else:
            # Majority over recent frames
            direction_history.append(raw_dir)
            final_dir = max(set(direction_history), key=direction_history.count)
            confirmed = (direction_history.count(final_dir) >= 4 and final_dir != "STRAIGHT")

        return {
            "direction": final_dir,
            "yaw": round(smooth_yaw, 2),
            "pitch": round(smooth_pitch, 2),
            "roll": round(smooth_roll, 2),
            "confirmed": bool(confirmed)
        }
    except Exception as e:
        return {"direction": "ERROR", "yaw": None, "pitch": None, "roll": None,
                "confirmed": False, "error": str(e)}

# --- replace verify_step route with below ---
wrong_start_time = None
step_cooldown_until = 0
FAIL_WINDOW = 9.0   # seconds before failing (set between 8–10)

@app.route("/verify_step", methods=["POST"])
def verify_step():
    global wrong_start_time, step_cooldown_until

    challenge = session.get("challenge")
    current_step = session.get("challenge_index", 0)

    if not challenge or current_step >= len(challenge):
        return jsonify({"error": "No active challenge"}), 400

    img_b64 = request.json.get("image")
    result = detect_direction(img_b64)
    predicted = result.get("direction", "UNKNOWN")
    yaw = result.get("yaw")
    pitch = result.get("pitch")
    roll = result.get("roll")
    required = challenge[current_step]

    now = time.time()

    # Cooldown period
    if now < step_cooldown_until:
        return jsonify({
            "message": "Cooldown",
            "predicted": predicted,
            "yaw": yaw, "pitch": pitch, "roll": roll,
            "confirmed": False
        })

    # ✅ Correct movement
    if predicted == required:
        wrong_start_time = None
        session["challenge_index"] = current_step + 1
        step_cooldown_until = now + 1.2
        return jsonify({
            "message": f"Step {current_step+1} OK. Next required: {challenge[current_step+1:] if current_step+1 < len(challenge) else 'Done'}",
            "predicted": predicted,
            "yaw": yaw, "pitch": pitch, "roll": roll,
            "confirmed": True
        })

    # ❌ Wrong movement → track duration
    if wrong_start_time is None:
        wrong_start_time = now
    elif (now - wrong_start_time) >= FAIL_WINDOW:
        wrong_start_time = None
        return jsonify({
            "error": f"Expected {required}, got {predicted} for too long",
            "predicted": predicted,
            "yaw": yaw, "pitch": pitch, "roll": roll,
            "confirmed": False
        }), 400

    # Not yet failing
    return jsonify({
        "message": f"Keep moving — required: {required}",
        "predicted": predicted,
        "yaw": yaw, "pitch": pitch, "roll": roll,
        "confirmed": False
    })

@app.route("/verify_identity", methods=["POST"])
def verify_identity():
    if "user" not in session or session.get("role") != "student":
        return jsonify({"error": "Unauthorized"}), 403

    data = request.get_json(force=True)
    img_b64 = data.get("image")
    if not img_b64:
        return jsonify({"error": "No image"}), 400

    who = recognize_face(img_b64, tolerance=0.5)
    if who in ("NoFace", "Unknown"):
        return jsonify({"error": "Face not recognized"}), 400

    # Build random 5-step challenge
    challenge = ACTIONS[:]  # copy
    shuffle(challenge)
    challenge = challenge[:4] # 4 steps is enough

    session["challenge"] = challenge
    session["challenge_index"] = 0
    return jsonify({"message": f"Identity OK. Starting challenge.",
                    "challenge": challenge})

# --- MODIFIED: View Attendance ---
@app.route("/attendance_records")
def attendance_records():
    if session.get("role") not in ["admin", "teacher"]:
        return jsonify({"error": "Unauthorized"}), 403

    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    # MODIFIED QUERY: Join with users table to get department (as stream) and year for hierarchy.
    cur.execute("""
        SELECT 
            a.name, a.section, a.roll, a.timestamp, a.ip,
            a.ip_city, a.ip_region, a.ip_country, a.ip_lat, a.ip_lon, a.ip_provider, a.status,
            a.local_ip, a.wifi_bssid, a.wifi_rssi, a.validation_notes,
            u.department, u.year, u.enrollment_no, u.registration_no, u.id
        FROM attendance a
        JOIN users u ON a.user_id = u.id
        WHERE u.role = 'student'
        ORDER BY u.department, u.year, a.section, a.name, a.timestamp DESC
    """)
    rows = cur.fetchall()
    conn.close()

    records = []
    for r in rows:
        records.append({
            "name": r[0], "section": r[1], "roll": r[2], "timestamp": r[3], "ip": r[4],
            "city": r[5], "region": r[6], "country": r[7], "lat": r[8], "lon": r[9],
            "provider": r[10], "status": r[11], "local_ip": r[12], "wifi_bssid": r[13],
            "wifi_rssi": r[14], "validation_notes": r[15],
            "stream": r[16] or "N/A", # Use department as stream, with a fallback
            "year": r[17] or "N/A",
            "enrollment_no": r[18] or "N/A",
            "registration_no": r[19] or "N/A",
            "user_id": r[20]
        })
    return jsonify(records)


# --- app.py (Modified /api/generate_pdf route) ---
# app.py (Modified /api/generate_pdf route with absentee check REMOVED)

@app.route("/api/generate_pdf", methods=["POST"])
def generate_pdf():
    # ... (Authentication, Request Parsing, and Initial Validation remain the same)
    if session.get("role") not in ["admin", "teacher"]:
        return jsonify({"error": "Unauthorized"}), 403
    
    data = request.json
    dept = data.get('dept')
    year = data.get('year') # Academic Year (e.g., '3')
    sec = data.get('sec')
    month = data.get('month') # Month number (1-12)
    # --- FIX: Get calendar_year from the frontend request ---
    calendar_year = data.get('calendar_year') 

    if not all([dept, year, sec, month, calendar_year]):
        return jsonify({"error": "Missing parameters (dept, year, sec, month, or calendar_year)"}), 400
    try:
        target_year_academic = int(year) 
        target_month = int(month)
        # Use the year provided by the frontend
        attendance_calendar_year = int(calendar_year)
    except ValueError:
        return jsonify({"error": "Invalid year or month format"}), 400

    year_str_academic = str(target_year_academic)
    month_str = str(target_month).zfill(2)
    year_str_calendar = str(attendance_calendar_year)
    
    # 🟢 CRITICAL FIX: Determine the correct calendar year for attendance records
    # Assume the attendance is for the current year. You may need to adjust 
    # this logic if you archive old attendance data.
    #attendance_calendar_year = datetime.datetime.now().year 
    #year_str_calendar = str(attendance_calendar_year)


    students = []
    
    # 1. FETCH STUDENTS (Filtered by ACADEMIC Year)
    try:
        with sqlite3.connect(DB_FILE) as conn:
            cur = conn.cursor()
            cur.execute("""
                SELECT id, full_name, roll, section
                FROM users
                WHERE role = 'student' AND department = ? AND year = ? AND section = ?
                ORDER BY roll
            """, (dept, year_str_academic, sec)) # Use academic year for student filter
            students = cur.fetchall()
    except Exception as e:
        return jsonify({"error": f"Database error fetching students: {e}"}), 500

    student_data = []
    
    # 2. PROCESS AND COUNT RECORDS
    for student_id, name, roll, section in students:
        # 1. CRITICAL FIX: Run the absentee check for the SPECIFIC month and year of the report.
        #    This ensures historical months are correctly populated with "Absent" records.
        run_absentee_check_for_student(student_id, attendance_calendar_year, target_month)

        present_count = 0
        absent_count = 0

        # 2. Fetch the student's COMPLETE attendance history.
        with sqlite3.connect(DB_FILE) as conn:
            cur = conn.cursor()
            cur.execute("SELECT timestamp, status FROM attendance WHERE user_id=?", (student_id,))
            all_records = cur.fetchall()

        # 3. Count records for the specific month in Python, which is the most reliable method.
        for timestamp, status in all_records:
            try:
                record_date = datetime.datetime.strptime(timestamp.split(" ")[0], "%Y-%m-%d")
                if record_date.year == attendance_calendar_year and record_date.month == target_month:
                    if status == 'Present':
                        present_count += 1
                    elif status == 'Absent':
                        absent_count += 1
            except (ValueError, IndexError):
                continue

        student_data.append([
            roll,
            name,
            str(present_count),
            str(absent_count)
        ])
    # 3. PDF GENERATION (Use the calendar year in the title)
    try:
        month_name = calendar.month_name[int(month)]
    except (ValueError, IndexError):
        month_name = str(month)
        
    # 🟢 FIX: Use the calendar year in the filename and title
    pdf_filename = f"Attendance_Report_{dept}_{year_str_academic}_{sec}_{month_name}_{year_str_calendar}.pdf"
    doc = SimpleDocTemplate(pdf_filename, pagesize=letter)
    story = []
    
    styles = getSampleStyleSheet()
    
    # 🟢 FIX: Display the actual calendar year in the title
    title = f"Attendance Report: {month_name} {year_str_calendar}" 
    story.append(Paragraph(title, styles['Title']))
    story.append(Spacer(1, 12))
    
    # Header info (Keep academic year here for context)
    header_text = f"<b>Department:</b> {dept} &nbsp; <b>Year:</b> {year_str_academic} &nbsp; <b>Section:</b> {sec}"
    story.append(Paragraph(header_text, styles['Normal']))
    story.append(Spacer(1, 24))
    
    # ... (Rest of the PDF generation remains the same)
    data = [['Roll No', 'Name', 'Total Days Present', 'Total Days Absent']]
    data.extend(student_data)
    
    table_style = TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('BOX', (0, 0), (-1, -1), 1, colors.black),
        ('LEFTPADDING', (0,0), (-1,-1), 12),
        ('RIGHTPADDING', (0,0), (-1,-1), 12),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('ALIGN', (0,0), (-1,-1), 'CENTER')
    ])
    
    table = Table(data)
    table.setStyle(table_style)
    
    story.append(table)
    
    doc.build(story)
    
    return jsonify({"success": True, "url": f"/download_pdf/{pdf_filename}"})

@app.route("/download_pdf/<filename>")
def download_pdf(filename):
    return send_from_directory('.', filename)

# New API to get a single student's details and attendance records
@app.route("/api/student_attendance/<int:student_id>")
def get_student_attendance(student_id):
    if session.get("role") not in ["admin", "teacher", "student"]:
        return jsonify({"error": "Unauthorized"}), 403
    
    if session.get("role") == "student" and session.get("user") != student_id:
        return jsonify({"error": "Unauthorized access to another student's data"}), 403

    #run_absentee_check_for_student(student_id)
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()

    # Get student details
    cur.execute("SELECT id, username, full_name, section, roll, enrollment_no, registration_no, department, year FROM users WHERE id=?", (student_id,))
    student = cur.fetchone()
    if not student:
        conn.close()
        return jsonify({"error": "Student not found"}), 404
    
    student_details = {
        "id": student[0],
        "username": student[1],
        "full_name": student[2],
        "section": student[3],
        "roll": student[4],
        "enrollment_no": student[5],
        "registration_no": student[6],
        "department": student[7],
        "year": student[8],
        "profile_pic": f"/static/students/{_safe_folder_name(student[4])}_{_safe_folder_name(student[3])}_{_safe_folder_name(student[2])}/profile.jpg"
    }

    # Get attendance records
    cur.execute("SELECT timestamp, status FROM attendance WHERE user_id=? ORDER BY timestamp ASC", (student_id,))
    attendance_records = [{"timestamp": r[0], "status": r[1]} for r in cur.fetchall()]

    # Get holiday records
    cur.execute("SELECT holiday_date FROM holidays")
    holidays = [r[0] for r in cur.fetchall()]
    
    conn.close()

    return jsonify({
        "details": student_details,
        "attendance": attendance_records,
        "holidays": holidays
    })

# New API to update attendance status or add a holiday
@app.route("/api/update_day_status", methods=["POST"])
def update_day_status():
    if session.get("role") not in ["admin", "teacher"]:
        return jsonify({"error": "Unauthorized"}), 403
    data = request.get_json(force=True)
    student_id = data.get("student_id")
    date = data.get("date")
    status = data.get("status")

    if not all([student_id, date, status]):
        return jsonify({"error": "Missing student_id, date, or status"}), 400

    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()

    if status == 'Holiday':
        # Insert a new holiday
        cur.execute("INSERT OR IGNORE INTO holidays (holiday_date, label) VALUES (?,?)", (date, "Holiday"))
        conn.commit()
    else:
        # Check if an attendance record exists for this date
        cur.execute("SELECT * FROM attendance WHERE user_id=? AND DATE(timestamp)=?", (student_id, date))
        if cur.fetchone():
            # Update existing record
            cur.execute("UPDATE attendance SET status=? WHERE user_id=? AND DATE(timestamp)=?", (status, student_id, date))
        else:
            # Insert a new record
            cur.execute("SELECT full_name, section, roll FROM users WHERE id=?", (student_id,))
            student_data = cur.fetchone()
            if student_data:
                name, section, roll = student_data
                cur.execute(
                    """INSERT INTO attendance (user_id, name, section, roll, timestamp, status) VALUES (?,?,?,?,?,?)""",
                    (student_id, name, section, roll, date + " 12:00:00", status)
                )
    
    conn.commit()
    conn.close()

    return jsonify({"message": f"Status for {date} updated to {status}."})


# ---------- Templates ----------
# index.html should include: Login + Sign Up + your existing attendance UI
@app.route("/index.html")
def index_html():
    return render_template("index.html")

# Serve the static detection files
@app.route("/static/students/<path:filename>")
def serve_student_files(filename):
    # This route serves files directly from the detection/students directory
    return send_from_directory(os.path.join(DETECTION_PATH, "students"), filename)


# --- Add this route to return client IP + geo + policy check (for frontend debugging) ---
@app.route("/get_ip", methods=["GET"])
def get_ip_endpoint():
    """
    Returns JSON:
      {
        "ip": "1.2.3.4",
        "ip_info": { hostname, city, region, country, lat, lon, provider, note },
        "policy_ok": true/false,
        "policy_reason": "OK (section policy)" or explanation
      }
    Optional query param: ?section=<section_name> to evaluate section policy.
    """
    # This endpoint is now less useful, as validation is more complex.
    # It can be used for basic public IP checks.
    ip = get_client_ip(request)
    ip_info = get_ip_info(ip)
    # The new validation requires a student context, so a simple check isn't possible here.
    return jsonify({"ip": ip, "ip_info": ip_info, "note": "Full validation requires student context and client app headers."})

# Find and replace the entire finalize_attendance function

@app.route("/finalize_attendance", methods=["POST"])
def finalize_attendance():
    if "user" not in session or session.get("role") != "student":
        return jsonify({"error": "Unauthorized"}), 403

    student_id = session["user"]
    data = request.get_json(force=True)
    classroom_id = data.get("classroom_id") # Get classroom_id from request

    # Ensure challenge completed
    challenge = session.get("challenge", [])
    idx = session.get("challenge_index", 0)
    if not challenge or idx < len(challenge):
        return jsonify({"error": "Liveness challenge not completed"}), 400

    # ---- Location & Wi-Fi Policy Enforcement ----
    # This now just acts as a fallback for IP checks if no classroom_id is provided
    is_valid, reason = validate_location_and_wifi(student_id, request.headers, classroom_id)
    if not is_valid:
        return jsonify({"error": f"Location check failed: {reason}"}), 400

    # Extract device info from headers for logging
    public_ip = get_client_ip(request)
    ip_info = get_ip_info(public_ip)
    local_ip = request.headers.get("X-Local-IP")
    bssid = request.headers.get("X-Wifi-BSSID")
    rssi = request.headers.get("X-Wifi-RSSI")
    ssid = request.headers.get("X-Wifi-SSID")
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Insert into DB with all new details
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()

    cur.execute("SELECT full_name, section, roll FROM users WHERE id=?", (student_id,))
    student_data = cur.fetchone()
    if not student_data:
        conn.close()
        return jsonify({"error": "Could not find student details"}), 404
    name, section, roll = student_data

    cur.execute(
        """INSERT INTO attendance
        (user_id, name, section, roll, timestamp, ip,
            ip_hostname, ip_city, ip_region, ip_country,
            ip_lat, ip_lon, ip_provider,
            wifi_ssid, wifi_bssid, wifi_rssi, local_ip, 
            status, validation_notes)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            student_id, name, section, roll, timestamp, public_ip,
            ip_info.get("hostname"), ip_info.get("city"), ip_info.get("region"),
            ip_info.get("country"), ip_info.get("lat"), ip_info.get("lon"),
            ip_info.get("provider"),
            ssid, bssid, rssi, local_ip,
            "Present", reason
        )
    )
    conn.commit()
    conn.close()

    # --- NEW: Run absentee check and return the complete updated data ---
    run_absentee_check_for_student(student_id)

    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    # Get all attendance records for the student
    cur.execute("SELECT timestamp, status FROM attendance WHERE user_id=? ORDER BY timestamp ASC", (student_id,))
    updated_attendance = [{"timestamp": r[0], "status": r[1]} for r in cur.fetchall()]

    # Get all holiday records
    cur.execute("SELECT holiday_date FROM holidays")
    updated_holidays = [r[0] for r in cur.fetchall()]
    conn.close()
    # --- End of NEW part ---

    # Clear challenge from session to prevent reuse
    session.pop("challenge", None)
    session.pop("challenge_index", None)

    # Return the complete data instead of just a message
    return jsonify({
        "message": "Attendance finalized successfully!",
        "timestamp": timestamp,
        "attendance": updated_attendance,
        "holidays": updated_holidays
    })
# The following route is no longer needed since we are serving the images directly from the new route below.
# @app.route("/detection/students/<path:filename>")
# def serve_student_files_old(filename):
#     return send_from_directory(os.path.join(DETECTION_PATH, "students"), filename)

@app.route("/student/<folder>")
def student_page(folder):
    # Path to student folder
    student_dir = os.path.join("detection", "students", folder)
    txt_file = os.path.join(student_dir, "details.txt")
    profile = f"/static/students/{folder}/profile.jpg"

    details = {}
    if os.path.exists(txt_file):
        with open(txt_file, "r") as f:
            for line in f:
                if ":" in line:
                    key, value = line.strip().split(":", 1)
                    details[key.strip()] = value.strip()

    return render_template("student_page.html", profile=profile, details=details)

# app.py (Modified run_absentee_check_for_student)

def run_absentee_check_for_student(student_id, target_year=None, target_month=None):
    """
    Checks for a specific student and marks them Absent 
    if no record exists and the day was not a holiday.
    
    If target_year/month are provided, it checks that specific month up to today.
    If not provided, it defaults to checking the last 30 days (for general, background cleanup).
    """
    try:
        with sqlite3.connect(DB_FILE, timeout=5) as conn:
            cur = conn.cursor()
            
            # ... (Existing code to get student data)
            cur.execute("SELECT full_name, section, roll FROM users WHERE id = ?", (student_id,))
            student_data = cur.fetchone()
            if not student_data:
                return 0
            name, section, roll = student_data

            today_date = datetime.datetime.now().date()
            yesterday_date = today_date - datetime.timedelta(days=1)
            yesterday_str = yesterday_date.strftime("%Y-%m-%d")
            absent_count = 0
            
            days_to_check = []
            
            if target_year and target_month:
                # 💡 NEW LOGIC: Targeted check for a specific month
                if target_year * 100 + target_month > today_date.year * 100 + today_date.month:
                    return 0 # Do not mark absent in the future
                num_days = calendar.monthrange(target_year, target_month)[1]
                
                for day in range(1, num_days+1):
                    day_date = datetime.date(target_year, target_month, day)
                    day_str = day_date.strftime("%Y-%m-%d")
                    # Only check days up to yesterday
                    if day_str <= yesterday_str:
                        days_to_check.append(day_date.strftime("%Y-%m-%d"))
            else:
                # Default check for the recent past (for general calendar view)
                for days_ago in range(1, 31): 
                    day_to_check = today_date - datetime.timedelta(days=days_ago)
                    day_str = day_to_check.strftime("%Y-%m-%d")
                    if day_str <= yesterday_str:
                        days_to_check.append(day_to_check.strftime("%Y-%m-%d"))

            # ... (Rest of the function remains the same, looping over days_to_check)
            for day_to_check in days_to_check:
                
                # Check for holiday
                cur.execute("SELECT 1 FROM holidays WHERE holiday_date = ?", (day_to_check,))
                if cur.fetchone():
                    continue 
                # ... (rest of insert logic)
                cur.execute("SELECT status FROM attendance WHERE user_id = ? AND DATE(timestamp) = ?", (student_id, day_to_check))
                
                if cur.fetchone() is None:
                    timestamp = f"{day_to_check} 12:00:00" 
                    cur.execute(
                        """INSERT INTO attendance 
                           (user_id, name, section, roll, timestamp, status, validation_notes) 
                           VALUES (?,?,?,?,?,?,?)""",
                        (student_id, name, section, roll, timestamp, 'Absent', 'Auto-marked Absent by System')
                    )
                    absent_count += 1

            conn.commit()
            return absent_count

    except Exception as e:
        print(f"⚠️ Error during per-student auto-absent marking for ID {student_id}: {e}")
        return 0
        
if __name__ == "__main__":
    init_db()
    ensure_user_columns()
    ensure_attendance_columns()
    ensure_wifi_fingerprint_columns()
    # ---- Seeding for testing ----
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM allowed_ips")
    if cur.fetchone()[0] == 0:
        cur.execute("INSERT INTO allowed_ips (label, cidr, section) VALUES (?,?,?)",
                    ("Localhost", "127.0.0.1/32", ""))
        cur.execute("INSERT INTO allowed_ips (label, cidr, section) VALUES (?,?,?)",
                    ("Home LAN", "192.168.0.0/16", ""))
        conn.commit()
    conn.close()
    
    print("Registered routes:")
    for rule in app.url_map.iter_rules():
        print(f"- {rule.endpoint}: {rule.methods} {rule.rule}")

    app.run(debug=True, host="0.0.0.0")

