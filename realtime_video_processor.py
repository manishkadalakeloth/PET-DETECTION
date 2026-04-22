import os
import sys
import cv2
import time
import uuid
import base64
import argparse
import threading
import numpy as np
import faiss
import pymysql
import pymongo
import re
import torch
from gridfs import GridFS
from insightface.app import FaceAnalysis
from datetime import datetime, timedelta
from queue import Queue
from urllib.parse import parse_qs
import json
import onnxruntime as ort
from insightface.utils.face_align import norm_crop
from ultralytics import YOLO
from paddleocr import PaddleOCR

# ==================== CONFIG ====================
DECODE_W, DECODE_H = 640, 640
SIMILARITY_THRESHOLD = 0.30  # Lowered to 0.30 with better model (was 0.30 in old code)
MIN_FACE_SIZE = 30  # Minimum face size for quality filtering (was 30 in old code)
TOP_K_MATCHES = 4  # Check top 4 matches
CONFIDENCE_GAP = 0.05  # Working gap
PROCESS_EVERY_N_FRAMES = 4  # Process every 4th frame
MAX_FRAMES_PER_LAP = 300
MAX_SAVES_PER_10_SEC = 5
SAVE_WINDOW_SEC = 10

# BIB Detection Config
CONF_PERSON = 0.20
CHEST_TOP = 0.15
CHEST_BOTTOM = 0.45

BATCH_CONFIG_DIR = "batch_configs"
os.makedirs(BATCH_CONFIG_DIR, exist_ok=True)

# ==================== DB CONFIG ====================
# Check for region-specific config (Mumbai Mode)
region_config_file = "region_config.json"
config_file = "mongodb_config.properties"  # Default

if os.path.exists(region_config_file):
    try:
        with open(region_config_file, 'r') as f:
            region_config = json.load(f)
            if region_config.get("mumbai_mode", False):
                config_file = "mongodb_config_maha.properties"
                print(f"[INFO] Mumbai Mode enabled - using {config_file}")
    except Exception as e:
        print(f"[WARN] Failed to load region config: {e}")

keys = {}
if os.path.exists(config_file):
    with open(config_file, encoding="utf-8", errors="ignore") as f:
        for line in f:
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                keys[k.strip()] = v.strip()
else:
    print(f"[ERROR] Config file not found: {config_file}")
    sys.exit(1)

client = pymongo.MongoClient(keys.get("mongo_uri", "mongodb://localhost:27017/"))

# Database will be set dynamically based on venue/date in playback_stream()
# For now, use default from config (will be overridden)
db = None
collection = None
fs = None

# ==================== GLOBAL STATE ====================
faiss_indices = {}
registered_ids = {}
face_apps = {}
saved_counts = {}
save_times = {}
db_queue = Queue()

# ==================== DB WORKER ====================
def db_worker():
    while True:
        item = db_queue.get()
        try:
            # item is a tuple: (collection, doc)
            coll, doc = item
            coll.insert_one(doc)
        except Exception as e:
            print(f"❌ Mongo insert error: {e}")
        db_queue.task_done()

threading.Thread(target=db_worker, daemon=True).start()

def video_time_to_millis_since_midnight(video_dt):
    return (video_dt.hour * 3600 + video_dt.minute * 60 + video_dt.second) * 1000 + video_dt.microsecond // 1000

# ==================== ONNX MODEL WRAPPER ====================
class MagFace:
    """
    Universal ONNX model wrapper for face recognition.
    Supports: antelopev2 (glintr100), MagFace, ArcFace, and similar models.
    
    These models provide better performance than buffalo_l in:
    - Blur and motion blur conditions
    - Low-light environments
    - Challenging angles and occlusions
    - Quality-aware recognition
    """
    def __init__(self, model_file, gpu_id=0):
        if not os.path.exists(model_file):
            print(f"⚠️ Model not found: {model_file}")
            self.session = None
            return
            
        providers = [
            ('CUDAExecutionProvider', {'device_id': gpu_id}),
            'CPUExecutionProvider'
        ]
        try:
            self.session = ort.InferenceSession(model_file, providers=providers)
            input_shape = self.session.get_inputs()[0].shape
            self.input_size = (input_shape[2], input_shape[3]) if len(input_shape) == 4 else (112, 112)
            model_name = os.path.basename(model_file)
            print(f"✅ Model loaded: {model_name}")
            print(f"   Input size: {self.input_size}, Provider: {self.session.get_providers()[0]}")
        except Exception as e:
            print(f"❌ Failed to load model {model_file}: {e}")
            self.session = None

    def get_embedding(self, img, kps):
        """
        Extract face embedding using ONNX model.
        
        Args:
            img: BGR image (OpenCV format)
            kps: 5 facial landmarks from InsightFace detector
            
        Returns:
            Normalized embedding vector (1, 512) or None if failed
        """
        if self.session is None:
            return None
            
        try:
            # Align face using 5 landmarks (eyes, nose, mouth corners)
            aimg = norm_crop(img, kps, image_size=self.input_size[0])
            
            # Preprocess: Try standard InsightFace preprocessing first
            # Method 1: Standard normalization (works for most models)
            input_data = cv2.cvtColor(aimg, cv2.COLOR_BGR2RGB)
            input_data = input_data.astype(np.float32)
            
            # Normalize to [-1, 1] range (standard for InsightFace models)
            input_data = (input_data - 127.5) / 127.5
            
            input_data = np.transpose(input_data, (2, 0, 1))
            input_data = np.expand_dims(input_data, axis=0).astype(np.float32)
            
            # Run inference
            input_name = self.session.get_inputs()[0].name
            embedding = self.session.run(None, {input_name: input_data})[0]
            
            # L2 normalize embedding for cosine similarity
            embedding = embedding.flatten()
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding /= norm
            
            return embedding.reshape(1, -1)
            
        except Exception as e:
            print(f"⚠️ Embedding extraction failed: {e}")
            return None




# ==================== MYSQL ====================
def get_mysql_connection():
    try:
        return pymysql.connect(
            host=keys.get("mysql_host"),
            user=keys.get("mysql_user"),
            port=3306,
            passwd=keys.get("mysql_password"),
            db=keys.get("mysql_db"),
            charset="utf8mb4"
        )
    except Exception as e:
        print(f"❌ MySQL connection failed: {e}")
        return None

def _batch_num_to_group(batch_num):
    """Convert numeric batch number to Bihar petshift group name."""
    mapping = {
        1: 'Group A', 2: 'Group B', 3: 'Group C', 4: 'Group D',
        '1': 'Group A', '2': 'Group B', '3': 'Group C', '4': 'Group D',
        'Group A': 'Group A', 'Group B': 'Group B',
        'Group C': 'Group C', 'Group D': 'Group D'
    }
    return mapping.get(batch_num, f'Group {batch_num}')


def _format_date_bihar(date_str):
    """Convert YYYY-MM-DD to DD-MM-YYYY for Bihar DB."""
    try:
        parts = date_str.split('-')
        if len(parts) == 3 and len(parts[0]) == 4:
            return f"{parts[2]}-{parts[1]}-{parts[0]}"
    except:
        pass
    return date_str


# ==================== BATCH IMAGE DOWNLOAD ====================
def download_batch_images(venue_id, date, batch_list):
    """
    Download registration images from Bihar MySQL DB.
    Tables: results (bib, rollno, petshift, petdate, petlocation)
            capturedphotos (rollno, candidateImage as base64)
    """
    if not batch_list or not venue_id or not date:
        print("⚠️ Missing venue/date/batch — skipping download")
        return []

    bihar_date = _format_date_bihar(date)
    location_name = str(venue_id).replace(" ", "_").replace("-", "_")

    batch_str = "_".join(sorted([str(b) for b in batch_list]))
    save_dir = os.path.join("static", "registrations", location_name, date, batch_str)
    os.makedirs(save_dir, exist_ok=True)

    print(f"📥 Downloading registration images to: {save_dir}")

    conn = get_mysql_connection()
    if not conn:
        print("❌ MySQL connection failed — cannot download images")
        return []

    all_paths = []
    try:
        cur = conn.cursor()
        for batch_num in batch_list:
            group_name = _batch_num_to_group(batch_num)
            print(f"   Batch {batch_num} → {group_name} | Date: {bihar_date} | Venue: {venue_id}")

            if venue_id:
                query = """
                    SELECT r.bib, cp.candidateImage
                    FROM results r
                    JOIN capturedphotos cp ON r.rollno = cp.rollno
                    WHERE r.petshift = %s
                      AND r.petdate = %s
                      AND r.petlocation = %s
                      AND r.bib IS NOT NULL AND r.bib > 0
                      AND cp.candidateImage IS NOT NULL AND cp.candidateImage != ''
                """
                cur.execute(query, [group_name, bihar_date, venue_id])
            else:
                query = """
                    SELECT r.bib, cp.candidateImage
                    FROM results r
                    JOIN capturedphotos cp ON r.rollno = cp.rollno
                    WHERE r.petshift = %s
                      AND r.petdate = %s
                      AND r.bib IS NOT NULL AND r.bib > 0
                      AND cp.candidateImage IS NOT NULL AND cp.candidateImage != ''
                """
                cur.execute(query, [group_name, bihar_date])

            rows = cur.fetchall()
            print(f"   Found {len(rows)} candidates with images in {group_name}")

            downloaded = 0
            for bib_raw, imgdata in rows:
                if not imgdata:
                    continue
                try:
                    bib = str(int(bib_raw)).zfill(4)
                except:
                    bib = str(bib_raw).zfill(4)

                path = os.path.join(save_dir, f"{bib}.jpg")
                if os.path.exists(path):
                    all_paths.append(path)
                    continue
                try:
                    if isinstance(imgdata, str):
                        if "," in imgdata:
                            imgdata = imgdata.split(",", 1)[1]
                        img_bytes = base64.b64decode(imgdata.strip())
                    else:
                        img_bytes = imgdata
                    with open(path, "wb") as f:
                        f.write(img_bytes)
                    all_paths.append(path)
                    downloaded += 1
                except Exception as e:
                    print(f"❌ Failed to save bib {bib}: {e}")

            print(f"   {group_name}: downloaded {downloaded} images")

        cur.close()
        conn.close()
    except Exception as e:
        print(f"❌ MySQL query error: {e}")
        import traceback
        traceback.print_exc()
        if conn:
            conn.close()

    print(f"✅ Total downloaded: {len(all_paths)} registration images → {save_dir}")
    return all_paths

# ==================== FAISS ====================
# ==================== FAISS ====================
def load_faces_into_faiss(folder, app, magface, cam_id, use_insightface=False):
    if not os.path.exists(folder):
        print(f"⚠️ Folder not found: {folder}")
        faiss_indices[cam_id] = None
        registered_ids[cam_id] = []
        return

    files = [f for f in os.listdir(folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    if not files:
        print(f"⚠️ No images in folder: {folder}")
        faiss_indices[cam_id] = None
        registered_ids[cam_id] = []
        return

    print(f"[{cam_id}] Loading {len(files)} registration images from {folder}")
    print(f"[{cam_id}] Using {'InsightFace buffalo_l' if use_insightface else 'MagFace'} for embeddings")
    
    index = faiss.IndexFlatIP(512)
    ids = []
    loaded = 0
    failed = 0

    for file in files:
        bib = os.path.splitext(file)[0]
        path = os.path.join(folder, file)
        try:
            img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                print(f"⚠️ Failed to read image: {file}")
                failed += 1
                continue
            
            faces = app.get(img)
            if not faces:
                print(f"⚠️ No face detected in: {file}")
                failed += 1
                continue
            
            # Use largest face
            face = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
            
            # Get embedding (MagFace or InsightFace)
            if use_insightface:
                emb = face.embedding.reshape(1, -1)
            else:
                emb = magface.get_embedding(img, face.kps)
                if emb is None:
                    print(f"⚠️ Failed to extract embedding: {file}")
                    failed += 1
                    continue

            # Faiss normalize
            faiss.normalize_L2(emb)
            index.add(emb)
            ids.append(bib)
            loaded += 1
            
            if loaded % 50 == 0:
                print(f"[{cam_id}] Loaded {loaded}/{len(files)} faces...")
                
        except Exception as e:
            print(f"⚠️ Failed to process {file}: {e}")
            failed += 1

    if loaded > 0:
        faiss_indices[cam_id] = index
        registered_ids[cam_id] = ids
        print(f"✅ FAISS index for {cam_id}: {loaded} faces loaded successfully")
        if failed > 0:
            print(f"⚠️ {failed} images failed to process")
    else:
        faiss_indices[cam_id] = None
        registered_ids[cam_id] = []
        print(f"❌ No valid faces loaded for {cam_id}")
        print(f"   Total images: {len(files)}, Failed: {failed}")
        print(f"   Check that images contain visible faces")

# ==================== INSIGHTFACE ====================
def initialize_app(gpu_id):
    print(f"⚡ Initializing InsightFace (Detection Only) on GPU {gpu_id}...")
    # Use larger detection size for better distant face detection
    app = FaceAnalysis(name="buffalo_l", allowed_modules=['detection'], providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    app.prepare(ctx_id=gpu_id, det_size=(DECODE_W, DECODE_H))
    print(f"   Detection size: {DECODE_W}x{DECODE_H}")
    print(f"   This helps detect smaller/distant faces in video frames")
    return app

# ==================== BIB DETECTION MODELS ====================
print("🚀 Loading BIB detection models...")
yolo = YOLO("yolov8n.pt")
ocr = PaddleOCR(
    lang="en",
    use_angle_cls=False,
    show_log=False,
    det_model_dir="models/en_PP-OCRv3_det_infer",
    rec_model_dir="models/en_PP-OCRv3_rec_infer",
    use_gpu=torch.cuda.is_available()
)
print("✅ BIB detection models loaded")

def is_valid_bib(text):
    """Validate bib number format (exactly 4 digits, no letters)"""
    t = text.strip().upper().replace(" ", "").replace("O", "0").replace("o", "0")
    # Remove any non-digits
    digits_only = ''.join(c for c in t if c.isdigit())
    # Must be exactly 4 digits
    return len(digits_only) == 4

# ==================== BATCH RELOAD THREAD ====================
def batch_reload_thread(cam_id, venue, date, app, magface, use_insightface):
    config_file = os.path.join(BATCH_CONFIG_DIR, f"{cam_id}_batch.json")
    last_batch_key = None

    while True:
        try:
            if os.path.exists(config_file):
                with open(config_file, 'r') as f:
                    config = json.load(f)
                new_batch_list = config.get('batch_no', [])
                new_batch_key = "_".join(sorted(new_batch_list)) if new_batch_list else ""

                if new_batch_key != last_batch_key and venue and date:
                    print(f"[{cam_id}] Batch changed → reloading: {new_batch_key}")
                    # venue parameter is now location_name (not ID)
                    batch_folder = os.path.join("static", "registrations", venue, date, new_batch_key)
                    os.makedirs(batch_folder, exist_ok=True)

                    if not os.listdir(batch_folder):
                        print(f"[{cam_id}] No local images → downloading from MySQL...")
                        # Note: download_batch_images needs venue ID, not name
                        # This will need to be fixed if auto-download is needed
                        # For now, images should be pre-downloaded
                        print(f"[{cam_id}] ⚠️ Auto-download not available in batch reload")
                        print(f"[{cam_id}] ⚠️ Please ensure images are in: {batch_folder}")

                    load_faces_into_faiss(batch_folder, app, magface, cam_id, use_insightface)
                    last_batch_key = new_batch_key

                    # Reset save counters on batch change
                    saved_counts.clear()
                    save_times.clear()
        except Exception as e:
            print(f"[{cam_id}] Batch reload error: {e}")
        time.sleep(10)

# ==================== PLAYBACK ====================
def playback_stream(cam_id, base_rtsp, begin_dt, end_dt, venue, date, batch_list, display=False, gpu_id=0):
    # ==================== DYNAMIC DATABASE SETUP ====================
    # Generate database name based on region mode
    region_prefix = "Rajasthan"  # Default
    if os.path.exists(region_config_file):
        try:
            with open(region_config_file, 'r') as f:
                region_config = json.load(f)
                if region_config.get("mumbai_mode", False):
                    region_prefix = "Maharashtra"
        except:
            pass
    
    # Bihar DB has no petlocation lookup table — use venue_id directly as location name
    location_name = None
    if venue:
        location_name = str(venue).replace(" ", "_").replace("-", "_")
        print(f"[{cam_id}] 📍 Location: {location_name}")
    
    # Format database name: Region_Location_YYYY_MM_DD
    if location_name and date:
        date_formatted = date.replace("-", "_")
        
        # Clean and truncate location name to fit within 64 chars
        clean_location = location_name
        max_location_len = 64 - len(region_prefix) - len(date_formatted) - 2
        if len(clean_location) > max_location_len:
            clean_location = clean_location[:max_location_len].rstrip("_")
            
        db_name = f"{region_prefix}_{clean_location}_{date_formatted}"
    else:
        # Fallback to config file database name
        db_name = keys.get("mongo_database_name", keys.get("database_name", "face_recognition"))
    
    print(f"[{cam_id}] 📊 Database: {db_name}")
    
    # Connect to dynamic database
    db = client[db_name]
    collection = db[keys.get("face_recognition_tablename", "face_recognition_results")]
    fs = GridFS(db, "images")
    
    print(f"[{cam_id}] ✅ Connected to MongoDB: {db_name}")
    print(f"[{cam_id}] 📁 Collection: {keys.get('face_recognition_tablename', 'face_recognition_results')}")
    
    # ==================== FACE RECOGNITION SETUP ====================
    app = initialize_app(gpu_id)
    
    # Use antelopev2 (glintr100) ONLY - best for accuracy with large registration sets
    antelopev2_model = "glintr100.onnx"  # Relative path - works from any directory
    
    if not os.path.exists(antelopev2_model):
        print(f"❌ antelopev2 model not found: {antelopev2_model}")
        print(f"   This model is REQUIRED for accurate matching with 200+ registrations")
        print(f"   Download: python download_antelopev2.py")
        sys.exit(1)
    
    print(f"🚀 Loading antelopev2 (glintr100) - optimized for large registration sets...")
    recognition_model = MagFace(antelopev2_model, gpu_id)
    
    if recognition_model.session is None:
        print(f"❌ Failed to load antelopev2 model")
        sys.exit(1)
    
    model_name = "antelopev2 (glintr100)"
    print(f"✅ Using antelopev2 - excellent accuracy for 200+ registrations")
    print(f"[{cam_id}] Recognition Model: {model_name}")
    
    face_apps[cam_id] = app

    # Initial load
    if batch_list and venue and date:
        batch_key = "_".join(sorted(batch_list))
        # Use location_name if available, otherwise fall back to venue ID
        folder_location = location_name if location_name else venue
        batch_folder = os.path.join("static", "registrations", folder_location, date, batch_key)
        os.makedirs(batch_folder, exist_ok=True)
        if not os.listdir(batch_folder):
            download_batch_images(venue, date, batch_list)
        
        load_faces_into_faiss(batch_folder, app, recognition_model, cam_id, use_insightface=False)
    else:
        print(f"[{cam_id}] Running without registration faces (no batch/venue/date)")

    # Start dynamic batch reload (pass location_name instead of venue ID)
    folder_location = location_name if location_name else venue
    threading.Thread(target=batch_reload_thread, args=(cam_id, folder_location, date, app, recognition_model, False), daemon=True).start()

    if display:
        cv2.namedWindow(cam_id, cv2.WINDOW_NORMAL)

    current_begin = begin_dt
    MIN_ADVANCE_SEC = 30  # Minimum time to advance forward (prevents backward loops)
    
    while current_begin < end_dt:
        rtsp_url = f"{base_rtsp}?playBackMode=1&beginTime={current_begin.strftime('%Y%m%dT%H%M%S')}&endTime={end_dt.strftime('%Y%m%dT%H%M%S')}"
        print(f"[{cam_id}] Playing segment: {current_begin.strftime('%H:%M:%S')} → {end_dt.strftime('%H:%M:%S')}")

        cap = cv2.VideoCapture(rtsp_url)
        if not cap.isOpened():
            print(f"[{cam_id}] ⚠️ Failed to open stream — advancing {MIN_ADVANCE_SEC}s and retrying...")
            current_begin += timedelta(seconds=MIN_ADVANCE_SEC)
            time.sleep(3)
            continue

        frame_count = 0
        last_pts_ms = 0
        last_valid_video_dt = current_begin  # Track absolute last processed time
        segment_start_time = current_begin  # Remember where this segment started

        while True:
            ret, frame = cap.read()
            if not ret:
                print(f"[{cam_id}] Stream ended or gap detected at {last_valid_video_dt.strftime('%H:%M:%S')}")
                break

            frame_count += 1
            if frame_count % PROCESS_EVERY_N_FRAMES != 0:
                continue

            pts_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            if pts_ms < 0:
                pts_ms = last_pts_ms

            # Calculate absolute video timestamp
            video_dt = segment_start_time + timedelta(milliseconds=pts_ms)
            
            # Update last valid time only if moving forward
            if video_dt > last_valid_video_dt:
                last_valid_video_dt = video_dt

            faces = app.get(frame, max_num=50)
            
            # DEBUG: Log face detection
            if len(faces) > 0 and frame_count % 50 == 0:
                print(f"[{cam_id}] DEBUG: Detected {len(faces)} faces in frame {frame_count}")
            
            # ==================== BIB DETECTION ====================
            # Detect persons and extract BIB numbers
            frame_det = cv2.resize(frame, (DECODE_W, DECODE_H))
            sx = frame.shape[1] / DECODE_W
            sy = frame.shape[0] / DECODE_H
            
            results = yolo(
                frame_det,
                conf=0.35,
                classes=[0],  # person class
                iou=0.45,
                max_det=10,
                verbose=False
            )[0]
            
            detected_bibs = []  # Store detected BIBs for this frame
            
            for box in results.boxes.xyxy.cpu().numpy():
                x1, y1, x2, y2 = map(int, box)
                
                # Scale back to original
                x1o, x2o = int(x1 * sx), int(x2 * sx)
                y1o, y2o = int(y1 * sy), int(y2 * sy)
                
                h = y2o - y1o
                w = x2o - x1o
                
                # Skip small detections
                if h < 0.25 * frame.shape[0]:
                    continue
                
                # Extract chest region
                pad_x = int(0.15 * w)
                cx1 = max(0, x1o + pad_x)
                cx2 = min(frame.shape[1], x2o - pad_x)
                cy1 = int(y1o + CHEST_TOP * h)
                cy2 = int(y1o + CHEST_BOTTOM * h)
                
                if cx2 <= cx1 or cy2 <= cy1:
                    continue
                
                chest = frame[cy1:cy2, cx1:cx2]
                if chest.size == 0:
                    continue
                
                # OCR on chest region
                gray = cv2.cvtColor(chest, cv2.COLOR_BGR2GRAY)
                gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
                
                try:
                    ocr_res = ocr.ocr(gray, cls=False)
                    
                    if ocr_res and ocr_res[0]:
                        best_text, best_conf = None, 0
                        for line in ocr_res[0]:
                            text, conf = line[1]
                            if is_valid_bib(text) and conf > best_conf:
                                # Normalize: O to 0, remove non-digits
                                best_text = text.strip().upper().replace(" ", "").replace("O", "0").replace("o", "0")
                                best_text = ''.join(c for c in best_text if c.isdigit())
                                # Must be exactly 4 digits
                                if len(best_text) == 4:
                                    best_conf = conf
                        
                        if best_text:
                            detected_bibs.append({
                                'bib': best_text,
                                'confidence': best_conf,
                                'bbox': (x1o, y1o, x2o, y2o)
                            })
                            
                            # Draw BIB detection on frame
                            cv2.rectangle(frame, (x1o, y1o), (x2o, y2o), (255, 0, 0), 2)
                            cv2.putText(
                                frame, f"BIB: {best_text}",
                                (x1o, max(20, y1o - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                (255, 0, 0), 2
                            )
                except Exception as e:
                    if frame_count % 100 == 0:
                        print(f"[{cam_id}] OCR error: {e}")
            
            # ==================== SAVE DETECTED BIBS TO MONGODB ====================
            # Save BIB detections with rate limiting (similar to face saves)
            for bib_data in detected_bibs:
                bib_num = bib_data['bib']
                key = (cam_id, bib_num, 'bib')  # Different key to separate from face detections
                current_time = time.time()
                
                if key not in save_times:
                    save_times[key] = []
                
                save_times[key] = [t for t in save_times[key] if current_time - t < SAVE_WINDOW_SEC]
                
                if len(save_times[key]) < MAX_SAVES_PER_10_SEC and saved_counts.get(key, 0) < MAX_FRAMES_PER_LAP:
                    try:
                        _, img_encoded = cv2.imencode('.jpg', frame)
                        img_id = fs.put(img_encoded.tobytes())
                        
                        timestamp_ms = video_time_to_millis_since_midnight(video_dt)
                        if batch_list and len(batch_list) == 1 and str(batch_list[0]).isdigit():
                            current_batch_key = int(batch_list[0])
                        else:
                            current_batch_key = "_".join(sorted(batch_list)) if batch_list else None
                        
                        doc = {
                            "bib_number": bib_num,
                            "pet_date": date,
                            "batch_no": current_batch_key,
                            "timestamp": timestamp_ms,
                            "camera_id": cam_id,
                            "image": img_id,
                            "detection_type": "bib",  # Mark as BIB detection
                            "bib_confidence": float(bib_data['confidence']),
                            "ai_unique_id": uuid.uuid4().hex,
                            "source": "bib"  # Source identifier for BIB detection
                        }
                        db_queue.put((collection, doc))
                        
                        save_times[key].append(current_time)
                        saved_counts[key] = saved_counts.get(key, 0) + 1
                        
                        print(f"[{cam_id}] SAVED BIB {bib_num} (conf: {bib_data['confidence']:.2f}) @ {video_dt.strftime('%H:%M:%S.%f')[:-3]}")
                    except Exception as e:
                        print(f"BIB save error: {e}")
            
            # ==================== FACE RECOGNITION ====================
            # Filter faces by size - ignore very small faces (too distant/blurry)
            valid_faces = []
            for face in faces:
                x1, y1, x2, y2 = face.bbox
                face_w = x2 - x1
                face_h = y2 - y1
                
                if face_w >= MIN_FACE_SIZE and face_h >= MIN_FACE_SIZE:
                    face.quality_score = face_w * face_h
                    valid_faces.append(face)
            
            valid_faces.sort(key=lambda f: f.quality_score, reverse=True)
            
            # DEBUG: Log filtering results
            if len(faces) > 0 and frame_count % 50 == 0:
                print(f"[{cam_id}] DEBUG: {len(faces)} faces detected, {len(valid_faces)} valid (size >= {MIN_FACE_SIZE}px)")
                if len(valid_faces) > 0:
                    print(f"[{cam_id}] DEBUG: Largest face size: {int(valid_faces[0].quality_score**0.5)}px")
            
            if len(valid_faces) == 0 and len(faces) > 0 and frame_count % 100 == 0:
                print(f"[{cam_id}] ⚠️ All {len(faces)} faces too small (< {MIN_FACE_SIZE}px) in frame {frame_count}")
            
            for face in valid_faces:
                # Get embedding from antelopev2
                emb = recognition_model.get_embedding(frame, face.kps)
                if emb is None:
                    if frame_count % 100 == 0:
                        print(f"[{cam_id}] ⚠️ Failed to extract embedding")
                    continue
                faiss.normalize_L2(emb)

                index = faiss_indices.get(cam_id)
                best_bib = "UID"
                similarity_score = 0.0
                
                if index and index.ntotal > 0:
                    D, I = index.search(emb, k=min(TOP_K_MATCHES, index.ntotal))
                    
                    # DEBUG: Log similarity scores
                    if frame_count % 50 == 0:
                        print(f"[{cam_id}] DEBUG: Top match similarity: {D[0][0]:.3f}, threshold: {SIMILARITY_THRESHOLD}")
                    
                    if D[0][0] >= SIMILARITY_THRESHOLD:
                        best_bib = str(registered_ids[cam_id][I[0][0]]).zfill(4)  # Format with leading zeros
                        similarity_score = D[0][0]
                        
                        if frame_count % 50 == 0:
                            print(f"[{cam_id}] ✅ Match: {best_bib}, similarity: {similarity_score:.3f}, top3: {D[0][:min(3, len(D[0]))]}")
                    else:
                        if frame_count % 100 == 0:
                            print(f"[{cam_id}] ❌ No match: best similarity {D[0][0]:.3f} < threshold {SIMILARITY_THRESHOLD}")
                else:
                    if frame_count % 100 == 0:
                        print(f"[{cam_id}] ⚠️ No FAISS index loaded for this camera")

                x1, y1, x2, y2 = map(int, face.bbox)
                
                color = (0, 255, 0) if best_bib != "UID" else (0, 0, 255)
                # Removed cv2.rectangle for face to keep overlay clean
                
                label = f"{best_bib} ({similarity_score:.2f})" if best_bib != "UID" else "UID"
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_DUPLEX, 1.5, color, 3)

                # Save only matched faces with rate limiting
                if best_bib != "UID":
                    key = (cam_id, best_bib)
                    current_time = time.time()

                    if key not in save_times:
                        save_times[key] = []

                    save_times[key] = [t for t in save_times[key] if current_time - t < SAVE_WINDOW_SEC]

                    if len(save_times[key]) < MAX_SAVES_PER_10_SEC and saved_counts.get(key, 0) < MAX_FRAMES_PER_LAP:
                        try:
                            _, img_encoded = cv2.imencode('.jpg', frame)
                            img_id = fs.put(img_encoded.tobytes())

                            timestamp_ms = video_time_to_millis_since_midnight(video_dt)
                            if batch_list and len(batch_list) == 1 and str(batch_list[0]).isdigit():
                                current_batch_key = int(batch_list[0])
                            else:
                                current_batch_key = "_".join(sorted(batch_list)) if batch_list else None

                            doc = {
                                "bib_number": best_bib,
                                "pet_date": date,
                                "batch_no": current_batch_key,
                                "timestamp": timestamp_ms,
                                "camera_id": cam_id,
                                "image": img_id,
                                "detection_type": "face",  # Mark as face recognition
                                "face_similarity": float(similarity_score),
                                "ai_unique_id": uuid.uuid4().hex,
                                "source": "face"  # Source identifier for face recognition
                            }
                            db_queue.put((collection, doc))

                            save_times[key].append(current_time)
                            saved_counts[key] = saved_counts.get(key, 0) + 1

                            print(f"[{cam_id}] SAVED {best_bib} @ {video_dt.strftime('%H:%M:%S.%f')[:-3]}")
                        except Exception as e:
                            print(f"Save error: {e}")

            if display:
                resized = cv2.resize(frame, (1280, 720))
                cv2.imshow(cam_id, resized)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    cap.release()
                    cv2.destroyAllWindows()
                    return

            last_pts_ms = pts_ms

        cap.release()
        
        # CRITICAL FIX: Always advance forward, never backward!
        # Calculate time elapsed in this segment
        time_advanced = (last_valid_video_dt - current_begin).total_seconds()
        
        if frame_count == 0:
            # No frames received - likely a gap in NVR footage
            print(f"[{cam_id}] 🔴 GAP DETECTED: No frames received, skipping forward {MIN_ADVANCE_SEC}s")
            current_begin += timedelta(seconds=MIN_ADVANCE_SEC)
        elif time_advanced < MIN_ADVANCE_SEC:
            # Got some frames but less than minimum - ensure minimum advancement
            print(f"[{cam_id}] ⚠️ Short segment ({time_advanced:.1f}s), advancing to minimum {MIN_ADVANCE_SEC}s")
            current_begin += timedelta(seconds=MIN_ADVANCE_SEC)
        else:
            # Normal advancement - move to last processed time + small buffer
            current_begin = last_valid_video_dt + timedelta(seconds=1)
            print(f"[{cam_id}] ✅ Segment processed {time_advanced:.1f}s, continuing from {current_begin.strftime('%H:%M:%S')}")
        
        # Safety check: ensure we never go backward
        if current_begin <= segment_start_time:
            print(f"[{cam_id}] 🛡️ SAFETY: Time would go backward, forcing +{MIN_ADVANCE_SEC}s advance")
            current_begin = segment_start_time + timedelta(seconds=MIN_ADVANCE_SEC)

    print(f"[{cam_id}] ✅ Playback completed - reached end time")
    if display:
        cv2.destroyWindow(cam_id)

# ==================== RTSP PARSER ====================
def parse_rtsp_url(full_rtsp):
    if '?' not in full_rtsp:
        raise ValueError("No query parameters in RTSP URL")
    base_url, query = full_rtsp.split('?', 1)
    params = parse_qs(query)
    begin_time = params.get('beginTime', [None])[0]
    end_time = params.get('endTime', [None])[0]
    if not begin_time or not end_time:
        raise ValueError("Missing beginTime/endTime")
    begin_dt = datetime.strptime(begin_time, "%Y%m%dT%H%M%S")
    end_dt = datetime.strptime(end_time, "%Y%m%dT%H%M%S")
    return base_url, begin_dt, end_dt

# ==================== MAIN ====================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cam_id", required=True)
    parser.add_argument("--rtsp", required=True)
    parser.add_argument("--venue", default=None)
    parser.add_argument("--date", default=None)
    parser.add_argument("--batch_no", nargs="+", default=[])
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--gpu_id", type=int, default=0)
    args = parser.parse_args()

    if args.batch_no and (not args.venue or not args.date):
        print(f"❌ [{args.cam_id}] Venue and date required when using batch_no")
        sys.exit(1)

    try:
        base_rtsp, begin_dt, end_dt = parse_rtsp_url(args.rtsp)
        print(f"[{args.cam_id}] Playback: {begin_dt.strftime('%H:%M:%S')} → {end_dt.strftime('%H:%M:%S')}")
    except Exception as e:
        print(f"❌ [{args.cam_id}] RTSP parse error: {e}")
        sys.exit(1)

    thread = threading.Thread(
        target=playback_stream,
        args=(args.cam_id, base_rtsp, begin_dt, end_dt, args.venue, args.date, args.batch_no),
        kwargs={"display": args.display, "gpu_id": args.gpu_id},
        daemon=False  # Changed to False so thread completion is properly detected
    )
    thread.start()
    print(f"[{args.cam_id}] Stream started")

    try:
        thread.join()  # Wait for thread to complete
        print(f"\n[{args.cam_id}] ✅ Processing completed successfully")
        sys.exit(0)  # Explicitly exit when done
    except KeyboardInterrupt:
        print(f"\n[{args.cam_id}] Shutting down...")
        sys.exit(0)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n⚠️  Process stopped by user (Ctrl+C)")
    except Exception as e:
        print(f"\n❌ Error occurred: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("\n" + "=" * 60)
        print("Process has completed or stopped.")
        print("Press any key to close this window...")
        try:
            input()
        except:
            import time
            time.sleep(5)