import os
import sys

# Suppress verbose logging from ONNX Runtime and InsightFace
os.environ['ORT_LOGGING_LEVEL'] = '3'  # 3 = ERROR only
os.environ['GLOG_minloglevel'] = '3'  # Suppress GLOG messages
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow messages

import cv2
import time
import uuid
import argparse
import threading
import numpy as np
import faiss
import pymysql
import pymongo
from gridfs import GridFS
from insightface.app import FaceAnalysis
from datetime import datetime, timedelta
from queue import Queue
from urllib.parse import parse_qs
import json
import onnxruntime as ort
from insightface.utils.face_align import norm_crop
import torch
from ultralytics import YOLO
from paddleocr import PaddleOCR
import re
import base64
import warnings
import logging

# Suppress warnings and verbose logging
warnings.filterwarnings('ignore')
logging.getLogger('insightface').setLevel(logging.ERROR)
logging.getLogger('onnxruntime').setLevel(logging.ERROR)
logging.getLogger('ultralytics').setLevel(logging.ERROR)

# Set ONNX Runtime log level to ERROR only
ort.set_default_logger_severity(3)

# ==================== TIMESTAMP CONFIGURATION ====================
TIMESTAMP_CONFIG_FILE = "timestamp_config.json"

def load_timestamp_config():
    """Load timestamp configuration from JSON file"""
    if os.path.exists(TIMESTAMP_CONFIG_FILE):
        with open(TIMESTAMP_CONFIG_FILE, 'r') as f:
            return json.load(f)
    # Default config
    return {
        "use_ocr_timestamp": True,
        "video_start_time": "10:00:00"
    }

# Load timestamp config at startup
timestamp_config = load_timestamp_config()
USE_OCR_TIMESTAMP = timestamp_config.get("use_ocr_timestamp", True)
VIDEO_START_TIME = timestamp_config.get("video_start_time", "10:00:00")

print(f"🕐 Timestamp Mode: {'OCR' if USE_OCR_TIMESTAMP else 'Calculated'}")
if not USE_OCR_TIMESTAMP:
    print(f"   Video Start Time: {VIDEO_START_TIME}")

# ==================== MUMBAI MODE PROGRESSIVE DOWNLOAD ====================
DOWNLOAD_INTERVAL_SECONDS = 300  # 5 minutes - check for new images
BATCH_PROGRESSION_SECONDS = 1200  # 20 minutes - move to next batch
download_timer = None
batch_progression_timer = None
current_batch_tracker = {}  # Track current batch per camera

def load_region_config():
    """Load region configuration to check if Mumbai Mode is active"""
    region_config_file = "region_config.json"
    if os.path.exists(region_config_file):
        with open(region_config_file, 'r') as f:
            return json.load(f)
    return {"mumbai_mode": False}

def download_next_batch_mumbai(venue, date, save_dir, batch_list=None, batch_size=50):
    """Download next batch of registration images for Mumbai Mode (progressive)"""
    from db_manager import db_manager
    
    batch_info = f" (Priority: {batch_list})" if batch_list else ""
    print(f"\n📥 Mumbai Mode: Downloading next {batch_size} registration images{batch_info}...")
    
    conn = db_manager.get_mysql_connection()
    if not conn:
        print("❌ Cannot download registration images - MySQL connection failed")
        return 0
    
    try:
        cursor = conn.cursor()
        
        # Progressive batch downloading: Download 3 batches at a time from selected batches
        if batch_list and len(batch_list) > 0:
            # Check which batches are already downloaded by checking folder existence
            downloaded_batches = []
            pending_batches = []
            
            for batch in batch_list:
                batch_folder = os.path.join(save_dir, f"batch_{batch}")
                if os.path.exists(batch_folder) and len(os.listdir(batch_folder)) > 0:
                    downloaded_batches.append(batch)
                else:
                    pending_batches.append(batch)
            
            if not pending_batches:
                print(f"   ✅ All selected batches already downloaded: {batch_list}")
                cursor.close()
                db_manager.return_mysql_connection(conn)
                return 0
            
            # Download next 3 batches from pending list
            batches_to_download = pending_batches[:3]
            print(f"   📦 Downloading next 3 batches: {batches_to_download}")
            print(f"   ✅ Already downloaded: {downloaded_batches}")
            print(f"   ⏳ Remaining: {pending_batches[3:]}")
            
            batch_placeholders = ",".join(["%s"] * len(batches_to_download))
            batch_params = batches_to_download
            batch_filter = f"AND lrr.batch IN ({batch_placeholders})"
        else:
            print("   Downloading from ALL batches (no priority)")
            batch_params = []
            batch_filter = ""
        
        # Fetch BIB list with images (no tracker, will check file system instead)
        print(f"   Fetching BIB list...")
        bib_query = f"""
            SELECT DISTINCT lrr.bib
            FROM candidate cd
            LEFT JOIN petlocation pl ON cd.pet_location_id = pl.pet_location_id
            LEFT JOIN petdates pd ON cd.pet_date = pd.pet_date_id
            JOIN longrunresults lrr ON cd.roll_no = lrr.roll_no
            WHERE pd.pet_date = %s
              AND pl.pet_location_id = %s
              {batch_filter}
            ORDER BY lrr.batch, lrr.bib
            LIMIT %s
        """
        bib_params = [date, venue] + batch_params + [batch_size * 2]
        
        cursor.execute(bib_query, bib_params)
        bib_list = [row[0] for row in cursor.fetchall()]
        
        if not bib_list:
            print(f"   No new BIBs found to download")
            cursor.close()
            db_manager.return_mysql_connection(conn)
            return 0
        
        print(f"   Found {len(bib_list)} BIBs to download")
        
        # STEP 2: Fetch images one by one (slower but won't timeout)
        print(f"   Step 2: Downloading images...")
        rows = []
        # Always download ALL BIBs from the query (no limit for selected batches)
        download_limit = len(bib_list)
        for bib in bib_list[:download_limit]:
            try:
                # Get image AND batch number for the specific event date
                img_query = """
                    SELECT i.imagedata_face, lrr.batch
                    FROM candidate cd
                    LEFT JOIN imagedata i ON cd.roll_no = i.roll_no
                    JOIN longrunresults lrr ON cd.roll_no = lrr.roll_no
                    JOIN petdates pd ON cd.pet_date = pd.pet_date_id
                    JOIN petlocation pl ON cd.pet_location_id = pl.pet_location_id
                    WHERE lrr.bib = %s
                      AND pd.pet_date = %s
                      AND pl.pet_location_id = %s
                      AND i.imagedata_face IS NOT NULL
                    LIMIT 1
                """
                cursor.execute(img_query, (bib, date, venue))
                result = cursor.fetchone()
                if result and result[0]:
                    rows.append((bib, result[0], result[1]))  # (bib, image, batch)
            except Exception as e:
                print(f"   ✗ Failed to fetch image for BIB {bib}: {e}")
                continue
        
        print(f"📊 Successfully fetched {len(rows)} images")
        
        downloaded = 0
        new_bibs = []
        skipped = 0
        
        for bib, imgdata, batch_num in rows:
            # Download ALL fetched images (no limit)
            if not imgdata:
                continue
            
            # Create batch-specific folder: save_dir/batch_XX/
            batch_folder = os.path.join(save_dir, f"batch_{batch_num}")
            os.makedirs(batch_folder, exist_ok=True)
            
            path = os.path.join(batch_folder, f"{bib}.jpg")
            
            # Skip if file already exists
            if os.path.exists(path):
                skipped += 1
                continue
            
            try:
                # Handle base64 encoded images
                if isinstance(imgdata, str):
                    if "," in imgdata:
                        imgdata = imgdata.split(",", 1)[1]
                    img_bytes = base64.b64decode(imgdata)
                elif isinstance(imgdata, bytes):
                    img_bytes = imgdata
                else:
                    continue
                
                with open(path, "wb") as f:
                    f.write(img_bytes)
                downloaded += 1
                
                if downloaded <= 5:  # Show first 5
                    print(f"   ✓ Downloaded BIB {bib} (batch {batch_num})")
                elif downloaded == batch_size:
                    print(f"   ✓ Downloaded BIB {bib} (batch complete)")
                    
            except Exception as e:
                print(f"   ✗ Failed BIB {bib}: {e}")
        
        cursor.close()
        db_manager.return_mysql_connection(conn)
        
        print(f"✅ Downloaded: {downloaded} new images (skipped {skipped} existing)")
        
        # Reload FAISS indices for all active cameras if new images were downloaded
        if downloaded > 0:
            reload_faiss_indices_for_all_cameras(save_dir)
        elif downloaded == 0 and skipped == 0:
            print(f"⚠️  No more images available to download")
        
        return downloaded
        
    except Exception as e:
        print(f"❌ Error downloading registration images: {e}")
        import traceback
        traceback.print_exc()
        if conn:
            db_manager.return_mysql_connection(conn)
        return 0

def schedule_next_download(venue, date, save_dir, batch_list=None):
    """Schedule next download after 20 minutes"""
    global download_timer
    
    # Check if still in Mumbai Mode
    region_config = load_region_config()
    if not region_config.get("mumbai_mode", False):
        print("🛑 Mumbai Mode disabled - stopping auto-download")
        return
    
    print(f"⏰ Next download scheduled in {DOWNLOAD_INTERVAL_SECONDS // 60} minutes...")
    
    def download_and_reschedule():
        download_next_batch_mumbai(venue, date, save_dir, batch_list)
        schedule_next_download(venue, date, save_dir, batch_list)
    
    download_timer = threading.Timer(DOWNLOAD_INTERVAL_SECONDS, download_and_reschedule)
    download_timer.daemon = True
    download_timer.start()

def start_mumbai_auto_download(venue, date, save_dir, batch_list=None, initial_batch_size=100):
    """
    Start automatic download for Mumbai Mode with adaptive batch sizing
    
    Args:
        venue: Location ID
        date: Event date
        save_dir: Directory to save images
        batch_list: List of batch numbers to download from
        initial_batch_size: Initial number of images to download (default 100)
    """
    region_config = load_region_config()
    if not region_config.get("mumbai_mode", False):
        return
    
    batch_info = f" (Priority: {batch_list})" if batch_list else ""
    print("\n" + "="*60)
    print(f"🚀 Mumbai Mode: Starting Auto-Download{batch_info}")
    print(f"   Initial batch size: {initial_batch_size} images")
    print(f"   Interval: Every 20 minutes")
    print(f"   Strategy: Selected batches first, then all remaining batches")
    print("="*60)
    
    # First download with larger initial batch
    downloaded = download_next_batch_mumbai(venue, date, save_dir, batch_list, batch_size=initial_batch_size)
    
    # If we downloaded the full batch, there might be more - download again
    if downloaded >= initial_batch_size:
        print(f"\n🔄 Full batch downloaded, fetching more...")
        download_next_batch_mumbai(venue, date, save_dir, batch_list, batch_size=initial_batch_size)
    
    # Schedule subsequent downloads with normal batch size
    schedule_next_download(venue, date, save_dir, batch_list)


def stop_mumbai_auto_download():
    """Stop the auto-download timer"""
    global download_timer
    if download_timer:
        download_timer.cancel()
        download_timer = None
        print("🛑 Mumbai Mode auto-download stopped")

def reload_faiss_indices_for_all_cameras(folder):
    """Reload FAISS indices for all active cameras with new registration images"""
    print(f"\n🔄 Reloading FAISS indices with new registration images...")
    
    # Get all active camera IDs
    active_cameras = list(face_apps.keys())
    active_cameras = [cam for cam in active_cameras if not cam.endswith("_recognition")]
    
    if not active_cameras:
        print("   ⚠️  No active cameras found")
        return
    
    reloaded_count = 0
    for cam_id in active_cameras:
        face_app = face_apps.get(cam_id)
        recognition_model = face_apps.get(f"{cam_id}_recognition")
        
        if face_app and recognition_model:
            print(f"   🔄 Reloading FAISS index for Camera {cam_id}...")
            load_faces_into_faiss(folder, face_app, recognition_model, cam_id)
            reloaded_count += 1
    
    if reloaded_count > 0:
        print(f"✅ Reloaded FAISS indices for {reloaded_count} camera(s)")
    else:
        print(f"   ⚠️  No FAISS indices reloaded")

# ==================== CONFIG ====================
DECODE_W, DECODE_H = 640, 640
FACE_DET_SIZE = (640, 640)       # Larger detection size for better face detection on distant/small faces
FACE_SIMILARITY_THRESHOLD = 0.35 # Tuned for glintr100 (lower = more detections)
MIN_FACE_SIZE = 25               # Slightly smaller to catch more faces at distance
MIN_FACE_DET_SCORE = 0.5         # Minimum detection confidence to filter garbage detections
TOP_K_MATCHES = 1              # Compare top 3 candidates for better accuracy
SKIP_EVERY_N_FRAMES = 4          # Skip every 4th frame (60fps→45 processed, 30fps→~22 processed)
DISPLAY_EVERY_N_FRAMES = 2       # Display every 2nd frame = 30fps from 60fps
MAX_FRAMES_PER_LAP = 300
MAX_SAVES_PER_10_SEC = 5         # Allows exactly 5 rapid-fire burst saves 
SAVE_WINDOW_SEC = 10

# BIB Detection Config - Optimized for groups
BIB_CONF_PERSON = 0.15           # Person detection threshold
BIB_MIN_CONFIDENCE = 0.50      # BIB OCR confidence threshold
BIB_ANNOTATE_CONFIDENCE = 0.70   # Only annotate BIB on frame if conf >= this
BIB_CHEST_TOP = 0.15
BIB_CHEST_BOTTOM = 0.45
MAX_PEOPLE_PER_FRAME = 25        # Max people per frame

BATCH_CONFIG_DIR = "batch_configs"
os.makedirs(BATCH_CONFIG_DIR, exist_ok=True)

# ==================== DB CONFIG ====================
keys = {}
config_file = "mongodb_config.properties"
if os.path.exists(config_file):
    with open(config_file, encoding="utf-8", errors="ignore") as f:
        for line in f:
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                keys[k.strip()] = v.strip()

client = pymongo.MongoClient(keys.get("mongo_uri", "mongodb://localhost:27017/"))

# Global variables for dynamic database access
current_mdb = None
current_face_col = None
current_fs = None

def get_dynamic_database(location_id, date, location_name=None):
    """Create/get MongoDB database based on location and date"""
    global current_mdb, current_face_col, current_fs
    
    # Use config.database_name which correctly appends the date (YYYY_MM_DD)
    # e.g. "Bihar_begusrai" + "_2026_04_20" → "Bihar_begusrai_2026_04_20"
    from config import config as _cfg
    
    # If a specific date is passed from the UI (--date arg), ensure PET_DATE
    # env var is set so config.database_name uses the correct event date
    # (not just today's system date which could differ for replays)
    if date and not os.environ.get('PET_DATE'):
        os.environ['PET_DATE'] = date
        print(f"[INFO] PET_DATE set from --date arg: {date}")
    
    config_db_name = _cfg.database_name  # always has date suffix

    if config_db_name:
        db_name = config_db_name
    else:
        # Fallback to dynamic naming
        region_config = load_region_config()
        region_prefix = "Maharashtra" if region_config.get("mumbai_mode", False) else "Rajasthan"
        
        date_formatted = date.replace('-', '_')
        if location_name:
            clean_location = re.sub(r'[^a-zA-Z0-9]', '_', location_name)
            clean_location = re.sub(r'_+', '_', clean_location).strip('_')
            max_location_len = 63 - len(region_prefix) - len(date_formatted) - 2
            if len(clean_location) > max_location_len:
                clean_location = clean_location[:max_location_len].rstrip("_")
            db_name = f"{region_prefix}_{clean_location}_{date_formatted}"
        else:
            db_name = f"{region_prefix}_Location{location_id}_{date_formatted}"
    
    print(f"[INFO] Using database: {db_name}")
    
    # Get/create database
    current_mdb = client[db_name]
    current_face_col = current_mdb[keys.get("face_recognition_tablename", "face_recognition_results")]
    current_fs = GridFS(current_mdb, "images")
    
    return current_mdb, current_face_col, current_fs
db = client[keys.get("database_name", "face_recognition")]
collection = db[keys.get("face_recognition_tablename", "face_recognition_results")]
fs = GridFS(db, "images")

# ==================== GLOBAL STATE ====================
faiss_indices = {}
registered_ids = {}
face_apps = {}
bib_engines = {}
saved_counts = {}
save_times = {}
last_detection_time = {}  # Track last detection time for each BIB/Face ID
DETECTION_COOLDOWN_SEC = 5  # Increased from 3 to 5 seconds to reduce false positives
db_queue = Queue()

# Frame processing queue for async detection
frame_queue = Queue(maxsize=30)  # Increased to handle busy scenes with many people
latest_annotated_frame = {}  # Store latest annotated frame per camera
processing_active = {}  # Track if processing thread is active

# ==================== DB WORKER ====================
def db_worker():
    while True:
        doc = db_queue.get()
        try:
            # Use current_face_col which is set dynamically
            if current_face_col is not None:
                current_face_col.insert_one(doc)
            else:
                print(f"❌ No database selected - cannot insert document")
        except Exception as e:
            print(f"❌ Mongo insert error: {e}")
        db_queue.task_done()

threading.Thread(target=db_worker, daemon=True).start()

# ==================== ASYNC FRAME PROCESSOR ====================
def frame_processor_worker(cam_id, venue, date, batch_list, begin_dt):
    """Background worker that processes frames asynchronously"""
    print(f"[{cam_id}] 🔄 Frame processor thread started")
    
    while processing_active.get(cam_id, False):
        try:
            # Get frame from queue (with timeout to allow checking active flag)
            item = frame_queue.get(timeout=0.5)
            if item is None:  # Poison pill to stop thread
                break
            
            frame, video_dt = item
            
            # Process frame with detection (this is slow but runs in background)
            try:
                annotated = process_frame_integrated(
                    frame, cam_id, video_dt, venue, date, batch_list, begin_dt,
                    display=True, detection_only=False
                )
                
                # Store result for display thread (non-blocking update)
                latest_annotated_frame[cam_id] = (annotated, video_dt)
            except Exception as e:
                print(f"[{cam_id}] ⚠️ Processing error: {e}")
            
            frame_queue.task_done()
            
        except:
            # Queue empty or timeout - continue loop
            continue
    
    print(f"[{cam_id}] 🛑 Frame processor thread stopped")

def video_time_to_millis_since_midnight(video_dt, begin_dt=None):
    """
    Convert video datetime to milliseconds since midnight.
    
    Args:
        video_dt: datetime object representing current video time
        begin_dt: datetime object representing video start time from UI (for calculated mode)
    
    Returns:
        Milliseconds since midnight
    """
    if USE_OCR_TIMESTAMP:
        # OCR Mode: Use video's actual time
        return (video_dt.hour * 3600 + video_dt.minute * 60 + video_dt.second) * 1000 + video_dt.microsecond // 1000
    else:
        # Calculated Mode: Use begin_dt from UI + elapsed time
        if begin_dt is None:
            # Fallback to config file if begin_dt not provided
            start_h, start_m, start_s = map(int, VIDEO_START_TIME.split(':'))
            start_ms = (start_h * 3600 + start_m * 60 + start_s) * 1000
            elapsed_ms = (video_dt.hour * 3600 + video_dt.minute * 60 + video_dt.second) * 1000 + video_dt.microsecond // 1000
        else:
            # Use begin_dt from UI (the start time user selected)
            start_ms = (begin_dt.hour * 3600 + begin_dt.minute * 60 + begin_dt.second) * 1000
            
            # Calculate elapsed time from video start
            elapsed_seconds = (video_dt - begin_dt).total_seconds()
            elapsed_ms = int(elapsed_seconds * 1000)
        
        # Calculate actual timestamp: start_time + elapsed_time
        actual_ms = start_ms + elapsed_ms
        
        # Handle overflow (past midnight)
        if actual_ms >= 86400000:  # 24 hours in milliseconds
            actual_ms = actual_ms % 86400000
        
        return actual_ms

# ==================== FACE RECOGNITION MODEL ====================
class FaceRecognitionModel:
    """Universal ONNX model wrapper for face recognition"""
    def __init__(self, model_file, gpu_id=0):
        if not os.path.exists(model_file):
            print(f"⚠️ Model not found: {model_file}")
            self.session = None
            return
            
        providers = [
            ('CUDAExecutionProvider', {'device_id': gpu_id}),
            'CPUExecutionProvider'
        ]
        
        # Create session options to suppress verbose output
        sess_options = ort.SessionOptions()
        sess_options.log_severity_level = 3  # ERROR only
        
        try:
            self.session = ort.InferenceSession(
                model_file, 
                providers=providers,
                sess_options=sess_options
            )
            input_shape = self.session.get_inputs()[0].shape
            self.input_size = (input_shape[2], input_shape[3]) if len(input_shape) == 4 else (112, 112)
            model_name = os.path.basename(model_file)
            print(f"✅ Face Recognition Model loaded: {model_name}")
        except Exception as e:
            print(f"❌ Failed to load model {model_file}: {e}")
            self.session = None

    def get_embedding(self, img, kps):
        if self.session is None:
            return None
            
        try:
            aimg = norm_crop(img, kps, image_size=self.input_size[0])
            input_data = cv2.cvtColor(aimg, cv2.COLOR_BGR2RGB)
            input_data = input_data.astype(np.float32)
            input_data = (input_data - 127.5) / 127.5
            input_data = np.transpose(input_data, (2, 0, 1))
            input_data = np.expand_dims(input_data, axis=0).astype(np.float32)
            
            input_name = self.session.get_inputs()[0].name
            embedding = self.session.run(None, {input_name: input_data})[0]
            
            embedding = embedding.flatten()
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding /= norm
            
            return embedding.reshape(1, -1)
            
        except Exception as e:
            print(f"⚠️ Embedding extraction failed: {e}")
            return None

# ==================== BIB DETECTION ENGINE ====================
class BibDetectionEngine:
    """Optimized BIB detection with YOLO + OCR"""
    
    def __init__(self, gpu_id=0):
        self.gpu_id = gpu_id
        self.yolo_model = None
        self.ocr_engine = None
        self.detect_w = 1280
        self.detect_h = 1280
        self._initialize_models()
    
    def _initialize_models(self):
        print(f"🔧 Initializing BIB Detection on GPU {self.gpu_id}...")
        
        try:
            # Check if YOLO model file exists
            yolo_model_path = "yolov8n.pt"
            if not os.path.exists(yolo_model_path):
                print(f"⚠️ YOLO model not found at {yolo_model_path}, will download automatically...")
            
            # Suppress YOLO verbose output
            self.yolo_model = YOLO(yolo_model_path, verbose=False)
            print(f"✅ YOLO model loaded successfully")
            
            # Suppress PaddleOCR verbose output - use mobile models
            self.ocr_engine = PaddleOCR(
                lang="en",
                use_angle_cls=True,
                use_gpu=True,
                show_log=False,
                det_model_dir=None,  # Use default
                rec_model_dir=None,  # Use default
                cls_model_dir=None   # Use default
            )
            print(f"✅ PaddleOCR initialized successfully")
            print(f"✅ BIB Detection initialized on GPU {self.gpu_id}")
        except Exception as e:
            print(f"❌ Failed to initialize BIB detection: {e}")
            raise
    
    def is_valid_bib(self, text):
        """Flexible validation: 1-4 digits, will be normalized to 4 digits"""
        t = text.strip().replace(" ", "").replace("O", "0").replace("o", "0")
        # Remove any non-digit characters
        t = ''.join(c for c in t if c.isdigit())
        
        # Must be 1-4 digits (will be padded to 4)
        is_valid = len(t) >= 1 and len(t) <= 4
        
        if is_valid:
            # Removed verbose validation log
            pass
        else:
            # Removed verbose rejection log
            pass
        
        return is_valid
    
    def detect_and_recognize(self, frame):
        if self.yolo_model is None:
            print("[DEBUG] BIB Detection: Missing YOLO model")
            return []
        
        if self.ocr_engine is None:
            print("[DEBUG] BIB Detection: OCR engine not initialized")
            return []
        
        # Verify OCR engine has required method
        if not hasattr(self.ocr_engine, 'ocr'):
            print("[ERROR] OCR engine missing 'ocr' method - reinitializing...")
            try:
                self.ocr_engine = PaddleOCR(
                    lang="en",
                    use_angle_cls=True,
                    use_gpu=True,
                    show_log=False
                )
            except Exception as e:
                print(f"[ERROR] Failed to reinitialize OCR: {e}")
                return []
        
        detections = []
        
        try:
            frame_det = cv2.resize(frame, (self.detect_w, self.detect_h))
            sx = frame.shape[1] / self.detect_w
            sy = frame.shape[0] / self.detect_h
            
            results = self.yolo_model(
                frame_det,
                conf=BIB_CONF_PERSON,  # Use config constant
                classes=[0],
                iou=0.45,
                max_det=MAX_PEOPLE_PER_FRAME,  # Use config constant for max people
                verbose=False
            )[0]
            
            for i, box in enumerate(results.boxes.xyxy.cpu().numpy()):
                x1, y1, x2, y2 = map(int, box)
                x1o, x2o = int(x1 * sx), int(x2 * sx)
                y1o, y2o = int(y1 * sy), int(y2 * sy)
                
                h = y2o - y1o
                w = x2o - x1o
                
                # More lenient size filter: person must be at least 15% of frame height (reduced from 20%)
                if h < 0.15 * frame.shape[0]:
                    continue
                
                pad_x = int(0.15 * w)
                cx1 = max(0, x1o + pad_x)
                cx2 = min(frame.shape[1], x2o - pad_x)
                cy1 = int(y1o + BIB_CHEST_TOP * h)
                cy2 = int(y1o + BIB_CHEST_BOTTOM * h)
                
                if cx2 <= cx1 or cy2 <= cy1:
                    continue
                
                chest = frame[cy1:cy2, cx1:cx2]
                if chest.size == 0:
                    continue
                
                # Enhance image for better OCR
                gray = cv2.cvtColor(chest, cv2.COLOR_BGR2GRAY)
                
                # Method 1: Simple upscale
                gray_upscaled = cv2.resize(gray, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
                
                # Method 2: Adaptive threshold
                gray_thresh = cv2.adaptiveThreshold(
                    gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                    cv2.THRESH_BINARY, 11, 2
                )
                gray_thresh = cv2.resize(gray_thresh, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
                
                # Method 3: CLAHE contrast enhancement + upscale
                clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
                gray_clahe = clahe.apply(gray)
                gray_clahe = cv2.resize(gray_clahe, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
                
                best_text, best_conf = None, 0
                
                # Try OCR on all preprocessed versions
                for method_name, gray_img in [("upscaled", gray_upscaled), ("threshold", gray_thresh), ("clahe", gray_clahe)]:
                    try:
                        img = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2BGR)
                        
                        # Call OCR with proper error handling
                        try:
                            ocr_res = self.ocr_engine.ocr(img, cls=False)
                        except AttributeError as ae:
                            if "predict" in str(ae):
                                print(f"   ⚠️ PaddleOCR not properly initialized (missing predict). Skipping OCR.")
                                break  # Skip all methods if OCR is broken
                            raise
                        
                        if ocr_res and isinstance(ocr_res, list) and len(ocr_res) > 0:
                            result = ocr_res[0]
                            all_texts = []
                            all_scores = []
                            
                            if isinstance(result, dict):
                                all_texts = result.get('rec_texts', [])
                                all_scores = result.get('rec_scores', [])
                            elif isinstance(result, list) and result:
                                for line in result:
                                    if isinstance(line, list) and len(line) >= 2:
                                        all_texts.append(line[1][0])
                                        all_scores.append(line[1][1])
                            
                            # Strategy 1: Try each text individually
                            for text, conf in zip(all_texts, all_scores):
                                if self.is_valid_bib(text) and conf >= BIB_MIN_CONFIDENCE and conf > best_conf:
                                    normalized = text.strip().replace(" ", "").replace("O", "0").replace("o", "0")
                                    normalized = ''.join(c for c in normalized if c.isdigit())
                                    if len(normalized) <= 4:
                                        best_text = normalized.zfill(4)
                                        best_conf = conf
                                        print(f"BIB detected: {best_text} (conf: {conf:.2f}, method: {method_name})")
                            
                            # Strategy 2: Concatenate all texts as combined BIB
                            if len(all_texts) > 1:
                                combined = ''.join(all_texts)
                                combined_norm = combined.strip().replace(" ", "").replace("O", "0").replace("o", "0")
                                combined_digits = ''.join(c for c in combined_norm if c.isdigit())
                                avg_conf = sum(s for s in all_scores if s > 0) / max(1, sum(1 for s in all_scores if s > 0))
                                if 1 <= len(combined_digits) <= 4 and avg_conf >= BIB_MIN_CONFIDENCE and avg_conf > best_conf:
                                    best_text = combined_digits.zfill(4)
                                    best_conf = avg_conf
                                    print(f"BIB detected (combined): {best_text} (conf: {avg_conf:.2f}, from: {all_texts})")
                    except Exception as ocr_err:
                        if "predict" in str(ocr_err):
                            print(f"   ⚠️ OCR engine error: PaddleOCR not properly initialized")
                            break  # Stop trying other methods
                        print(f"   OCR error ({method_name}): {ocr_err}")
                
                if best_text:
                    detections.append({
                        'bib': best_text,
                        'bbox': (x1o, y1o, x2o, y2o),
                        'confidence': float(best_conf),
                        'head_position': (x1o + w // 2, y1o)
                    })
        
        except Exception as e:
            print(f"❌ BIB detection error: {e}")
        
        return detections

# ==================== MYSQL ====================
def get_mysql_connection():
    try:
        return pymysql.connect(
            host=keys.get("mysql_host"),
            user=keys.get("mysql_user"),
            port=int(keys.get("mysql_port", "3390")),
            passwd=keys.get("mysql_password"),
            db=keys.get("mysql_db"),
            charset="utf8mb4"
        )
    except Exception as e:
        print(f"❌ MySQL connection failed: {e}")
        return None

# ==================== DOWNLOAD REGISTRATION IMAGES ====================
def batch_num_to_group_name(batch_num):
    """Convert numeric batch number to Bihar Group name (1=Group A, 2=Group B, etc.)"""
    mapping = {
        "1": "Group A", "2": "Group B", "3": "Group C", "4": "Group D",
        1: "Group A", 2: "Group B", 3: "Group C", 4: "Group D",
        "Group A": "Group A", "Group B": "Group B",
        "Group C": "Group C", "Group D": "Group D"
    }
    # Try direct lookup
    if batch_num in mapping:
        return mapping[batch_num]
    # Try as string
    try:
        return mapping.get(str(batch_num), f"Group {batch_num}")
    except:
        return f"Group {batch_num}"


def format_date_for_bihar(date_str):
    """Convert YYYY-MM-DD to DD-MM-YYYY (Bihar DB format)"""
    try:
        if "-" in date_str and len(date_str) == 10:
            parts = date_str.split("-")
            if len(parts[0]) == 4:  # YYYY-MM-DD
                return f"{parts[2]}-{parts[1]}-{parts[0]}"
    except:
        pass
    return date_str  # Return as-is if already in correct format


# ==================== DOWNLOAD REGISTRATION IMAGES ====================
def download_registration_images_from_mysql(venue, date, batch_list, save_dir):
    """Download registration images from Bihar MySQL DB.
    Tables: results (bib, rollno, petshift=GroupX, petdate=DD-MM-YYYY, petlocation)
            capturedphotos (rollno, candidateImage as base64, petlocation, petdate)
    Falls back to local_registration_path from config if MySQL fails or returns 0 images.
    """

    # Normalize save_dir to base folder (strip any batch_ suffix)
    if "batch_" in save_dir:
        parts = save_dir.split(os.sep)
        if "batch_" in parts[-1]:
            base_folder = os.sep.join(parts[:-1])
        else:
            base_folder = save_dir
    else:
        base_folder = save_dir

    # Check existing cache
    total_existing = 0
    for batch_num in batch_list:
        batch_folder = os.path.join(base_folder, f"batch_{batch_num}")
        if os.path.exists(batch_folder):
            existing_files = [f for f in os.listdir(batch_folder)
                              if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            total_existing += len(existing_files)

    if total_existing > 0:
        print(f"✅ Using cached registration images: {total_existing} files across {len(batch_list)} batch(es)")
        return

    print(f"📥 Downloading registration images from MySQL (Bihar DB)...")

    conn = get_mysql_connection()
    if not conn:
        print("❌ Cannot download registration images - MySQL connection failed")
        _fallback_copy_from_local_path(batch_list, base_folder)
        return

    # Bihar date format: DD-MM-YYYY
    bihar_date = format_date_for_bihar(date)
    
    try:
        cursor = conn.cursor()
        total_downloaded = 0
        total_failed = 0

        for batch_num in batch_list:
            group_name = batch_num_to_group_name(batch_num)
            batch_folder = os.path.join(base_folder, f"batch_{batch_num}")
            os.makedirs(batch_folder, exist_ok=True)

            print(f"   Batch {batch_num} → {group_name} | Date: {bihar_date} | Venue: {venue}")

            # Build query: join results with capturedphotos on rollno
            # Filter by runsession, petdate, and optionally petlocation
            if venue:
                query = """
                    SELECT r.bib, cp.candidateImage
                    FROM results r
                    JOIN capturedphotos cp ON r.rollno = cp.rollno
                    WHERE r.runsession = %s
                      AND r.petdate = %s
                      AND r.petlocation = %s
                      AND r.bib IS NOT NULL
                      AND r.bib > 0
                      AND cp.candidateImage IS NOT NULL
                      AND cp.candidateImage != ''
                """
                cursor.execute(query, [batch_num, bihar_date, venue])
            else:
                query = """
                    SELECT r.bib, cp.candidateImage
                    FROM results r
                    JOIN capturedphotos cp ON r.rollno = cp.rollno
                    WHERE r.runsession = %s
                      AND r.petdate = %s
                      AND r.bib IS NOT NULL
                      AND r.bib > 0
                      AND cp.candidateImage IS NOT NULL
                      AND cp.candidateImage != ''
                """
                cursor.execute(query, [batch_num, bihar_date])

            rows = cursor.fetchall()
            print(f"   Found {len(rows)} candidates with images in Batch {batch_num}")

            downloaded = 0
            failed = 0

            for bib_raw, imgdata in rows:
                if not imgdata:
                    failed += 1
                    continue

                # Normalize BIB to 4 digits
                try:
                    bib = str(int(bib_raw)).zfill(4)
                except:
                    bib = str(bib_raw).zfill(4)

                path = os.path.join(batch_folder, f"{bib}.jpg")

                # Skip if already downloaded
                if os.path.exists(path):
                    continue

                try:
                    # candidateImage is base64 encoded (possibly with data URI prefix)
                    if isinstance(imgdata, str):
                        if "," in imgdata:
                            imgdata = imgdata.split(",", 1)[1]
                        imgdata = imgdata.strip()
                        img_bytes = base64.b64decode(imgdata)
                    elif isinstance(imgdata, bytes):
                        img_bytes = imgdata
                    else:
                        failed += 1
                        continue

                    with open(path, "wb") as f:
                        f.write(img_bytes)
                    downloaded += 1

                    if downloaded <= 3:
                        print(f"      ✓ Downloaded BIB {bib}")

                except Exception as e:
                    failed += 1

            total_downloaded += downloaded
            total_failed += failed
            print(f"   {group_name}: Downloaded {downloaded}, Failed: {failed}")

        cursor.close()
        conn.close()
        print(f"✅ Total: Downloaded {total_downloaded} images, Failed: {total_failed}")

        if total_downloaded == 0:
            print("⚠️ MySQL returned 0 images - trying local path fallback...")
            _fallback_copy_from_local_path(batch_list, base_folder)

    except Exception as e:
        print(f"❌ Error downloading registration images: {e}")
        import traceback
        traceback.print_exc()
        if conn:
            conn.close()
        _fallback_copy_from_local_path(batch_list, base_folder)


def _fallback_copy_from_local_path(batch_list, base_folder):
    """Fallback: Copy registration images from local_registration_path configured in properties file.
    Expected structure: {local_registration_path}/batch_{N}/{bib}.jpg"""
    import shutil
    
    # Read local_registration_path from config
    local_path = keys.get("local_registration_path", "").strip()
    
    if not local_path:
        print("⚠️ No local_registration_path configured in properties file - cannot fallback")
        return
    
    if not os.path.exists(local_path):
        print(f"❌ Local registration path does not exist: {local_path}")
        return
    
    print(f"📂 Falling back to local registration path: {local_path}")
    
    total_copied = 0
    
    for batch_num in batch_list:
        # Look for batch subfolder in local path
        local_batch_folder = os.path.join(local_path, f"batch_{batch_num}")
        
        if not os.path.exists(local_batch_folder):
            # Also try without "batch_" prefix (just the number)
            local_batch_folder = os.path.join(local_path, str(batch_num))
        
        if not os.path.exists(local_batch_folder):
            print(f"   ⚠️ Batch {batch_num}: folder not found in local path")
            continue
        
        # Copy images to target folder
        target_batch_folder = os.path.join(base_folder, f"batch_{batch_num}")
        os.makedirs(target_batch_folder, exist_ok=True)
        
        copied = 0
        files = [f for f in os.listdir(local_batch_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        for file in files:
            src = os.path.join(local_batch_folder, file)
            dst = os.path.join(target_batch_folder, file)
            if not os.path.exists(dst):
                shutil.copy2(src, dst)
                copied += 1
        
        total_copied += copied
        print(f"   ✅ Batch {batch_num}: Copied {copied} images from local path")
    
    if total_copied > 0:
        print(f"✅ Total: Copied {total_copied} registration images from local path")
    else:
        print("⚠️ No registration images found in local path")

# ==================== FAISS ====================
def load_faces_from_main_folder(base_folder, app, recognition_model, cam_id):
    """Load faces from main folder (Rajasthan Mode - no batch subfolders)"""
    index = faiss.IndexFlatIP(512)
    ids = []
    loaded = 0
    failed = 0
    
    print(f"[{cam_id}] Loading registration images from main folder...")
    
    if not os.path.exists(base_folder):
        print(f"   ⚠️ Folder not found: {base_folder}")
        faiss_indices[cam_id] = index
        faiss_bib_map[cam_id] = {i: bib for i, bib in enumerate(ids)}
        return
    
    files = [f for f in os.listdir(base_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    if not files:
        print(f"   ⚠️ No images found in {base_folder}")
        faiss_indices[cam_id] = index
        faiss_bib_map[cam_id] = {i: bib for i, bib in enumerate(ids)}
        return
    
    # CRITICAL: Sort files to ensure consistent BIB number mapping
    files.sort()
    
    print(f"   Loading {len(files)} images...")
    
    for file in files:
        bib = os.path.splitext(file)[0]
        path = os.path.join(base_folder, file)
        try:
            img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                failed += 1
                continue
            
            faces = app.get(img)
            if not faces:
                failed += 1
                continue
            
            face = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
            emb = recognition_model.get_embedding(img, face.kps)
            
            if emb is None:
                failed += 1
                continue

            faiss.normalize_L2(emb)
            index.add(emb)
            ids.append(bib)
            loaded += 1
            
        except Exception as e:
            failed += 1
    
    faiss_indices[cam_id] = index
    faiss_bib_map[cam_id] = {i: bib for i, bib in enumerate(ids)}
    
    if loaded > 0:
        print(f"✅ Loaded {loaded} faces into FAISS (Failed: {failed})")
    else:
        print(f"❌ No valid faces loaded ({failed} failed)")


def load_faces_from_batch_folders(base_folder, batch_list, app, recognition_model, cam_id):
    """Load faces from multiple batch folders into single FAISS index"""
    index = faiss.IndexFlatIP(512)
    ids = []
    loaded = 0
    failed = 0
    
    print(f"[{cam_id}] Loading registration images from {len(batch_list)} batch(es)...")
    
    for batch_num in batch_list:
        batch_folder = os.path.join(base_folder, f"batch_{batch_num}")
        
        if not os.path.exists(batch_folder):
            print(f"   ⚠️ Batch {batch_num} folder not found: {batch_folder}")
            continue
        
        files = [f for f in os.listdir(batch_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if not files:
            print(f"   ⚠️ No images in batch {batch_num}")
            continue
        
        # CRITICAL: Sort files to ensure consistent BIB number mapping
        files.sort()
        
        print(f"   Loading batch {batch_num}: {len(files)} images...")
        batch_loaded = 0
        
        for file in files:
            bib = os.path.splitext(file)[0]
            path = os.path.join(batch_folder, file)
            try:
                img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    failed += 1
                    continue
                
                faces = app.get(img)
                if not faces:
                    failed += 1
                    continue
                
                face = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
                emb = recognition_model.get_embedding(img, face.kps)
                
                if emb is None:
                    failed += 1
                    continue

                faiss.normalize_L2(emb)
                index.add(emb)
                ids.append(bib)
                loaded += 1
                batch_loaded += 1
                
            except Exception as e:
                failed += 1
        
        print(f"   ✓ Batch {batch_num}: {batch_loaded} faces loaded")

    if loaded > 0:
        faiss_indices[cam_id] = index
        registered_ids[cam_id] = ids
        print(f"✅ FAISS index ready: {loaded} faces loaded from {len(batch_list)} batch(es), {failed} failed")
    else:
        faiss_indices[cam_id] = None
        registered_ids[cam_id] = []
        print(f"❌ No valid faces loaded ({failed} failed)")

def load_faces_into_faiss(folder, app, recognition_model, cam_id):
    """Legacy function - Load faces from single folder (for backward compatibility)"""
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

    # CRITICAL FIX: Sort files to ensure consistent BIB number mapping
    # Without sorting, os.listdir() returns files in arbitrary order
    # This causes FAISS index positions to map to wrong BIB numbers
    files.sort()  # Sort alphabetically: 0001.jpg, 0002.jpg, etc.
    
    print(f"[{cam_id}] Loading {len(files)} registration images...")
    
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
                failed += 1
                continue
            
            faces = app.get(img)
            if not faces:
                failed += 1
                continue
            
            face = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
            emb = recognition_model.get_embedding(img, face.kps)
            
            if emb is None:
                failed += 1
                continue

            faiss.normalize_L2(emb)
            index.add(emb)
            ids.append(bib)
            loaded += 1
            
            if loaded <= 3:  # Show first 3
                print(f"   ✓ Loaded BIB {bib}")
                
        except Exception as e:
            failed += 1

    if loaded > 0:
        faiss_indices[cam_id] = index
        registered_ids[cam_id] = ids
        print(f"✅ FAISS index ready: {loaded} faces loaded, {failed} failed")
    else:
        faiss_indices[cam_id] = None
        registered_ids[cam_id] = []
        print(f"❌ No valid faces loaded ({failed} failed)")

def draw_text_simple(img, text, position, font_scale=1.0, color=(0, 255, 0)):
    """Draw text with outline for better visibility"""
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 2
    
    x, y = position
    # Draw black outline for contrast
    cv2.putText(img, text, (x, y), font, font_scale, (0, 0, 0), thickness + 2)
    # Draw colored text on top
    cv2.putText(img, text, (x, y), font, font_scale, color, thickness)

# ==================== INTEGRATED PROCESSING ====================
def process_frame_integrated(frame, cam_id, video_dt, venue, date, batch_list, begin_dt=None, display=False, detection_only=False):
    """
    Process frame with BOTH face recognition AND BIB detection
    Overlay: Yellow text for BIB, Green text for Face ID (no boxes, no confidence)
    Flags: face_recognized_flag=1 if face matched, bib_detection_flag=1 if bib detected
    
    Args:
        begin_dt: datetime object representing video start time from UI (for calculated timestamp mode)
        detection_only: If True, only run detection and draw overlays without saving to DB (for smooth preview)
    """
    face_app = face_apps.get(cam_id)
    bib_engine = bib_engines.get(cam_id)
    
    if not face_app or not bib_engine:
        return frame
    
    annotated = frame.copy()
    timestamp_ms = video_time_to_millis_since_midnight(video_dt, begin_dt)
    if batch_list:
        if len(batch_list) == 1:
            current_batch_key = str(batch_list[0])
        else:
            current_batch_key = "_".join(sorted(str(b) for b in batch_list))
    else:
        current_batch_key = None
    
    # ==================== FACE DETECTION ====================
    faces = face_app.get(frame, max_num=MAX_PEOPLE_PER_FRAME)  # Frame is already resized to 640x640
    valid_faces = []
    
    for face in faces:
        x1, y1, x2, y2 = face.bbox
        face_w = x2 - x1
        face_h = y2 - y1
        det_score = getattr(face, 'det_score', 1.0)
        
        if face_w >= MIN_FACE_SIZE and face_h >= MIN_FACE_SIZE and det_score >= MIN_FACE_DET_SCORE:
            face.quality_score = face_w * face_h * det_score
            valid_faces.append(face)
    
    valid_faces.sort(key=lambda f: f.quality_score, reverse=True)
    
    # ==================== BIB DETECTION ====================
    bib_detections = bib_engine.detect_and_recognize(frame)  # Frame is already resized to 640x640
    
    # ==================== MATCH FACES WITH BIBS ====================
    # Create a mapping to track which detections have both face and bib
    # Key: (bib_number, approximate_position)
    combined_detections = {}
    
    # ==================== FACE RECOGNITION ====================
    face_recognition_model = face_apps.get(f"{cam_id}_recognition")
    face_matches = []  # Store face matches: [(bib, similarity, bbox, head_pos)]
    
    for i, face in enumerate(valid_faces):
        if face_recognition_model:
            emb = face_recognition_model.get_embedding(frame, face.kps)
            if emb is None:
                continue
            faiss.normalize_L2(emb)

            index = faiss_indices.get(cam_id)
            best_bib = None
            similarity_score = 0.0
            
            if index and index.ntotal > 0:
                D, I = index.search(emb, k=min(TOP_K_MATCHES, index.ntotal))
                
                if D[0][0] >= FACE_SIMILARITY_THRESHOLD:
                    best_bib = registered_ids[cam_id][I[0][0]]
                    similarity_score = D[0][0]

            if best_bib:
                # Format face_id with EXACTLY 4 digits (pad with zeros)
                best_bib = str(best_bib).zfill(4)
                
                # Validate: must be exactly 4 digits
                if not re.fullmatch(r"[0-9]{4}", best_bib):
                    print(f"[FACE_REJECT] Invalid face_id format: {best_bib}")
                    continue
                
                x1, y1, x2, y2 = map(int, face.bbox)
                head_x = int((x1 + x2) / 2)
                head_y = int(y1)
                face_matches.append((best_bib, similarity_score, (x1, y1, x2, y2), (head_x, head_y)))
    
    # ==================== SHOW UNMATCHED FACES AS "UID" ====================
    # Show UID for faces that didn't match
    if face_recognition_model and len(valid_faces) > len(face_matches):
        unmatched_count = 0
        for i, face in enumerate(valid_faces):
            # Check if this face was matched
            x1, y1, x2, y2 = map(int, face.bbox)
            head_x = int((x1 + x2) / 2)
            head_y = int(y1)
            
            # Check if this position matches any face_match
            is_matched = False
            for _, _, _, (match_x, match_y) in face_matches:
                if abs(head_x - match_x) < 20 and abs(head_y - match_y) < 20:
                    is_matched = True
                    break
            
            if not is_matched and unmatched_count < 5:  # Show up to 5 UIDs
                draw_text_simple(
                    annotated, 
                    "UID", 
                    (head_x - 40, head_y - 15),
                    font_scale=1.0,
                    color=(128, 128, 128)  # GRAY for unidentified
                )
                unmatched_count += 1
    
    # Note: BIB overlays will be drawn later after matching to avoid duplicates
    
    # ==================== MATCH FACES WITH BIBS BY PROXIMITY ====================
    # Try to match faces with bibs based on spatial proximity
    def distance(pos1, pos2):
        return ((pos1[0] - pos2[0]) ** 2 + (pos1[1] - pos2[1]) ** 2) ** 0.5
    
    matched_pairs = []  # [(face_bib, bib_num, face_data, bib_data)]
    used_faces = set()
    used_bibs = set()
    
    # Find close matches (face and bib on same person)
    for i, (face_bib, face_sim, face_bbox, face_head) in enumerate(face_matches):
        for j, bib_det in enumerate(bib_detections):
            if i in used_faces or j in used_bibs:
                continue
            
            bib_num = bib_det['bib']
            bib_head = bib_det['head_position']
            
            # If they're close (within 200 pixels), consider them the same person
            dist = distance(face_head, bib_head)
            if dist < 200:
                matched_pairs.append((face_bib, bib_num, (face_sim, face_bbox, face_head), bib_det))
                used_faces.add(i)
                used_bibs.add(j)
                break
    
    # ==================== SAVE MATCHED PAIRS (BOTH FLAGS = 1) ====================
    for face_bib, bib_num, face_data, bib_det in matched_pairs:
        face_sim, face_bbox, face_head = face_data
        bib_conf = bib_det['confidence']
        head_x, head_y = face_head
        
        # Get bounding box from bib detection
        bib_bbox = bib_det.get('bbox', None)
        
        # Draw GREEN text for face ID (lower position)
        draw_text_simple(
            annotated, 
            face_bib, 
            (head_x - 40, head_y - 15),
            font_scale=1.0,
            color=(0, 255, 0)  # GREEN
        )
        
        # Draw rectangle around face
        x1, y1, x2, y2 = face_bbox
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)  # GREEN rectangle for face
        
        # Only annotate BIB if confidence >= 80%
        if bib_conf >= BIB_ANNOTATE_CONFIDENCE:
            # Draw bounding box and BIB number at bottom center
            if bib_bbox:
                x1, y1, x2, y2 = bib_bbox
                # Draw bounding box (YELLOW)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 255), 2)
                
                # Calculate bottom center position for BIB text
                center_x = (x1 + x2) // 2
                bottom_y = y2 + 25  # 25 pixels below the box
                
                # Draw GREEN text for BIB at bottom center
                draw_text_simple(
                    annotated,
                    bib_num,
                    (center_x - 40, bottom_y),
                    font_scale=1.0,
                    color=(0, 255, 0)  # GREEN
                )
            else:
                # Fallback: Draw GREEN text for BIB (higher position, more spacing)
                draw_text_simple(
                    annotated,
                    bib_num,
                    (head_x - 40, head_y - 60),
                    font_scale=1.0,
                    color=(0, 255, 0)  # GREEN
                )
        
        # Skip saving if detection_only mode (for smooth preview)
        if detection_only:
            continue
        
        # Friend's code logic: NO COOLDOWN GAP
        cooldown_key = (cam_id, face_bib, bib_num)
        current_time = time.time()
        
        # Save with BOTH flags = 1
        key = (cam_id, face_bib, bib_num, "both")

        if key not in save_times:
            save_times[key] = []

        save_times[key] = [t for t in save_times[key] if current_time - t < SAVE_WINDOW_SEC]

        if len(save_times[key]) < MAX_SAVES_PER_10_SEC and saved_counts.get(key, 0) < MAX_FRAMES_PER_LAP:
            try:
                _, img_encoded = cv2.imencode('.jpg', annotated)
                img_id = current_fs.put(img_encoded.tobytes())

                doc = {
                    "bib_number": bib_num,
                    "face_id": face_bib,
                    "pet_date": date,
                    "batch_no": current_batch_key,
                    "timestamp": timestamp_ms,
                    "camera_id": cam_id,
                    "image": img_id,
                    "detection_type": "both",
                    "face_recognized_flag": 1,
                    "bib_detection_flag": 1,
                    "similarity": float(face_sim),
                    "bib_confidence": float(bib_conf),
                    "ai_unique_id": uuid.uuid4().hex
                    # No output field - will be set by lapwise processing
                }
                db_queue.put(doc)

                save_times[key].append(current_time)
                saved_counts[key] = saved_counts.get(key, 0) + 1
                
                # Update cooldown timer
                last_detection_time[cooldown_key] = current_time

                print(f"[{cam_id}] BOTH: Face={face_bib}, BIB={bib_num} @ {video_dt.strftime('%H:%M:%S.%f')[:-3]}")
            except Exception as e:
                print(f"Both save error: {e}")
    
    # ==================== SAVE FACE-ONLY DETECTIONS (face_recognized_flag=1) ====================
    for i, (face_bib, face_sim, face_bbox, face_head) in enumerate(face_matches):
        if i in used_faces:
            continue  # Already saved as matched pair
        
        head_x, head_y = face_head
        
        # Draw GREEN text for face ID
        draw_text_simple(
            annotated, 
            face_bib, 
            (head_x - 40, head_y - 15),
            font_scale=1.0,
            color=(0, 255, 0)  # GREEN
        )
        
        # Draw rectangle around face
        x1, y1, x2, y2 = face_bbox
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)  # GREEN rectangle for face
        
        # Skip saving if detection_only mode (for smooth preview)
        if detection_only:
            continue
        
        # Friend's code logic: NO COOLDOWN GAP
        cooldown_key = (cam_id, face_bib, "face")
        current_time = time.time()
        
        # Save with face_recognized_flag=1 only
        key = (cam_id, face_bib, "face")

        if key not in save_times:
            save_times[key] = []

        save_times[key] = [t for t in save_times[key] if current_time - t < SAVE_WINDOW_SEC]

        if len(save_times[key]) < MAX_SAVES_PER_10_SEC and saved_counts.get(key, 0) < MAX_FRAMES_PER_LAP:
            try:
                _, img_encoded = cv2.imencode('.jpg', annotated)
                img_id = current_fs.put(img_encoded.tobytes())

                doc = {
                    "bib_number": face_bib,
                    "face_id": face_bib,
                    "pet_date": date,
                    "batch_no": current_batch_key,
                    "timestamp": timestamp_ms,
                    "camera_id": cam_id,
                    "image": img_id,
                    "detection_type": "face",
                    "face_recognized_flag": 1,
                    "bib_detection_flag": 0,
                    "similarity": float(face_sim),
                    "ai_unique_id": uuid.uuid4().hex
                    # No output field - will be set by lapwise processing
                }
                db_queue.put(doc)

                save_times[key].append(current_time)
                saved_counts[key] = saved_counts.get(key, 0) + 1
                
                # Update cooldown timer
                last_detection_time[cooldown_key] = current_time

                print(f"[{cam_id}] FACE: {face_bib} @ {video_dt.strftime('%H:%M:%S.%f')[:-3]}")
            except Exception as e:
                print(f"Face save error: {e}")
    
    # ==================== SAVE BIB-ONLY DETECTIONS (bib_detection_flag=1) ====================
    for j, bib_det in enumerate(bib_detections):
        if j in used_bibs:
            continue  # Already saved as matched pair
        
        bib_num = bib_det['bib']
        head_x, head_y = bib_det['head_position']
        conf = bib_det['confidence']
        bib_bbox = bib_det.get('bbox', None)
        
        # Only annotate BIB if confidence >= 80%
        if conf >= BIB_ANNOTATE_CONFIDENCE:
            # Draw bounding box and BIB number at bottom center
            if bib_bbox:
                x1, y1, x2, y2 = bib_bbox
                # Draw bounding box (YELLOW)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 255), 2)
                
                # Calculate bottom center position for BIB text
                center_x = (x1 + x2) // 2
                bottom_y = y2 + 25  # 25 pixels below the box
                
                # Draw GREEN text for BIB at bottom center
                draw_text_simple(
                    annotated,
                    bib_num,
                    (center_x - 40, bottom_y),
                    font_scale=1.0,
                    color=(0, 255, 0)  # GREEN
                )
            else:
                # Fallback: Draw GREEN text for BIB
                draw_text_simple(
                    annotated,
                    bib_num,
                    (head_x - 40, head_y - 60),
                    font_scale=1.0,
                    color=(0, 255, 0)  # GREEN
                )
        
        # Skip saving if detection_only mode (for smooth preview)
        if detection_only:
            continue
        
        # Friend's code logic: NO COOLDOWN GAP
        cooldown_key = (cam_id, bib_num, "bib")
        current_time = time.time()
        
        # Save with bib_detection_flag=1 only
        key = (cam_id, bib_num, "bib")

        if key not in save_times:
            save_times[key] = []

        save_times[key] = [t for t in save_times[key] if current_time - t < SAVE_WINDOW_SEC]

        if len(save_times[key]) < MAX_SAVES_PER_10_SEC and saved_counts.get(key, 0) < MAX_FRAMES_PER_LAP:
            try:
                _, img_encoded = cv2.imencode('.jpg', annotated)
                img_id = current_fs.put(img_encoded.tobytes())

                doc = {
                    "bib_number": bib_num,
                    "pet_date": date,
                    "batch_no": current_batch_key,
                    "timestamp": timestamp_ms,
                    "camera_id": cam_id,
                    "image": img_id,
                    "detection_type": "bib",
                    "face_recognized_flag": 0,
                    "bib_detection_flag": 1,
                    "bib_confidence": float(conf),
                    "ai_unique_id": uuid.uuid4().hex
                    # No output field - will be set by lapwise processing
                }
                db_queue.put(doc)

                save_times[key].append(current_time)
                saved_counts[key] = saved_counts.get(key, 0) + 1
                
                # Update cooldown timer
                last_detection_time[cooldown_key] = current_time

                print(f"[{cam_id}] BIB: {bib_num} @ {video_dt.strftime('%H:%M:%S.%f')[:-3]}")
            except Exception as e:
                print(f"BIB save error: {e}")
    
    return annotated

# ==================== PLAYBACK STREAM ====================
def playback_stream(cam_id, base_rtsp, begin_dt, end_dt, venue, date, batch_list, venue_name=None, display=False, gpu_id=0):
    """Main playback function with integrated face + BIB detection"""
    
    print(f"\n{'='*80}")
    print(f"[{cam_id}] INITIALIZING FACE + BIB DETECTOR")
    print(f"{'='*80}")
    
    # Create dynamic database based on venue and date
    location_name = venue_name or None  # Initialize here so it's always defined
    if venue and date:
        # Use provided venue_name or fallback to MySQL lookup
        location_name = venue_name
        if not location_name:
            conn = get_mysql_connection()
            if conn:
                try:
                    cursor = conn.cursor()
                    cursor.execute("SELECT COALESCE(NULLIF(TRIM(pet_location_short), ''), pet_location) as pet_location_short FROM petlocation WHERE pet_location_id = %s", (venue,))
                    result = cursor.fetchone()
                    if result:
                        location_name = result[0]
                        print(f"[INFO] Location ID {venue} = {location_name}")
                    else:
                        print(f"[WARN] No location found for ID {venue}")
                    cursor.close()
                    conn.close()
                except Exception as e:
                    print(f"[ERROR] Could not get location name: {e}")
                    if conn:
                        conn.close()
            else:
                print(f"[ERROR] MySQL connection failed - using Location ID in database name")
        else:
            print(f"[INFO] Using location name from UI: {location_name}")
        
        # Create/get dynamic database
        get_dynamic_database(venue, date, location_name)
        
        # Get region prefix for display
        region_config = load_region_config()
        region_prefix = "Maharashtra" if region_config.get("mumbai_mode", False) else "Rajasthan"
        
        if location_name:
            clean_loc = re.sub(r'[^a-zA-Z0-9]', '_', location_name)
            clean_loc = re.sub(r'_+', '_', clean_loc).strip('_')
            max_loc_len = 63 - len(region_prefix) - len(date.replace('-', '_')) - 2
            if len(clean_loc) > max_loc_len:
                clean_loc = clean_loc[:max_loc_len].rstrip("_")
            print(f"[INFO] Database: {region_prefix}_{clean_loc}_{date.replace('-', '_')}")
        else:
            print(f"[INFO] Database: {region_prefix}_Location{venue}_{date.replace('-', '_')} (fallback)")
    
    # Initialize Face Detection (InsightFace)
    print(f"⚡ Initializing Face Detection on GPU {gpu_id}...")
    
    # Suppress InsightFace verbose output by redirecting stdout/stderr
    import io
    import contextlib
    
    # Capture stdout and stderr during initialization
    f = io.StringIO()
    with contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
        face_app = FaceAnalysis(
            name="buffalo_l",
            allowed_modules=['detection'],
            providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
        )
        face_app.prepare(ctx_id=gpu_id, det_size=FACE_DET_SIZE)
    
    face_apps[cam_id] = face_app
    print(f"✅ Face Detection ready")
    
    # Initialize Face Recognition Model
    recognition_model_path = "glintr100.onnx"
    recognition_model = None  # Initialize to None first
    if os.path.exists(recognition_model_path):
        print(f"⚡ Initializing Face Recognition Model on GPU {gpu_id}...")
        recognition_model = FaceRecognitionModel(recognition_model_path, gpu_id)
        face_apps[f"{cam_id}_recognition"] = recognition_model
        print(f"✅ Face Recognition ready")
    else:
        print(f"⚠️ Face recognition model not found: {recognition_model_path}")
        face_apps[f"{cam_id}_recognition"] = None
    
    # Initialize BIB Detection Engine
    print(f"⚡ Initializing BIB Detection on GPU {gpu_id}...")
    bib_engine = BibDetectionEngine(gpu_id=gpu_id)
    bib_engines[cam_id] = bib_engine
    print(f"✅ BIB Detection ready")
    
    # Download and load FAISS index for face matching
    if batch_list and venue and date and recognition_model:
        # Mumbai Mode: Use flat date folder structure with batch subfolders
        # Gujarat Mode: Use batch-specific folders
        region_config = load_region_config()
        if region_config.get("mumbai_mode", False):
            # Mumbai Mode: static/registrations/{date}/batch_XX/
            base_folder = os.path.join("static", "registrations", date)
        else:
            # Rajasthan Mode: static/registrations/{venue}/{date}/batch_XX/
            base_folder = os.path.join("static", "registrations", venue, date)
        
        os.makedirs(base_folder, exist_ok=True)
        
        # Download registration images from MySQL
        print(f"📥 Downloading registration images from MySQL...")
        download_registration_images_from_mysql(venue, date, batch_list, base_folder)
        
        # Load faces from all batch folders into FAISS
        print(f"📥 Loading registration images from batch folders...")
        
        # Both Mumbai and Rajasthan modes now use batch subfolders
        all_files_loaded = 0
        for batch_num in batch_list:
            batch_folder = os.path.join(base_folder, f"batch_{batch_num}")
            if os.path.exists(batch_folder):
                files = [f for f in os.listdir(batch_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                all_files_loaded += len(files)
                print(f"   Found {len(files)} images in batch {batch_num}")
        
        # Load all batch folders into single FAISS index
        load_faces_from_batch_folders(base_folder, batch_list, face_app, recognition_model, cam_id)
    
    print(f"\n{'='*80}")
    print(f"[{cam_id}] READY - HIGH THROUGHPUT MODE (GROUP OPTIMIZED)")
    print(f"[{cam_id}] Overlay: YELLOW=BIB (top), GREEN=Face ID (bottom)")
    print(f"[{cam_id}] Processing: EVERY frame (~60fps detection for groups)")
    print(f"[{cam_id}] Display: Every 2nd frame (~30fps preview)")
    print(f"[{cam_id}] Group Capacity: Up to {MAX_PEOPLE_PER_FRAME} people per frame")
    print(f"[{cam_id}] Max Saves: {MAX_SAVES_PER_10_SEC} per person per 10 seconds")
    print(f"[{cam_id}] Cooldown: {DETECTION_COOLDOWN_SEC} seconds between same ID")
    print(f"[{cam_id}] BIB Format: Always 4 digits (e.g., 0001, 0203, 1234)")
    print(f"[{cam_id}] Window is resizable - drag corners to resize")
    print(f"{'='*80}\n")
    
    # Track start time for performance measurement
    start_time = time.time()
    start_datetime = datetime.now()
    print(f"[{cam_id}] ⏱️ Started at: {start_datetime.strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Start async frame processor thread
    processing_active[cam_id] = True
    processor_thread = threading.Thread(
        target=frame_processor_worker, 
        args=(cam_id, venue, date, batch_list, begin_dt),
        daemon=True
    )
    processor_thread.start()
    
    if display:
        cv2.namedWindow(cam_id, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(cam_id, 1280, 720)  # Set initial window size

    NVR_SEEK_COMPENSATION_SEC = 60  # Hikvision NVR playback delay compensation
    current_begin = begin_dt
    frame_count = 0
    processed_count = 0
    display_count = 0
    MIN_ADVANCE_SEC = 30  # Minimum time to advance forward (prevents backward loops)
    
    while current_begin < end_dt:
        # Seek earlier to compensate for NVR playback delay
        seek_begin = current_begin - timedelta(seconds=NVR_SEEK_COMPENSATION_SEC)
        rtsp_url = f"{base_rtsp}?playBackMode=1&beginTime={seek_begin.strftime('%Y%m%dT%H%M%S')}&endTime={end_dt.strftime('%Y%m%dT%H%M%S')}"
        print(f"[{cam_id}] 🎥 Opening stream: seek={seek_begin.strftime('%H:%M:%S')} (target={current_begin.strftime('%H:%M:%S')}) → {end_dt.strftime('%H:%M:%S')}")
        print(f"[{cam_id}] RTSP URL: {rtsp_url[:100]}...")

        cap = cv2.VideoCapture(rtsp_url)
        if not cap.isOpened():
            print(f"[{cam_id}] ❌ Failed to open stream — advancing {MIN_ADVANCE_SEC}s and retrying...")
            current_begin += timedelta(seconds=MIN_ADVANCE_SEC)
            time.sleep(3)
            continue
        
        print(f"[{cam_id}] ✅ Stream opened successfully")
        print(f"[{cam_id}] 📊 Starting frame processing loop...")

        last_pts_ms = 0
        last_valid_video_dt = current_begin  # Track absolute last processed time
        segment_start_time = seek_begin  # Use actual seek time (compensated) as base for pts_ms
        segment_frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            segment_frame_count += 1
            
            pts_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            if pts_ms < 0:
                pts_ms = last_pts_ms
            
            # Calculate absolute video timestamp
            video_dt = segment_start_time + timedelta(milliseconds=pts_ms)
            
            # Update last valid time only if moving forward
            if video_dt > last_valid_video_dt:
                last_valid_video_dt = video_dt
                
            # CRITICAL FIX: Stop processing if we surpassed the strict UI end time
            if video_dt >= end_dt:
                print(f"[{cam_id}] 🛑 Reached strict end time ({end_dt.strftime('%H:%M:%S')}). Stopping stream.")
                break
            
            # Skip every Nth frame, process the rest (60fps→45, 30fps→~22)
            should_process = (frame_count % SKIP_EVERY_N_FRAMES != 0)
            
            if should_process:
                processed_count += 1
                
                # Resize frame before queueing to save memory and speed up processing
                frame_resized = cv2.resize(frame, (DECODE_W, DECODE_H))
                
                # Send to processing queue (non-blocking, drop if full)
                try:
                    frame_queue.put_nowait((frame_resized, video_dt))
                except:
                    # Queue full, skip this frame (prevents blocking)
                    pass
            
            # Display every Nth frame (completely independent of processing)
            should_display = (frame_count % DISPLAY_EVERY_N_FRAMES == 0)
            
            if display and should_display:
                display_count += 1
                
                # Get latest annotated frame from processor (if available)
                if cam_id in latest_annotated_frame:
                    annotated, ann_dt = latest_annotated_frame[cam_id]
                    display_frame = annotated.copy()
                else:
                    # No processed frame yet, show raw frame
                    display_frame = frame.copy()
                
                # Add location name to bottom right corner (Word 14pt size, word-wrapped)
                if location_name:
                    font = cv2.FONT_HERSHEY_DUPLEX
                    scale = 0.55      # ≈ Word 14pt size
                    thickness = 1
                    h, w = display_frame.shape[:2]
                    line_height = 20  # pixels between lines
                    max_line_w = int(w * 0.45)  # max 45% of frame width per line

                    # Word-wrap: split location_name into lines that fit max_line_w
                    words = location_name.split()
                    lines = []
                    current_line = ""
                    for word in words:
                        test_line = (current_line + " " + word).strip()
                        tw = cv2.getTextSize(test_line, font, scale, thickness)[0][0]
                        if tw <= max_line_w:
                            current_line = test_line
                        else:
                            if current_line:
                                lines.append(current_line)
                            current_line = word
                    if current_line:
                        lines.append(current_line)

                    # Draw lines from bottom up (last line at bottom)
                    for idx, line in enumerate(reversed(lines)):
                        tw = cv2.getTextSize(line, font, scale, thickness)[0][0]
                        x = w - tw - 15
                        y = h - 15 - idx * line_height
                        # Black outline
                        cv2.putText(display_frame, line, (x, y), font, scale, (0, 0, 0), thickness + 2)
                        # Yellow text
                        cv2.putText(display_frame, line, (x, y), font, scale, (0, 255, 255), thickness)

                # Show in resizable window
                cv2.imshow(cam_id, display_frame)
            
            # Always check keyboard (even if not displaying this frame)
            if display:
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print(f"\n[{cam_id}] 🛑 User requested stop (pressed 'q')")
                    processing_active[cam_id] = False
                    cap.release()
                    
                    # Calculate elapsed time
                    end_time = time.time()
                    elapsed_seconds = end_time - start_time
                    elapsed_minutes = elapsed_seconds / 60
                    elapsed_hours = elapsed_minutes / 60
                    
                    # Show summary statistics
                    print(f"\n{'='*80}")
                    print(f"[{cam_id}] ✅ PROCESSING STOPPED BY USER")
                    print(f"{'='*80}")
                    print(f"[{cam_id}] ⏱️ Started at:  {start_datetime.strftime('%Y-%m-%d %H:%M:%S')}")
                    print(f"[{cam_id}] ⏱️ Stopped at:  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
                    print(f"[{cam_id}] ⏱️ Time taken:  {int(elapsed_hours)}h {int(elapsed_minutes % 60)}m {int(elapsed_seconds % 60)}s ({elapsed_seconds:.1f}s total)")
                    print(f"[{cam_id}] 📊 Total stats: {frame_count} frames read, {processed_count} queued, {display_count} displayed")
                    
                    if frame_count > 0:
                        processing_rate = processed_count / elapsed_seconds if elapsed_seconds > 0 else 0
                        display_rate = display_count / elapsed_seconds if elapsed_seconds > 0 else 0
                        print(f"[{cam_id}] 📈 Processing rate: {processing_rate:.1f} fps")
                        print(f"[{cam_id}] 📈 Display rate: {display_rate:.1f} fps")
                    
                    # Calculate detection statistics
                    total_detections = sum(saved_counts.values())
                    unique_ids = len(saved_counts)
                    both_count = sum(1 for k in saved_counts.keys() if len(k) == 4 and k[3] == "both")
                    face_count = sum(1 for k in saved_counts.keys() if len(k) == 3 and k[2] == "face")
                    bib_count = sum(1 for k in saved_counts.keys() if len(k) == 3 and k[2] == "bib")
                    
                    print(f"[{cam_id}] 🎯 Detections saved: {total_detections} total")
                    print(f"[{cam_id}] 👤 Unique IDs: {unique_ids} (BOTH: {both_count}, FACE: {face_count}, BIB: {bib_count})")
                    print(f"{'='*80}\n")
                    
                    # Close window
                    cv2.destroyAllWindows()
                    print(f"[{cam_id}] ✅ Preview window closed")
                    return

            last_pts_ms = pts_ms

        cap.release()
        
        # CRITICAL FIX: Always advance forward, never backward!
        # Calculate time elapsed in this segment
        time_advanced = (last_valid_video_dt - current_begin).total_seconds()
        
        if segment_frame_count == 0:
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

    # Calculate elapsed time
    end_time = time.time()
    end_datetime = datetime.now()
    elapsed_seconds = end_time - start_time
    elapsed_minutes = elapsed_seconds / 60
    elapsed_hours = elapsed_minutes / 60
    
    print(f"\n{'='*80}")
    print(f"[{cam_id}] ✅ PLAYBACK COMPLETED")
    print(f"{'='*80}")
    print(f"[{cam_id}] ⏱️ Started at:  {start_datetime.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"[{cam_id}] ⏱️ Finished at: {end_datetime.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"[{cam_id}] ⏱️ Time taken:  {int(elapsed_hours)}h {int(elapsed_minutes % 60)}m {int(elapsed_seconds % 60)}s ({elapsed_seconds:.1f}s total)")
    print(f"[{cam_id}] 📊 Total stats: {frame_count} frames read, {processed_count} queued, {display_count} displayed")
    
    if frame_count > 0:
        processing_rate = processed_count / elapsed_seconds if elapsed_seconds > 0 else 0
        display_rate = display_count / elapsed_seconds if elapsed_seconds > 0 else 0
        print(f"[{cam_id}] 📈 Processing rate: {processing_rate:.1f} fps")
        print(f"[{cam_id}] 📈 Display rate: {display_rate:.1f} fps")
    
    # Calculate detection statistics
    total_detections = sum(saved_counts.values())
    unique_ids = len(saved_counts)
    both_count = sum(1 for k in saved_counts.keys() if len(k) == 4 and k[3] == "both")
    face_count = sum(1 for k in saved_counts.keys() if len(k) == 3 and k[2] == "face")
    bib_count = sum(1 for k in saved_counts.keys() if len(k) == 3 and k[2] == "bib")
    
    print(f"[{cam_id}] 🎯 Detections saved: {total_detections} total")
    print(f"[{cam_id}] 👤 Unique IDs: {unique_ids} (BOTH: {both_count}, FACE: {face_count}, BIB: {bib_count})")
    
    print(f"{'='*80}\n")
    
    # Cleanup: Stop processing thread
    processing_active[cam_id] = False
    frame_queue.put(None)  # Poison pill to stop processor thread
    
    # Stop Mumbai Mode auto-download timer if active
    stop_mumbai_auto_download()
    
    # Wait a moment for processor thread to finish
    time.sleep(1)
    
    # Close preview window automatically
    if display:
        print(f"[{cam_id}] 🔒 Closing preview window...")
        cv2.destroyWindow(cam_id)
        cv2.waitKey(1)  # Process window close event
        cv2.destroyAllWindows()  # Ensure all windows are closed
        print(f"[{cam_id}] ✅ Preview window closed")
    
    print(f"[{cam_id}] ✅ Processing completed successfully")
    print(f"{'='*60}")
    print(f"Process has completed.")
    print(f"Terminal will remain open for review.")
    print(f"{'='*60}")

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
    parser = argparse.ArgumentParser(description="Face + BIB Detector with Clean Overlay")
    parser.add_argument("--cam_id", required=True, help="Camera ID (e.g., cam1)")
    parser.add_argument("--rtsp", default=None, help="RTSP URL with playback parameters")
    parser.add_argument("--rtsp_file", default=None, help="File containing RTSP URL (avoids cmd escaping)")
    parser.add_argument("--venue", default=None, help="Venue/Location ID")
    parser.add_argument("--venue_name", default=None, help="Venue/Location Name")
    parser.add_argument("--date", default=None, help="Event date (YYYY-MM-DD)")
    parser.add_argument("--batch_no", nargs="+", default=[], help="Batch numbers")
    parser.add_argument("--display", action="store_true", help="Display video output")
    parser.add_argument("--gpu_id", type=int, default=0, help="GPU ID to use")
    args = parser.parse_args()

    # Read RTSP URL from file if provided (avoids cmd.exe escaping issues)
    rtsp_url = args.rtsp
    if hasattr(args, 'rtsp_file') and args.rtsp_file:
        try:
            print(f"[DEBUG] Reading RTSP URL from file: {args.rtsp_file}")
            if not os.path.exists(args.rtsp_file):
                print(f"❌ RTSP file does not exist: {args.rtsp_file}")
                sys.exit(1)
            with open(args.rtsp_file, 'r', encoding='utf-8') as f:
                rtsp_url = f.read().strip()
            # Clean up temp file
            try:
                os.remove(args.rtsp_file)
            except:
                pass
        except Exception as e:
            print(f"❌ Failed to read RTSP URL from file: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)
    
    if not rtsp_url:
        print("❌ No RTSP URL provided (use --rtsp or --rtsp_file)")
        sys.exit(1)

    try:
        base_rtsp, begin_dt, end_dt = parse_rtsp_url(rtsp_url)
        print(f"\n{'='*80}")
        print(f"FACE + BIB DETECTOR")
        print(f"{'='*80}")
        print(f"Camera: {args.cam_id}")
        print(f"GPU: {args.gpu_id}")
        print(f"Playback: {begin_dt.strftime('%H:%M:%S')} → {end_dt.strftime('%H:%M:%S')}")
        print(f"Venue: {args.venue_name or args.venue or 'N/A'}")
        print(f"Date: {args.date or 'N/A'}")
        print(f"Batches: {', '.join(args.batch_no) if args.batch_no else 'N/A'}")
        print(f"Overlay: YELLOW=BIB Number, GREEN=Face ID")
        print(f"{'='*80}\n")
    except Exception as e:
        print(f"❌ RTSP parse error: {e}")
        sys.exit(1)

    thread = threading.Thread(
        target=playback_stream,
        args=(args.cam_id, base_rtsp, begin_dt, end_dt, args.venue, args.date, args.batch_no),
        kwargs={"venue_name": args.venue_name, "display": args.display, "gpu_id": args.gpu_id},
        daemon=False  # Changed to False so thread completion is properly detected
    )
    thread.start()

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
