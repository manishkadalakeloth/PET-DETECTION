"""
Framecut Face+BIB Detector (OPTIMIZED) - Run detection on extracted framecut images
Processes frames saved by framecut_missing_laps_optimized.py

Fixes over original framecut_face_bib_detector.py:
 1. YOLO person-only detection (classes=[0])
 2. Chest region extraction for BIB OCR
 3. Dual OCR preprocessing (upscale + adaptive threshold)
 4. Accept 1-4 digit BIBs (padded to 4 with zfill)
 5. O→0 OCR correction
 6. Consistent dict keys ('bib' not 'text')
 7. GridFS cleanup on frame deletion
 8. Removed redundant imports and regex checks
 9. Min person size filter
"""
import os
import sys
import cv2
import numpy as np
import pymongo
from gridfs import GridFS
from bson import ObjectId
import argparse
from datetime import datetime
import faiss
from insightface.app import FaceAnalysis
import onnxruntime as ort
from paddleocr import PaddleOCR
from ultralytics import YOLO
import re

# Import config
from config import Config

config = Config()

print("\n" + "="*80)
print("FRAMECUT FACE+BIB DETECTOR (OPTIMIZED)")
print("="*80)

# ==================== DETECTION CONFIG ====================
BIB_CONF_PERSON = 0.15              # Person detection confidence threshold
BIB_MIN_CONFIDENCE = 0.30           # Minimum OCR confidence for BIB
BIB_CHEST_TOP = 0.10                # Chest region: 10% from top of person bbox
BIB_CHEST_BOTTOM = 0.55             # Chest region: 55% from top of person bbox
MAX_PEOPLE_PER_FRAME = 25           # Max person detections per frame
FACE_SIMILARITY_THRESHOLD = 0.30    # Minimum cosine similarity for face match
FAISS_EMBEDDING_DIM = 512           # Expected embedding dimension from MagFace/GlintR100
MAX_CANDIDATES_PER_GROUP = 10      # Max candidate frames for full AI inference per group
DEBUG_BIB_CROPS = True              # Save debug images of person/chest crops

# ==================== FACE RECOGNITION MODEL ====================
class MagFace:
    def __init__(self, model_path, gpu_id=0):
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if gpu_id >= 0 else ['CPUExecutionProvider']
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def get_embedding(self, img, kps):
        from insightface.utils import face_align
        aimg = face_align.norm_crop(img, landmark=kps, image_size=112)
        aimg = cv2.cvtColor(aimg, cv2.COLOR_BGR2RGB)
        aimg = np.transpose(aimg, (2, 0, 1))
        aimg = np.expand_dims(aimg, axis=0).astype(np.float32)
        aimg = (aimg - 127.5) / 127.5
        
        emb = self.session.run([self.output_name], {self.input_name: aimg})[0]
        return emb.astype(np.float32)

# ==================== BIB DETECTION ENGINE (FIXED) ====================
class BibDetectionEngine:
    """Fixed BIB detection with YOLO person detection + chest region + dual OCR preprocessing"""
    
    def __init__(self, gpu_id=0):
        self.gpu_id = gpu_id
        self.detect_w = 1280
        self.detect_h = 1280
        
        # Initialize YOLO for person detection
        self.yolo_model = YOLO("yolov8n.pt", verbose=False)
        
        # Initialize PaddleOCR
        self.ocr_engine = PaddleOCR(
            lang="en",
            use_angle_cls=True
        )
    
    def is_valid_bib(self, text):
        """Flexible validation: 1-4 digits, normalized to 4 digits"""
        t = text.strip().replace(" ", "").replace("O", "0").replace("o", "0")
        # Remove any non-digit characters
        t = ''.join(c for c in t if c.isdigit())
        # Must be 1-4 digits (will be padded to 4)
        return len(t) >= 1 and len(t) <= 4
    
    def normalize_bib(self, text):
        """Normalize OCR text to 4-digit BIB"""
        t = text.strip().replace(" ", "").replace("O", "0").replace("o", "0")
        t = ''.join(c for c in t if c.isdigit())
        return t.zfill(4) if 1 <= len(t) <= 4 else None
    
    def detect_and_recognize(self, frame):
        """Detect persons, extract chest region, run OCR for BIB numbers"""
        if self.yolo_model is None or self.ocr_engine is None:
            return []
        
        detections = []
        
        try:
            # FIX #1: Resize frame for consistent YOLO detection
            frame_det = cv2.resize(frame, (self.detect_w, self.detect_h))
            sx = frame.shape[1] / self.detect_w
            sy = frame.shape[0] / self.detect_h
            
            # FIX #1: classes=[0] = PERSON ONLY (was: no filter = all objects)
            results = self.yolo_model(
                frame_det,
                conf=BIB_CONF_PERSON,
                classes=[0],            # ← CRITICAL FIX: Person class only
                iou=0.45,
                max_det=MAX_PEOPLE_PER_FRAME,
                verbose=False
            )[0]
            
            person_boxes = results.boxes.xyxy.cpu().numpy()
            print(f"   👥 YOLO detected {len(person_boxes)} persons (conf>={BIB_CONF_PERSON})")
            
            for i, box in enumerate(person_boxes):
                x1, y1, x2, y2 = map(int, box)
                # Scale back to original frame coordinates
                x1o, x2o = int(x1 * sx), int(x2 * sx)
                y1o, y2o = int(y1 * sy), int(y2 * sy)
                
                h = y2o - y1o
                w = x2o - x1o
                
                # FIX #9: Min person size filter (8% of frame height for overhead cam)
                min_h = 0.08 * frame.shape[0]
                if h < min_h:
                    print(f"   ⏩ Person {i} too small: h={h} < {min_h:.0f}")
                    continue
                
                # FIX #2: Extract CHEST REGION only (where BIB number is)
                pad_x = int(0.05 * w)  # Minimal X padding for overhead camera
                cx1 = max(0, x1o + pad_x)
                cx2 = min(frame.shape[1], x2o - pad_x)
                cy1 = int(y1o + BIB_CHEST_TOP * h)
                cy2 = int(y1o + BIB_CHEST_BOTTOM * h)
                
                if cx2 <= cx1 or cy2 <= cy1:
                    continue
                
                chest = frame[cy1:cy2, cx1:cx2]
                if chest.size == 0:
                    continue
                
                # DEBUG: Save person bbox and chest crop
                if DEBUG_BIB_CROPS:
                    os.makedirs("bib_debug", exist_ok=True)
                    person_crop = frame[y1o:y2o, x1o:x2o]
                    if person_crop.size > 0:
                        cv2.imwrite(f"bib_debug/person_{i}.jpg", person_crop)
                    cv2.imwrite(f"bib_debug/chest_{i}.jpg", chest)
                    print(f"   🔍 Person {i}: bbox=({x1o},{y1o},{x2o},{y2o}) h={h} w={w} | Chest: ({cx1},{cy1},{cx2},{cy2})")
                
                # FIX #3: Dual OCR preprocessing for better detection
                gray = cv2.cvtColor(chest, cv2.COLOR_BGR2GRAY)
                
                # Method 1: Simple upscale (2.5x)
                gray_upscaled = cv2.resize(gray, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
                
                # Method 2: Adaptive threshold + upscale
                gray_thresh = cv2.adaptiveThreshold(
                    gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                    cv2.THRESH_BINARY, 11, 2
                )
                gray_thresh = cv2.resize(gray_thresh, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
                
                best_text, best_conf = None, 0
                
                # Try OCR on both preprocessed versions
                for method_name, img in [("upscaled", gray_upscaled), ("threshold", gray_thresh)]:
                    try:
                        # PaddleOCR v5 / PaddleX expects a 3-channel image
                        img_3c = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                        ocr_res = self.ocr_engine.ocr(img_3c)
                        
                        # Log raw OCR result type and content
                        if DEBUG_BIB_CROPS:
                            print(f"   📝 OCR ({method_name}): type={type(ocr_res).__name__}, res[0] type={type(ocr_res[0]).__name__ if ocr_res and len(ocr_res) > 0 else 'EMPTY'}")
                            if ocr_res and ocr_res[0]:
                                if isinstance(ocr_res[0], dict):
                                    print(f"      dict keys: {list(ocr_res[0].keys())}")
                                    if 'rec_texts' in ocr_res[0]:
                                        print(f"      texts: {ocr_res[0]['rec_texts']}")
                                        print(f"      scores: {ocr_res[0]['rec_scores']}")
                                elif isinstance(ocr_res[0], list):
                                    for line in ocr_res[0]:
                                        print(f"      line: {line}")
                        
                        if ocr_res and ocr_res[0]:
                            all_texts = []
                            all_scores = []
                            
                            if isinstance(ocr_res[0], dict) and 'rec_texts' in ocr_res[0] and 'rec_scores' in ocr_res[0]:
                                all_texts = ocr_res[0]['rec_texts']
                                all_scores = ocr_res[0]['rec_scores']
                            elif isinstance(ocr_res[0], list):
                                for line in ocr_res[0]:
                                    all_texts.append(line[1][0])
                                    all_scores.append(line[1][1])
                            
                            # Strategy 1: Try each text individually
                            for idx in range(len(all_texts)):
                                text = all_texts[idx]
                                conf = all_scores[idx]
                                if self.is_valid_bib(text) and conf >= BIB_MIN_CONFIDENCE and conf > best_conf:
                                    normalized = self.normalize_bib(text)
                                    if normalized:
                                        best_text = normalized
                                        best_conf = conf
                                        print(f"   BIB detected: {best_text} (conf: {conf:.2f}, method: {method_name})")
                            
                            # Strategy 2: Concatenate ALL texts and try as combined BIB
                            if len(all_texts) > 1:
                                combined = ''.join(all_texts)
                                combined_norm = combined.strip().replace(" ", "").replace("O", "0").replace("o", "0")
                                combined_digits = ''.join(c for c in combined_norm if c.isdigit())
                                avg_conf = sum(s for s in all_scores if s > 0) / max(1, sum(1 for s in all_scores if s > 0))
                                if 1 <= len(combined_digits) <= 4 and avg_conf >= BIB_MIN_CONFIDENCE:
                                    combined_bib = combined_digits.zfill(4)
                                    if avg_conf > best_conf:
                                        best_text = combined_bib
                                        best_conf = avg_conf
                                        print(f"   BIB detected (combined): {best_text} (conf: {avg_conf:.2f}, method: {method_name}, from: {all_texts})")
                    except Exception as e:
                        print(f"   ⚠️ OCR error ({method_name}): {e}")
                
                if best_text:
                    # FIX #8: Use 'bib' key consistently (was 'text')
                    detections.append({
                        'bib': best_text,
                        'bbox': (x1o, y1o, x2o, y2o),
                        'confidence': float(best_conf),
                        'head_position': (x1o + w // 2, y1o)
                    })
        
        except Exception as e:
            print(f"   ⚠️ BIB detection error: {e}")
        
        return detections

# ==================== DOWNLOAD REGISTRATION IMAGES ====================
def download_registration_images(venue, date, batch_list, save_dir):
    """Download registration images from MySQL for selected batches only"""
    from db_manager import db_manager
    
    # Handle date format conversions (UI often sends DD-MM-YYYY but folders use YYYY-MM-DD)
    try:
        from datetime import datetime
        try:
            parsed_date = datetime.strptime(date, "%d-%m-%Y")
        except ValueError:
            parsed_date = datetime.strptime(date, "%Y-%m-%d")
        
        date_format_1 = parsed_date.strftime("%Y-%m-%d")  # 2026-04-04
        date_format_2 = parsed_date.strftime("%d-%m-%Y")  # 04-04-2026
    except Exception:
        date_format_1 = date
        date_format_2 = date
    
    # Check both possible date formats
    main_reg_bases = [
        os.path.join("static", "registrations", venue, date_format_1),
        os.path.join("static", "registrations", venue, date_format_2)
    ]
    
    main_reg_base = None
    for base in main_reg_bases:
        if os.path.exists(base):
            main_reg_base = base
            break
            
    if not main_reg_base:
        main_reg_base = main_reg_bases[0] # Fallback

    total_in_batches = 0
    
    for batch_num in batch_list:
        batch_folder = os.path.join(main_reg_base, f"batch_{batch_num}")
        if os.path.exists(batch_folder):
            batch_files = [f for f in os.listdir(batch_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            total_in_batches += len(batch_files)
    
    if total_in_batches > 0:
        print(f"✅ Found {total_in_batches} registration images in main folder: {main_reg_base}")
        print(f"   Copying to framecut folder: {save_dir}")
        os.makedirs(save_dir, exist_ok=True)
        
        # Connect to MySQL to get Roll -> Bib mapping
        conn = db_manager.get_mysql_connection()
        roll_to_bib = {}
        if conn:
            try:
                cursor = conn.cursor()
                placeholders = ",".join(["%s"] * len(batch_list))
                query = f"""
                    SELECT rollno, bib
                    FROM results
                    WHERE runsession IN ({placeholders})
                      AND petdate = %s
                """
                params = batch_list + [date_format_2]
                cursor.execute(query, params)
                for roll, db_bib in cursor.fetchall():
                    if roll and db_bib:
                        # Clean bib formatting (remove .0)
                        clean_bib = str(int(float(db_bib))).zfill(4)
                        roll_to_bib[str(roll)] = clean_bib
                cursor.close()
            except Exception as e:
                print(f"⚠️ Could not load Roll->Bib mapping: {e}")
            finally:
                db_manager.return_mysql_connection(conn)

        print(f"✅ Found {len(roll_to_bib)} Roll->Bib mappings in MySQL")

        # Copy and Rename images from batch folders to framecut folder
        import shutil
        copied = 0
        for batch_num in batch_list:
            batch_folder = os.path.join(main_reg_base, f"batch_{batch_num}")
            if os.path.exists(batch_folder):
                for file in os.listdir(batch_folder):
                    if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                        roll_no = os.path.splitext(file)[0]
                        # Assume filename is either already BIB or is ROLL
                        target_bib = roll_to_bib.get(roll_no, roll_no)
                        
                        src = os.path.join(batch_folder, file)
                        dst = os.path.join(save_dir, f"{target_bib}.jpg")
                        if not os.path.exists(dst):
                            shutil.copy2(src, dst)
                            copied += 1
        
        print(f"✅ Copied/Renamed {copied} images to framecut folder\n")
        return
    
    # SECOND: Check if folder exists and has images in framecut folder
    if os.path.exists(save_dir):
        existing_files = [f for f in os.listdir(save_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if len(existing_files) > 0:
            print(f"✅ Using cached registration images: {len(existing_files)} files in {save_dir}")
            return
    
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"📥 Downloading registration images from MySQL for batches: {batch_list}...")
    
    conn = db_manager.get_mysql_connection()
    if not conn:
        print("❌ Cannot download registration images - MySQL connection failed")
        return
    
    try:
        cursor = conn.cursor()
        placeholders = ",".join(["%s"] * len(batch_list))
        
        query = f"""
            SELECT r.bib, ANY_VALUE(cp.candidateImage) AS candidateImage
            FROM results r
            JOIN capturedphotos cp ON r.rollno = cp.rollno
            WHERE r.petdate = %s
              AND r.runsession IN ({placeholders})
              AND cp.candidateImage IS NOT NULL
            GROUP BY r.bib
        """
        
        params = [date_format_2] + batch_list
        
        cursor.execute(query, params)
        rows = cursor.fetchall()
        
        print(f"📊 Found {len(rows)} registration images in MySQL")
        
        downloaded = 0
        failed = 0
        for bib, imgdata in rows:
            if not imgdata:
                failed += 1
                continue
                
            # Clean bib formatting (remove .0 and pad to 4 digits)
            # MySQL 'double' type will return 25.0 -> we need "0025"
            try:
                clean_bib = str(int(float(bib))).zfill(4)
            except:
                clean_bib = str(bib).strip()
            
            path = os.path.join(save_dir, f"{clean_bib}.jpg")
            
            try:
                # Handle base64 encoded images
                if isinstance(imgdata, str):
                    if "," in imgdata:
                        imgdata = imgdata.split(",", 1)[1]
                    import base64
                    img_bytes = base64.b64decode(imgdata)
                elif isinstance(imgdata, bytes):
                    img_bytes = imgdata
                else:
                    failed += 1
                    continue
                
                with open(path, "wb") as f:
                    f.write(img_bytes)
                downloaded += 1
                
                if downloaded <= 5:  # Show first 5
                    print(f"   ✓ Downloaded BIB {bib}")
                    
            except Exception as e:
                failed += 1
        
        cursor.close()
        db_manager.return_mysql_connection(conn)
        print(f"✅ Downloaded: {downloaded} images, Failed: {failed}\n")
        
    except Exception as e:
        print(f"❌ Error downloading registration images: {e}")
        if conn:
            db_manager.return_mysql_connection(conn)

# ==================== LOAD REGISTRATION IMAGES ====================
def load_registration_images(reg_folder, face_app, recognition_model):
    """Load registration images into FAISS index"""
    if not os.path.exists(reg_folder):
        print(f"⚠️ Registration folder not found: {reg_folder}")
        return None, []
    
    files = [f for f in os.listdir(reg_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    if not files:
        print(f"⚠️ No registration images in: {reg_folder}")
        return None, []
    
    # Sort files for consistent BIB number mapping
    files.sort()
    
    print(f"📥 Loading {len(files)} registration images...")
    
    index = faiss.IndexFlatIP(FAISS_EMBEDDING_DIM)
    ids = []
    loaded = 0
    
    for file in files:
        raw_bib = os.path.splitext(file)[0]
        
        # Clean bib formatting (remove .0 and pad to 4 digits) for safely parsing cached broken files
        try:
            bib = str(int(float(raw_bib))).zfill(4)
            path = os.path.join(reg_folder, file)
            
            # If the filename was physically wrong (e.g. 25.0.jpg), rename it to 0025.jpg for the cache
            if bib != raw_bib and raw_bib.endswith(".0"):
                new_path = os.path.join(reg_folder, f"{bib}.jpg")
                if not os.path.exists(new_path):
                    os.rename(path, new_path)
                path = new_path
        except:
            bib = str(raw_bib).strip()
            path = os.path.join(reg_folder, file)
        
        try:
            img = cv2.imread(path)
            if img is None:
                continue
            
            # Resize registration image for optimized face detection/recognition
            img = cv2.resize(img, (960, 960))
            
            faces = face_app.get(img)
            if not faces:
                continue
            
            face = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
            emb = recognition_model.get_embedding(img, face.kps)
            
            if emb is None:
                continue
            
            if emb.shape[1] != FAISS_EMBEDDING_DIM:
                print(f"\u26a0\ufe0f Embedding dim mismatch: got {emb.shape[1]}, expected {FAISS_EMBEDDING_DIM}")
                continue
            
            faiss.normalize_L2(emb)
            index.add(emb)
            ids.append(bib)
            loaded += 1
            
        except Exception as e:
            continue
    
    if loaded > 0:
        print(f"✅ Loaded {loaded} registration faces into FAISS index")
        return index, ids
    else:
        print(f"❌ No valid registration faces loaded")
        return None, []

# ==================== PROCESS FRAMECUT IMAGES (FIXED) ====================
def process_framecut_images(db, fs, face_app, recognition_model, bib_engine, faiss_index, registered_ids, args):
    """Process framecut images with face and BIB detection - Smart frame selection (FIXED)"""
    
    collection = db[config.face_recognition_tablename]
    
    # Build query for framecut images
    batch_list = []
    for b in args.batches.split(','):
        b = b.strip()
        batch_list.append(b)
        if b.isdigit():
            batch_list.append(int(b))
    
    # Handle both date formats (DD-MM-YYYY and YYYY-MM-DD)
    try:
        date_obj = datetime.strptime(args.date, '%d-%m-%Y')
        date_ddmm = args.date
        date_yyyymmdd = date_obj.strftime('%Y-%m-%d')
    except ValueError:
        try:
            date_obj = datetime.strptime(args.date, '%Y-%m-%d')
            date_yyyymmdd = args.date
            date_ddmm = date_obj.strftime('%d-%m-%Y')
        except ValueError:
            date_ddmm = args.date
            date_yyyymmdd = args.date

    query = {
        "pet_date": {"$in": [date_ddmm, date_yyyymmdd]},
        "output": "F",  # Framecut extracted images
        "$or": [
            {"batch": {"$in": batch_list}},
            {"batch_no": {"$in": batch_list}}
        ]
    }
    
    print(f"🔍 Query: {query}\n")
    
    # Stream documents with cursor (avoids loading entire result set into RAM at once)
    doc_count = 0
    bib_lap_groups = {}
    for doc in collection.find(query).batch_size(100):
        doc_count += 1
        bib = str(doc.get('bib_number', '')).zfill(4)
        lap = doc.get('Lap', '')
        key = f"{bib}_{lap}"
        
        if key not in bib_lap_groups:
            bib_lap_groups[key] = []
        bib_lap_groups[key].append(doc)
    
    if doc_count == 0:
        print("❌ No framecut images found with output='F'")
        return 0, 0
    
    print(f"📊 Found {doc_count} framecut images to process")
    print(f"📦 Grouped into {len(bib_lap_groups)} BIB+Lap combinations")
    
    total_processed = 0
    total_matched = 0
    total_deleted = 0
    
    # Process each BIB+Lap group
    for group_key, group_docs in bib_lap_groups.items():
        bib, lap = group_key.split('_', 1)
        print(f"\n🔄 Processing BIB {bib} {lap} ({len(group_docs)} frames)")
        
        # Pre-load all frames and score by sharpness for candidate selection
        all_frame_data = []
        
        for doc in group_docs:
            try:
                image_id = doc.get('image')
                if not image_id or not fs.exists(image_id):
                    continue
                
                grid_out = fs.get(image_id)
                image_bytes = grid_out.read()
                nparr = np.frombuffer(image_bytes, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                if frame is None:
                    continue
                
                # Sharpness score (Laplacian variance) for pre-filtering
                gray_qc = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                quality = cv2.Laplacian(gray_qc, cv2.CV_64F).var()
                all_frame_data.append((doc, frame, quality))
                
            except Exception as e:
                print(f"   ❌ Error loading frame: {e}")
                continue
        
        # Sort by quality (sharpest first), run detection on top N only
        all_frame_data.sort(key=lambda x: x[2], reverse=True)
        candidates = all_frame_data[:MAX_CANDIDATES_PER_GROUP]
        skipped_docs = [item[0] for item in all_frame_data[MAX_CANDIDATES_PER_GROUP:]]
        
        if len(all_frame_data) > MAX_CANDIDATES_PER_GROUP:
            print(f"   📊 Pre-filtered: {len(all_frame_data)} frames → top {len(candidates)} by sharpness")
        
        # Run detection on candidate frames only
        detection_results = []
        
        for doc, frame, _ in candidates:
            try:
                # Initialize detection results
                face_matched = False
                bib_detected = False
                face_id = None
                bib_number = None
                similarity = 0.0
                bib_confidence = 0.0
                face_bbox = None
                bib_bbox = None
                
                # ===== FACE: Check ALL faces until finding one matching expected BIB =====
                if faiss_index and faiss_index.ntotal > 0:
                    faces = face_app.get(frame)
                    if faces:
                        # Sort faces by size (largest first) for priority
                        sorted_faces = sorted(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]), reverse=True)
                        
                        for face in sorted_faces:
                            emb = recognition_model.get_embedding(frame, face.kps)
                            if emb is None:
                                continue
                            
                            faiss.normalize_L2(emb)
                            D, I = faiss_index.search(emb, k=1)
                            
                            if D[0][0] >= FACE_SIMILARITY_THRESHOLD:
                                matched_id = registered_ids[I[0][0]]
                                matched_id_padded = str(matched_id).strip().zfill(4)
                                
                                # Only accept if face matches expected BIB
                                if matched_id_padded == bib:
                                    face_id = matched_id
                                    similarity = float(D[0][0])
                                    face_matched = True
                                    face_bbox = tuple(map(int, face.bbox))
                                    print(f"   ✅ Face matched BIB {bib} (sim: {similarity:.2f}) - found matching face!")
                                    break  # Found the right person, stop checking
                                else:
                                    print(f"   ⏩ Face matched {matched_id} (sim: {D[0][0]:.2f}) - not BIB {bib}, checking next face...")
                
                # ===== BIB: Check ALL detected BIBs until finding one matching expected BIB =====
                bib_detections = bib_engine.detect_and_recognize(frame)
                if bib_detections:
                    # Sort by confidence (highest first)
                    sorted_bibs = sorted(bib_detections, key=lambda x: x.get('confidence', 0), reverse=True)
                    
                    for bib_det in sorted_bibs:
                        detected_bib = bib_det.get('bib', '')
                        det_confidence = bib_det.get('confidence', 0.0)
                        
                        if detected_bib and len(detected_bib) == 4:
                            # Exact match only
                            if detected_bib == bib and det_confidence >= BIB_MIN_CONFIDENCE:
                                bib_detected = True
                                bib_number = detected_bib
                                bib_confidence = det_confidence
                                bib_bbox = bib_det.get('bbox', None)
                                print(f"   ✅ BIB {bib} detected on frame (conf: {det_confidence:.2f}) - exact match!")
                                break
                            else:
                                print(f"   ⏩ BIB {detected_bib} detected (conf: {det_confidence:.2f}) - not BIB {bib}, checking next...")
                
                # Store detection result (including frame + bboxes for annotation)
                detection_results.append({
                    'doc': doc,
                    'frame': frame,
                    'face_matched': face_matched,
                    'bib_detected': bib_detected,
                    'bib_matches_expected': bib_detected and bib_number == bib,
                    'face_id': face_id,
                    'similarity': similarity,
                    'bib_number': bib_number,
                    'bib_confidence': bib_confidence,
                    'face_bbox': face_bbox,
                    'bib_bbox': bib_bbox,
                    'total_score': (similarity if face_matched else 0) + (bib_confidence if bib_detected else 0)
                })
                
            except Exception as e:
                print(f"   ❌ Error processing frame: {e}")
                continue
        
        # Decision logic: prioritized matching (face+bib > face-only > bib-only)
        tier1 = [r for r in detection_results if r['face_matched'] and r['bib_matches_expected']]
        tier2 = [r for r in detection_results if r['face_matched'] and not r['bib_matches_expected']]
        tier3 = [r for r in detection_results if not r['face_matched'] and r['bib_matches_expected']]
        matching_detections = tier1 or tier2 or tier3
        # Use same detection_type as face_bib_detector.py: "both", "face", "bib"
        match_tier = "both" if tier1 else ("face" if tier2 else "bib") if matching_detections else "none"
        
        if matching_detections:
            # CASE 1: Found matching detection(s) - keep best, delete rest
            best_match = max(matching_detections, key=lambda x: x['total_score'])
            
            print(f"   ✅ Found {len(matching_detections)} matching frames, keeping best one")
            print(f"   🎯 Best match: Face={best_match['face_matched']}, BIB={best_match['bib_detected']}, Score={best_match['total_score']:.3f}, Tier={match_tier}")
            
            # ===== ANNOTATE best frame with cyan rectangles =====
            annotated_frame = best_match['frame'].copy()
            CYAN = (0, 255, 255)  # BGR for cyan
            thickness = 4
            
            # Add explicit text tags for both Face and BIB detections
            font = cv2.FONT_HERSHEY_SIMPLEX
            
            # Annotate face match
            if best_match['face_matched'] and best_match.get('face_bbox'):
                fx1, fy1, fx2, fy2 = best_match['face_bbox']
                cv2.rectangle(annotated_frame, (fx1, fy1), (fx2, fy2), CYAN, thickness)
                # Add "FACE: [ID]" text label just above the face
                label = f"FACE: {best_match['face_id']}"
                cv2.putText(annotated_frame, label, (fx1, max(0, fy1 - 10)), font, 1.2, (0, 255, 0), 3)
            
            # Annotate BIB match
            if best_match['bib_detected'] and best_match.get('bib_bbox'):
                bx1, by1, bx2, by2 = best_match['bib_bbox']
                cv2.rectangle(annotated_frame, (bx1, by1), (bx2, by2), CYAN, thickness)
                # Add "BIB: [ID]" text label just below the bib
                label = f"BIB: {best_match['bib_number']}"
                cv2.putText(annotated_frame, label, (bx1, by2 + 35), font, 1.2, (0, 255, 255), 3)
            
            # Store annotated frame separately in GridFS (keep original for audit trail)
            _, img_encoded = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            annotated_image_id = fs.put(img_encoded.tobytes(), filename=f"{bib}_{lap}_annotated.jpg")
            
            print(f"   🖼️ Annotated frame saved (original preserved)")
            
            # Update the best frame to output="FB"
            update_fields = {
                "output": "FB",  # Framecut + detection successful
                "annotated_image": annotated_image_id,  # Annotated version (original in 'image')
                "face_recognized_flag": 1 if best_match['face_matched'] else 0,
                "bib_detection_flag": 1 if best_match['bib_detected'] else 0,
                "detection_type": match_tier  # "both", "face", or "bib" — same as live detector
            }
            
            if best_match['face_matched']:
                update_fields["face_id"] = best_match['face_id']
                update_fields["similarity"] = best_match['similarity']
            
            if best_match['bib_detected']:
                update_fields["bib_number"] = best_match['bib_number']
                update_fields["bib_confidence"] = best_match['bib_confidence']
            
            collection.update_one(
                {"_id": best_match['doc']["_id"]},
                {"$set": update_fields}
            )
            
            # Delete all other frames in this group (including pre-filtered ones)
            other_docs = [r['doc'] for r in detection_results if r['doc']['_id'] != best_match['doc']['_id']]
            other_docs.extend(skipped_docs)
            if other_docs:
                other_ids = [d['_id'] for d in other_docs]
                
                # FIX #7: Clean up GridFS images before deleting docs
                for d in other_docs:
                    img_id = d.get('image')
                    if img_id:
                        try:
                            fs.delete(img_id)
                        except Exception:
                            pass
                
                delete_result = collection.delete_many({"_id": {"$in": other_ids}})
                total_deleted += delete_result.deleted_count
                print(f"   🗑️ Deleted {delete_result.deleted_count} other frames (+ GridFS images)")
            
            total_matched += 1
            
        else:
            # CASE 2: No matching detection found - keep for manual review
            all_unmatched = len(detection_results) + len(skipped_docs)
            print(f"   ⚠️ No matching detection found, keeping all {all_unmatched} frames for manual review")
            
            for result in detection_results:
                # Use standard detection_type based on what was actually detected
                if result['face_matched'] and result['bib_detected']:
                    det_type = "both"
                elif result['face_matched']:
                    det_type = "face"
                elif result['bib_detected']:
                    det_type = "bib"
                else:
                    det_type = "none"
                update_fields = {
                    "output": "F",  # Keep for manual review
                    "face_recognized_flag": 1 if result['face_matched'] else 0,
                    "bib_detection_flag": 1 if result['bib_detected'] else 0,
                    "detection_type": det_type,
                    "needs_manual_review": True
                }
                
                if result['face_matched']:
                    update_fields["face_id"] = result['face_id']
                    update_fields["similarity"] = result['similarity']
                
                if result['bib_detected']:
                    update_fields["detected_bib_number"] = result['bib_number']
                    update_fields["bib_confidence"] = result['bib_confidence']
                
                collection.update_one(
                    {"_id": result['doc']["_id"]},
                    {"$set": update_fields}
                )
            
            # Mark skipped (pre-filtered) frames for manual review too
            for doc in skipped_docs:
                collection.update_one(
                    {"_id": doc["_id"]},
                    {"$set": {
                        "detection_type": "none",
                        "needs_manual_review": True
                    }}
                )
        
        total_processed += len(detection_results) + len(skipped_docs)
    
    print(f"\n📊 Processing Summary:")
    print(f"   Total frames processed: {total_processed}")
    print(f"   BIB+Lap groups with matches: {total_matched}")
    print(f"   Frames deleted (duplicates): {total_deleted}")
    print(f"   Frames kept for manual review: {total_processed - total_deleted - total_matched}")
    
    return total_processed, total_matched

# ==================== MAIN ====================
def main():
    parser = argparse.ArgumentParser(description="Framecut Face+BIB Detector (Optimized)")
    parser.add_argument("--venue", help="Location ID", required=True)
    parser.add_argument("--date", help="Date (YYYY-MM-DD)", required=True)
    parser.add_argument("--batches", help="Comma-separated batch numbers", required=True)
    parser.add_argument("--location_short", help="Location short name", required=True)
    parser.add_argument("--gpu", type=int, default=0, help="GPU ID")
    
    args = parser.parse_args()
    
    # Use database from environment variable (set by Flask) or build it
    DB_NAME = os.environ.get("DB_NAME")
    
    if not DB_NAME:
        # Fallback: Build dynamic database name with region support
        location_sanitized = args.location_short.replace(" ", "_").replace("-", "_")
        date_formatted = args.date.replace("-", "_")
        
        # Check region config
        region_prefix = "Rajasthan"
        if os.path.exists("region_config.json"):
            import json
            with open("region_config.json", 'r') as f:
                region_config = json.load(f)
                if region_config.get("mumbai_mode", False):
                    region_prefix = "Maharashtra"
                    print(f"[INFO] Mumbai mode enabled - using {region_prefix} prefix")
        
        DB_NAME = f"{region_prefix}_{location_sanitized}_{date_formatted}"
    
    print(f"📊 Database: {DB_NAME}")
    print(f"📍 Location: {args.location_short}")
    print(f"📅 Date: {args.date}")
    print(f"📦 Batches: {args.batches}")
    print(f"🎮 GPU: {args.gpu}")
    print("="*80 + "\n")
    
    # Initialize detection models
    print("⚡ Initializing Face Detection...")
    face_app = FaceAnalysis(providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    face_app.prepare(ctx_id=args.gpu, det_size=(640, 640))
    print("✅ Face Detection ready\n")
    
    print("⚡ Initializing Face Recognition Model...")
    recognition_model = MagFace("glintr100.onnx", gpu_id=args.gpu)
    print("✅ Face Recognition ready\n")
    
    print("⚡ Initializing BIB Detection (Optimized)...")
    bib_engine = BibDetectionEngine(gpu_id=args.gpu)
    print("✅ BIB Detection ready\n")
    
    # Connect to MongoDB
    client = pymongo.MongoClient(config.mongo_uri)
    db = client[DB_NAME]
    fs = GridFS(db, config.gridfs_bucket)
    
    # Parse batch list
    batch_list_int = []
    for b in args.batches.split(','):
        b = b.strip()
        if b.isdigit():
            batch_list_int.append(int(b))
    
    # Download registration images for selected batches to separate framecut folder
    reg_folder = f"static/registrations_framecut/{args.date}"
    download_registration_images(args.venue, args.date, batch_list_int, reg_folder)
    
    # Load registration images into FAISS
    faiss_index, registered_ids = load_registration_images(reg_folder, face_app, recognition_model)
    
    if faiss_index is None:
        print("⚠️ No registration images loaded - face recognition will be skipped")
    
    print("\n🔄 Processing framecut images...\n")
    
    # Process framecut images
    processed, matched = process_framecut_images(
        db, fs, face_app, recognition_model, bib_engine, 
        faiss_index, registered_ids, args
    )
    
    client.close()
    
    print("\n" + "="*80)
    print("✅ FRAMECUT DETECTION COMPLETE (OPTIMIZED)")
    print(f"📊 Processed: {processed} images")
    print(f"✅ Matched (FB): {matched}")
    print(f"❌ Manual Review (F): {processed - matched}")
    print("="*80 + "\n")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ FATAL ERROR: {e}")
        import traceback
        traceback.print_exc()
    finally:
        input("\nPress ENTER to exit...")
