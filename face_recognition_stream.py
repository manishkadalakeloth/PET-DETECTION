"""
Simplified Face Recognition Stream
Based on your working code with face detection added
"""
import os
import cv2
import time
import uuid
import argparse
import numpy as np
import pymongo
import re
import torch
from collections import deque

from ultralytics import YOLO
from paddleocr import PaddleOCR
from gridfs import GridFS
from datetime import datetime, timedelta
from urllib.parse import parse_qs

# Import InsightFace for face recognition
from insightface.app import FaceAnalysis

# ================= CONFIG =================
DETECT_W = 640
DETECT_H = 640
FRAME_SKIP = 2

CONF_PERSON = 0.20
CHEST_TOP = 0.15
CHEST_BOTTOM = 0.45
DEDUP_WINDOW_SEC = 2

# Face recognition config
FACE_SIMILARITY_THRESHOLD = 0.5
MIN_FACE_SIZE = 50

# glitch control
SMALL_GLITCH_MAX = 8
STALL_TIMEOUT_SEC = 2.5
RECONNECT_DELAY = 0.5

# Corruption detection parameters
TIMING_WINDOW_SIZE = 10
EXPECTED_FRAME_INTERVAL = FRAME_SKIP / 25.0  # Expected seconds between processed frames
SLOW_PLAYBACK_THRESHOLD = 2.0
FAST_PLAYBACK_THRESHOLD = 0.4
VARIANCE_THRESHOLD = 2.0
TIMELINE_DRIFT_THRESHOLD = 2.5
MAX_CORRUPTION_DURATION = 5.0  # Reconnect after 5 seconds of corruption

# ================= DEDUP =================
bib_dedup = {}
face_dedup = {}

def allow_insert(cache, key):
    now = time.time()
    if key in cache and now - cache[key] < DEDUP_WINDOW_SEC:
        return False
    cache[key] = now
    return True

# ================= CORRUPTION DETECTION =================
class TimingAnalyzer:
    def __init__(self, window_size=10):
        self.frame_times = deque(maxlen=window_size)  # Real capture times
        self.calculated_times = deque(maxlen=window_size)  # Expected times
        self.frame_intervals = deque(maxlen=window_size-1)  # Time between frames
        self.start_time = time.time()
        
    def add_frame(self, calculated_time):
        """Add a new frame timing data"""
        current_real_time = time.time()
        
        self.calculated_times.append(calculated_time)
        self.frame_times.append(current_real_time)
        
        # Calculate interval between frames
        if len(self.frame_times) >= 2:
            interval = self.frame_times[-1] - self.frame_times[-2]
            self.frame_intervals.append(interval)
    
    def detect_corruption(self):
        """Detect if current frame timing indicates corruption"""
        if len(self.frame_intervals) < 5:  # Need more data for reliable detection
            return False, 0, "Insufficient data"
        
        # Analyze recent frame intervals
        recent_intervals = list(self.frame_intervals)[-5:]
        avg_interval = sum(recent_intervals) / len(recent_intervals)
        
        # Check for timing anomalies
        deviation = abs(avg_interval - EXPECTED_FRAME_INTERVAL)
        
        # Detect various corruption patterns
        corruption_indicators = []
        
        # 1. Intervals too long (lag/freeze)
        if avg_interval > EXPECTED_FRAME_INTERVAL * SLOW_PLAYBACK_THRESHOLD:
            corruption_indicators.append(f"Slow playback: {avg_interval:.1f}s vs expected {EXPECTED_FRAME_INTERVAL:.1f}s")
        
        # 2. Intervals too short (fast forward/skip)
        elif avg_interval < EXPECTED_FRAME_INTERVAL * FAST_PLAYBACK_THRESHOLD:
            corruption_indicators.append(f"Fast playback: {avg_interval:.1f}s vs expected {EXPECTED_FRAME_INTERVAL:.1f}s")
        
        # 3. High variance in intervals (unstable stream)
        if len(recent_intervals) >= 5:
            variance = sum((x - avg_interval) ** 2 for x in recent_intervals) / len(recent_intervals)
            if variance > VARIANCE_THRESHOLD:
                corruption_indicators.append(f"Unstable timing: variance {variance:.2f}")
        
        # 4. Check against expected progression
        if len(self.calculated_times) >= 2:
            expected_progression = (self.calculated_times[-1] - self.calculated_times[-2]).total_seconds()
            actual_progression = self.frame_times[-1] - self.frame_times[-2]
            
            progression_diff = abs(actual_progression - expected_progression)
            if progression_diff > TIMELINE_DRIFT_THRESHOLD:
                corruption_indicators.append(f"Timeline drift: {progression_diff:.1f}s")
        
        # Only mark as corrupted if indicators exist and deviation is significant
        is_corrupted = len(corruption_indicators) > 0 and deviation > 0.8
        
        return is_corrupted, deviation, "; ".join(corruption_indicators)
    
    def get_stats(self):
        """Get current timing statistics"""
        if not self.frame_intervals:
            return {}
        
        intervals = list(self.frame_intervals)
        return {
            'avg_interval': sum(intervals) / len(intervals),
            'min_interval': min(intervals),
            'max_interval': max(intervals),
            'total_frames': len(self.calculated_times),
            'total_runtime': time.time() - self.start_time
        }

class CorruptionTracker:
    def __init__(self):
        self.current_corruption_start = None
        self.current_corruption_end = None
        self.corruption_segments = []
        self.last_frame_corrupted = False
        
    def add_frame(self, timestamp, is_corrupted, reason=""):
        """Track corruption segments"""
        if is_corrupted:
            if not self.last_frame_corrupted:
                # Start of new corruption segment
                self.current_corruption_start = timestamp
                print(f"🔴 CORRUPTION STARTED at {timestamp.strftime('%H:%M:%S.%f')[:-3]}: {reason}")
            
            # Update end time (in case this is the last corrupted frame)
            self.current_corruption_end = timestamp
            
        else:
            if self.last_frame_corrupted:
                # End of corruption segment
                if self.current_corruption_start and self.current_corruption_end:
                    duration = (self.current_corruption_end - self.current_corruption_start).total_seconds()
                    self.corruption_segments.append((
                        self.current_corruption_start, 
                        self.current_corruption_end, 
                        reason,
                        duration
                    ))
                    print(f"🟢 CORRUPTION ENDED at {self.current_corruption_end.strftime('%H:%M:%S.%f')[:-3]} (Duration: {duration:.1f}s)")
                
                self.current_corruption_start = None
                self.current_corruption_end = None
        
        self.last_frame_corrupted = is_corrupted
    
    def get_current_duration(self):
        """Get duration of current corruption segment"""
        if self.current_corruption_start and self.current_corruption_end:
            return (self.current_corruption_end - self.current_corruption_start).total_seconds()
        return 0
    
    def finalize(self):
        """Handle any ongoing corruption at the end"""
        if self.last_frame_corrupted and self.current_corruption_start:
            duration = (self.current_corruption_end - self.current_corruption_start).total_seconds()
            self.corruption_segments.append((
                self.current_corruption_start, 
                self.current_corruption_end, 
                "Stream ended during corruption",
                duration
            ))
    
    def get_summary(self):
        """Get corruption summary"""
        if not self.corruption_segments:
            return "✅ No corruption detected!"
        
        total_corrupted_time = sum(segment[3] for segment in self.corruption_segments)
        return f"📊 Total corruption: {len(self.corruption_segments)} segments, {total_corrupted_time:.1f}s"

# ================= LOAD CONFIG =================
keys = {}
with open("mongodb_config.properties", encoding="utf-8", errors="ignore") as f:
    for line in f:
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            keys[k.strip()] = v.strip()

# ================= MONGODB =================
mongo = pymongo.MongoClient(keys["mongo_uri"])
db = mongo[keys["database_name"]]
bib_collection = db[keys["face_recognition_tablename"]]
fs = GridFS(db, "images")

# ================= UTILS =================
def video_time_to_millis_since_midnight(dt):
    return (dt.hour*3600 + dt.minute*60 + dt.second)*1000 + dt.microsecond//1000

def is_valid_bib(text):
    t = text.strip().upper().replace(" ", "")
    return bool(re.fullmatch(r"[0-9]{3,5}[A-Z]?", t))

# ✅ ONLY 3 or 4 digits AND not "000"
def is_valid_bib_length(text):
    digits_only = re.sub(r"\D", "", text)
    if len(digits_only) not in (3, 4):
        return False
    if digits_only == "000":
        return False
    return True

# ================= MODELS =================
yolo = YOLO("yolov8n.pt")
ocr = PaddleOCR(
    lang="en",
    use_angle_cls=False,
    show_log=False,
    use_gpu=torch.cuda.is_available()
)

# Initialize Face Recognition
print("🔧 Initializing Face Recognition...")
face_app = FaceAnalysis(
    name="buffalo_l",
    providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
)
face_app.prepare(ctx_id=0, det_size=(640, 640))
print("✅ Face Recognition ready")

# ================= FACE REGISTRATION LOADING =================
def load_registration_faces(venue, date, batch_no):
    """Load registration faces for recognition"""
    import faiss
    
    base_folder = os.path.join("static", "registrations", venue, date)
    index = faiss.IndexFlatIP(512)
    ids = []
    loaded = 0
    failed = 0
    
    print(f"Loading registration faces from: {base_folder}")
    
    for batch_num in batch_no:
        batch_folder = os.path.join(base_folder, f"batch_{batch_num}")
        if not os.path.exists(batch_folder):
            print(f"   ⚠️ Batch {batch_num} folder not found")
            continue
        
        files = [f for f in os.listdir(batch_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        print(f"   Batch {batch_num}: {len(files)} images")
        
        for file in files:
            bib = os.path.splitext(file)[0]
            path = os.path.join(batch_folder, file)
            try:
                img = cv2.imread(path)
                if img is None:
                    failed += 1
                    continue
                
                # Get faces
                faces = face_app.get(img)
                if not faces:
                    failed += 1
                    continue
                
                # Use largest face
                face = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
                emb = face.normed_embedding
                if emb is None:
                    failed += 1
                    continue
                
                emb = emb.astype('float32').reshape(1, -1)
                faiss.normalize_L2(emb)
                index.add(emb)
                ids.append(bib)
                loaded += 1
                
                if loaded <= 3:
                    print(f"   ✓ Loaded BIB {bib}")
                
            except Exception as e:
                print(f"   ✗ Error loading {file}: {e}")
                failed += 1
    
    print(f"✅ Loaded {loaded} faces (Failed: {failed})")
    return index, ids

# ================= RTSP PARSER =================
def parse_rtsp_url(rtsp):
    base, q = rtsp.split("?", 1)
    p = parse_qs(q)
    begin = datetime.strptime(p["beginTime"][0], "%Y%m%dT%H%M%S")
    end = datetime.strptime(p["endTime"][0], "%Y%m%dT%H%M%S")
    return base, begin, end

# ================= PLAYBACK =================
def playback_stream(cam_id, base_rtsp, begin_dt, end_dt, date, batch_no, venue=None, display=True):
    """
    Robust RTSP stream processing with face recognition and bib detection
    """
    
    # Initialize batch configuration
    current_batch_key = str(batch_no[0]) if batch_no else "0"
    print(f"[INFO] BATCH USED : {current_batch_key}")

    # Load registration faces for face recognition
    face_index, face_ids = load_registration_faces(venue, date, batch_no)
    has_face_recognition = face_index.ntotal > 0 if face_index else False
    print(f"Face recognition available: {has_face_recognition}")

    # Stream state variables
    current_begin = begin_dt
    last_good_pts_ms = 0
    small_glitch_count = 0
    last_frame_time = time.time()
    
    # Frame counting
    frame_index = 0
    processed_frames = 0
    corrupted_frames = 0
    detected_bibs = 0
    detected_faces = 0
    
    # Initialize corruption detection
    analyzer = TimingAnalyzer(TIMING_WINDOW_SIZE)
    corruption_tracker = CorruptionTracker()
    
    # Stream properties (cached for performance)
    stream_fps = None
    frame_duration_ms = None
    
    def build_rtsp(start_dt):
        """Build RTSP URL with playback parameters"""
        return (
            f"{base_rtsp}?playBackMode=1"
            f"&beginTime={start_dt:%Y%m%dT%H%M%S}"
            f"&endTime={end_dt:%Y%m%dT%H%M%S}"
        )

    def connect_stream(start_dt):
        """Connect to RTSP stream with error handling"""
        url = build_rtsp(start_dt)
        location_info = f" for {venue}" if venue else ""
        print(f"🔗 Connecting to{location_info}: {url[:100]}...")
        
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            # Try default backend
            cap.release()
            cap = cv2.VideoCapture(url)
            
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            print(f"✅ Stream connected successfully{location_info}")
        else:
            print(f"❌ Failed to connect to stream{location_info}")
            
        return cap

    def get_stream_properties(cap):
        """Get and cache stream properties"""
        nonlocal stream_fps, frame_duration_ms
        
        if stream_fps is None:
            stream_fps = cap.get(cv2.CAP_PROP_FPS)
            if not stream_fps or stream_fps <= 0:
                stream_fps = 25.0  # Default fallback
                print(f"⚠️ Invalid FPS, using default: {stream_fps}")
            else:
                print(f"📺 Stream FPS: {stream_fps}")
                
            frame_duration_ms = 1000.0 / stream_fps
            
        return stream_fps, frame_duration_ms

    def reset_corruption_detection():
        """Reset corruption detection after reconnection"""
        nonlocal analyzer, corruption_tracker
        analyzer = TimingAnalyzer(TIMING_WINDOW_SIZE)
        corruption_tracker = CorruptionTracker()
        print("🔄 Corruption detection reset")

    def cleanup_resources(cap):
        """Comprehensive resource cleanup"""
        try:
            if cap and cap.isOpened():
                cap.release()
                print("🧹 Video capture released")
                
            if display:
                cv2.destroyAllWindows()
                print("🧹 OpenCV windows closed")
                
            # Force garbage collection for large objects
            import gc
            gc.collect()
            
        except Exception as e:
            print(f"⚠️ Error during cleanup: {e}")

    def handle_reconnection(reason="Unknown"):
        """Handle stream reconnection with proper state management"""
        nonlocal current_begin, last_good_pts_ms, small_glitch_count, stream_fps, frame_duration_ms
        
        print(f"🔄 Reconnecting due to: {reason}")
        cap.release()
        time.sleep(RECONNECT_DELAY)
        
        # Advance timeline based on frame_index
        time_elapsed = timedelta(milliseconds=frame_index * frame_duration_ms) if frame_duration_ms else timedelta(0)
        current_begin = begin_dt + time_elapsed
        
        print(f"⏭️ Advanced timeline to absolute position: {current_begin.strftime('%H:%M:%S')}")
        
        # Reset state
        last_good_pts_ms = 0
        small_glitch_count = 0
        stream_fps = None
        frame_duration_ms = None
        
        # Reset corruption detection
        reset_corruption_detection()
        
        return connect_stream(current_begin)

    def process_face_detection(frame, video_dt):
        """Process face detection and recognition"""
        nonlocal detected_faces
        
        try:
            # Get faces from frame
            faces = face_app.get(frame)
            if not faces:
                return
            
            # Filter by size
            valid_faces = []
            for face in faces:
                x1, y1, x2, y2 = face.bbox
                w, h = x2 - x1, y2 - y1
                if w >= MIN_FACE_SIZE and h >= MIN_FACE_SIZE:
                    valid_faces.append((face, w, h))
            
            if not valid_faces:
                return
            
            # Sort by size (largest first)
            valid_faces.sort(key=lambda x: x[1] * x[2], reverse=True)
            
            # Process each face
            for face, w, h in valid_faces[:5]:  # Max 5 faces per frame
                emb = face.normed_embedding
                if emb is None:
                    continue
                
                emb = emb.astype('float32').reshape(1, -1)
                faiss.normalize_L2(emb)
                
                # Face recognition
                matched_id = None
                similarity = 0.0
                
                if has_face_recognition:
                    D, I = face_index.search(emb, k=1)
                    if D[0][0] >= FACE_SIMILARITY_THRESHOLD:
                        matched_id = face_ids[I[0][0]]
                        similarity = D[0][0]
                
                # Get face position
                x1, y1, x2, y2 = map(int, face.bbox)
                face_id = matched_id if matched_id else f"UID{len(valid_faces)}"
                
                # Deduplication
                dedup_key = f"{face_id}_{cam_id}_{current_batch_key}"
                if not allow_insert(face_dedup, dedup_key):
                    continue
                
                # Draw face rectangle and ID
                color = (0, 255, 0) if matched_id else (128, 128, 128)  # Green for matched, gray for unknown
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, face_id, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                
                # Save to MongoDB if matched
                if matched_id:
                    try:
                        img_id = fs.put(cv2.imencode(".jpg", frame)[1].tobytes())
                        
                        bib_collection.insert_one({
                            "bib_number": matched_id,
                            "pet_date": date,
                            "batch_no": current_batch_key,
                            "timestamp": video_time_to_millis_since_midnight(video_dt),
                            "camera_id": cam_id,
                            "image": img_id,
                            "source": "face",
                            "ai_unique_id": uuid.uuid4().hex,
                            "similarity": float(similarity)
                        })
                        
                        detected_faces += 1
                        print(f"✅ Detected face: {face_id} (similarity: {similarity:.2f}, total: {detected_faces})")
                        
                    except Exception as e:
                        print(f"❌ MongoDB insert error: {e}")
                
        except Exception as e:
            print(f"❌ Face processing error: {e}")

    def process_bib_detection(frame_org, frame_det, sx, sy, video_dt):
        """Process YOLO detection and OCR for bib numbers"""
        nonlocal detected_bibs
        
        try:
            # YOLO person detection
            results = yolo(
                frame_det,
                conf=0.35,
                classes=[0],  # Person class
                iou=0.45,
                max_det=10,
                verbose=False
            )[0]
            
            if not hasattr(results, 'boxes') or results.boxes is None:
                return
                
            # Process each detected person
            for box in results.boxes.xyxy.cpu().numpy():
                x1, y1, x2, y2 = map(int, box)

                # Scale coordinates back to original frame
                x1o, x2o = int(x1 * sx), int(x2 * sx)
                y1o, y2o = int(y1 * sy), int(y2 * sy)

                h = y2o - y1o
                w = x2o - x1o

                # Filter small detections
                if h < 0.25 * frame_org.shape[0]:
                    continue

                # Extract chest region
                pad_x = int(0.15 * w)
                cx1 = max(0, x1o + pad_x)
                cx2 = min(frame_org.shape[1], x2o - pad_x)
                cy1 = int(y1o + CHEST_TOP * h)
                cy2 = int(y1o + CHEST_BOTTOM * h)

                if cx2 <= cx1 or cy2 <= cy1:
                    continue

                chest = frame_org[cy1:cy2, cx1:cx2]
                if chest.size == 0:
                    continue

                # Prepare for OCR
                gray = cv2.cvtColor(chest, cv2.COLOR_BGR2GRAY)
                gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

                # OCR
                try:
                    best_text, best_conf = None, 0
                    ocr_res = ocr.ocr(gray, cls=False)

                    if ocr_res and ocr_res[0]:
                        for line in ocr_res[0]:
                            if len(line) >= 2:
                                text, conf = line[1]
                                if is_valid_bib(text) and conf > best_conf:
                                    best_text, best_conf = text, conf

                    if best_text and is_valid_bib_length(best_text):
                        dedup_key = f"{best_text}_{cam_id}_{current_batch_key}"
                        
                        if not allow_insert(bib_dedup, dedup_key):
                            continue
                        
                        # Draw bib text
                        cv2.putText(
                            frame_det,
                            f"{best_text}",
                            (x1, y2 + 25),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 255, 255),
                            2
                        )

                        # Save to MongoDB
                        try:
                            img_id = fs.put(cv2.imencode(".jpg", frame_det)[1].tobytes())

                            bib_collection.insert_one({
                                "bib_number": best_text,
                                "pet_date": date,
                                "batch_no": current_batch_key,
                                "timestamp": video_time_to_millis_since_midnight(video_dt),
                                "camera_id": cam_id,
                                "image": img_id,
                                "source": "bib",
                                "ai_unique_id": uuid.uuid4().hex,
                                "ocr_confidence": best_conf
                            })
                            
                            detected_bibs += 1
                            print(f"✅ Detected bib: {best_text} (conf: {best_conf:.2f}, total: {detected_bibs})")
                            
                        except Exception as e:
                            print(f"❌ MongoDB insert error: {e}")
                            
                except Exception as e:
                    print(f"⚠️ OCR processing error: {e}")
                    continue
                    
        except Exception as e:
            print(f"❌ YOLO processing error: {e}")

    # Main processing loop
    cap = connect_stream(current_begin)
    
    try:
        while current_begin < end_dt:
            if not cap.isOpened():
                cap = handle_reconnection("Stream not opened")
                continue

            ret, frame_org = cap.read()
            if not ret or frame_org is None:
                now = time.time()
                small_glitch_count += 1

                if small_glitch_count <= SMALL_GLITCH_MAX:
                    continue

                if now - last_frame_time > STALL_TIMEOUT_SEC:
                    cap = handle_reconnection("Stream stalled")
                    continue
                continue

            frame_index += 1
            small_glitch_count = 0
            last_frame_time = time.time()

            # Apply frame skipping
            if frame_index % FRAME_SKIP != 0:
                continue

            processed_frames += 1

            # Get stream properties
            fps, frame_duration_ms = get_stream_properties(cap)

            pts = cap.get(cv2.CAP_PROP_POS_MSEC)
            if pts > 0:
                last_good_pts_ms = pts

            # Calculate timestamps
            calculated_dt = begin_dt + timedelta(milliseconds=frame_index * frame_duration_ms)
            video_dt = calculated_dt

            # Corruption detection
            analyzer.add_frame(calculated_dt)
            is_corrupted, deviation, reason = analyzer.detect_corruption()
            corruption_tracker.add_frame(calculated_dt, is_corrupted, reason)

            if is_corrupted:
                corrupted_frames += 1
                print(f"⚠️ Corrupted frame: {reason}")
                
                corruption_duration = corruption_tracker.get_current_duration()
                if corruption_duration > MAX_CORRUPTION_DURATION:
                    cap = handle_reconnection(f"Prolonged corruption ({corruption_duration:.1f}s)")
                    continue
                continue

            # Process frame for detection
            frame_det = cv2.resize(frame_org, (DETECT_W, DETECT_H))
            sx = frame_org.shape[1] / DETECT_W
            sy = frame_org.shape[0] / DETECT_H

            # Face detection
            process_face_detection(frame_org, video_dt)

            # Bib detection
            process_bib_detection(frame_org, frame_det, sx, sy, video_dt)

            # Display
            if display:
                # Add status overlay
                timestamp_text = video_dt.strftime("%H:%M:%S")
                location_text = venue or "No Location"
                
                frame_height, frame_width = frame_det.shape[:2]
                
                overlay_width = 400
                overlay_height = 80
                overlay_x = 10
                overlay_y = frame_height - overlay_height - 10
                
                cv2.rectangle(frame_det, (overlay_x, overlay_y), (overlay_x + overlay_width, overlay_y + overlay_height), (0, 0, 0), -1)
                cv2.rectangle(frame_det, (overlay_x, overlay_y), (overlay_x + overlay_width, overlay_y + overlay_height), (255, 255, 255), 1)
                
                cv2.putText(frame_det, f"Loc: {location_text}", (overlay_x + 5, overlay_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                cv2.putText(frame_det, f"Time: {timestamp_text}", (overlay_x + 5, overlay_y + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
                cv2.putText(frame_det, f"Faces: {detected_faces} | Bibs: {detected_bibs}", (overlay_x + 5, overlay_y + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
                
                window_title = f"{cam_id} - {venue}" if venue else cam_id
                cv2.imshow(window_title, frame_det)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("🛑 Display window closed by user")
                    break

            # Progress reporting
            if processed_frames % 100 == 0:
                corruption_rate = (corrupted_frames / frame_index) * 100 if frame_index > 0 else 0
                current_time = video_dt.strftime("%H:%M:%S")
                print(f"📊 Progress: {processed_frames} processed, Faces: {detected_faces}, Bibs: {detected_bibs}, Corruption: {corruption_rate:.1f}% @ {current_time}")

    except KeyboardInterrupt:
        print("\n🛑 Interrupted by user")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        corruption_tracker.finalize()
        
        final_stats = analyzer.get_stats()
        location_info = f" for {venue}" if venue else ""
        print(f"\n📊 Final Statistics{location_info}:")
        print(f"   Camera: {cam_id}")
        if venue:
            print(f"   Location: {venue}")
        print(f"   Total frames read: {frame_index}")
        print(f"   Processed frames: {processed_frames}")
        print(f"   Corrupted frames: {corrupted_frames}")
        print(f"   Detected faces: {detected_faces}")
        print(f"   Detected bibs: {detected_bibs}")
        
        if final_stats:
            print(f"   Average frame interval: {final_stats['avg_interval']:.2f}s")
            print(f"   Total runtime: {final_stats['total_runtime']:.1f}s")
            
        print(f"   {corruption_tracker.get_summary()}")
        
        cleanup_resources(cap)

# ================= MAIN =================
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cam_id", required=True)
    p.add_argument("--rtsp", required=True)
    p.add_argument("--date", required=True)
    p.add_argument("--batch_no", nargs="+", default=[])
    p.add_argument("--display", action="store_true")
    p.add_argument("--venue")
    p.add_argument("--gpu_id")
    args = p.parse_args()

    print("\n" + "="*60)
    print(f"📍 LOCATION : {args.venue}")
    print(f"📷 CAMERA   : {args.cam_id}")
    print(f"🕒 DATE     : {args.date}")
    print(f"🧩 BATCH    : {args.batch_no}")
    print("="*60 + "\n")

    base, begin, end = parse_rtsp_url(args.rtsp)

    playback_stream(
        args.cam_id,
        base,
        begin,
        end,
        args.date,
        args.batch_no,
        venue=args.venue,
        display=args.display
    )

if __name__ == "__main__":
    main()
