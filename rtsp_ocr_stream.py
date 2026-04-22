import os
import cv2
import numpy as np
import pymongo
from gridfs import GridFS
from paddleocr import PaddleOCR
import re
from datetime import datetime
from bson import ObjectId
import logging
from multiprocessing import Pool, cpu_count, Queue, Event
import queue
import threading

# ==========================================
# Logging Configuration
# ==========================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)

# ==========================================
# Disable Paddle Debug Logs
# ==========================================
logging.getLogger("ppocr").setLevel(logging.ERROR)

# ==========================================
# Pipeline Configuration
# ==========================================
PREFETCH_QUEUE_SIZE = 1000
OCR_QUEUE_SIZE = 1000
BULK_WRITE_SIZE = 500
GRIDFS_LOADER_THREADS = 4
USE_GPU = True  # Set to True if GPU is available
SAVE_IMAGES_LOCAL = False  # Set to True to save images locally
LOCAL_SAVE_FOLDER = "ocr_images"  # Folder to save images

# Global worker resources (initialized once per worker process)
worker_ocr = None
worker_mongo_client = None
worker_db = None
worker_fs = None

# Create local save folder if enabled
if SAVE_IMAGES_LOCAL:
    os.makedirs(LOCAL_SAVE_FOLDER, exist_ok=True)

def worker_initializer(mongo_uri, db_name, gridfs_bucket):
    """Initialize resources once per worker process"""
    global worker_ocr, worker_mongo_client, worker_db, worker_fs
    try:
        # Initialize PaddleOCR once per worker - CPU mode for stability
        worker_ocr = PaddleOCR(
            use_angle_cls=True,
            lang='en',
            use_gpu=USE_GPU,  # Respect the USE_GPU setting
            show_log=False
        )

        # Initialize MongoDB connection once per worker
        worker_mongo_client = pymongo.MongoClient(mongo_uri)
        worker_db = worker_mongo_client[db_name]
        worker_fs = GridFS(worker_db, gridfs_bucket)
    except Exception as e:
        logging.error(f"Worker initialization failed: {e}")

# ==========================================
# LOAD CONFIG
# ==========================================
from config import Config

config = Config()

MONGO_URI = config.mongo_uri
GRIDFS_BUCKET = config.gridfs_bucket

print("\n===== MongoDB Config =====")
print("URI        :", MONGO_URI)
print("GridFS     :", GRIDFS_BUCKET)
print("==========================\n")

# ==========================================
# MAIN
# ==========================================
def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Run OCR on processed frames")
    parser.add_argument("--venue", help="Location ID", required=True)
    parser.add_argument("--date", help="Date ID", required=True)
    parser.add_argument("--batches", help="Comma-separated batch numbers", required=True)
    parser.add_argument("--location_short", help="Location short name", required=True)
    parser.add_argument("--rtsp", help="RTSP URL (unused but accepted for compatibility)")

    args = parser.parse_args()

    # Use database from config properties (requested by user to fix InvalidName error)
    DB_NAME = config.database_name
    
    print(f"🔄 Using Database: {DB_NAME}")
    
    # Connect to MongoDB with dynamic database
    client = pymongo.MongoClient(MONGO_URI)
    db = client[DB_NAME]
    
    # Collection names
    FACE_COLLECTION = config.face_recognition_tablename
    BIB_COLLECTION = config.bib_detections_tablename
    
    face_collection = db[FACE_COLLECTION]
    bib_collection = db[BIB_COLLECTION]
    fs = GridFS(db, GRIDFS_BUCKET)
    
    print(f"Face Collection: {FACE_COLLECTION}")
    print(f"Bib Collection : {BIB_COLLECTION}")

    # Build filter query
    query_filter = {}
    
    # Date filter - convert DD-MM-YYYY to YYYY-MM-DD to match MongoDB format
    if args.date:
        try:
            # Try to parse DD-MM-YYYY format
            parsed_date = datetime.strptime(args.date, "%d-%m-%Y")
            # Convert to YYYY-MM-DD format for MongoDB query
            query_filter["pet_date"] = parsed_date.strftime("%Y-%m-%d")
        except:
            # If parsing fails, use as-is (might already be YYYY-MM-DD)
            query_filter["pet_date"] = args.date
    
    # Batch filter
    if args.batches:
        base_batches = args.batches.split(',')
        batch_list = []
        for b in base_batches:
            b = b.strip()
            batch_list.append(b)
            if b.isdigit():
                batch_list.append(int(b))

        # Create combined batch string (e.g., "12_13_14_15_16_17_18")
        combined_batch = "_".join(sorted([b.strip() for b in base_batches]))

        batch_filter = {
            "$or": [
                {"batch": {"$in": batch_list}},
                {"batch_no": {"$in": batch_list}},
                {"batch_no": combined_batch}  # Match combined format
            ]
        }
        if "$and" not in query_filter:
            query_filter["$and"] = []
        query_filter["$and"].append(batch_filter)

    print(f"\n🔍 Processing with filter: {query_filter}")

    # OCR will be initialized in each worker process for multiprocessing
    print("\n🚀 OCR will be initialized in parallel worker processes...")

    # Process Face Collection
    print(f"\n===== Processing: FACE COLLECTION =====")
    face_query = query_filter.copy()
    face_query["$or"] = [
        {"ocr_flag": None},
        {"ocr_flag": {"$exists": False}}
    ]

    face_stats = process_collection(face_collection, "face_recognition_results", face_query, MONGO_URI, DB_NAME, GRIDFS_BUCKET)

    # Process Bib Collection
    print(f"\n===== Processing: BIB COLLECTION =====")
    bib_query = query_filter.copy()
    bib_query["$or"] = [
        {"ocr_flag": None},
        {"ocr_flag": {"$exists": False}}
    ]
    bib_stats = process_collection(bib_collection, "bib_detections", bib_query, MONGO_URI, DB_NAME, GRIDFS_BUCKET)

    # Print final summary
    print(f"\n{'='*60}")
    print(f"FINAL OCR SUMMARY")
    print(f"{'='*60}")
    print(f"\nFace Collection:")
    print(f"  Total records in database: {face_stats['total_in_db']}")
    print(f"  Already processed (skipped): {face_stats['already_processed']}")
    print(f"  Newly processed this run: {face_stats['success'] + face_stats['failed']}")
    print(f"    ✓ Success (got timestamp): {face_stats['success']}")
    print(f"    ✗ Failed (no timestamp): {face_stats['failed']}")
    
    print(f"\nBib Collection:")
    print(f"  Total records in database: {bib_stats['total_in_db']}")
    print(f"  Already processed (skipped): {bib_stats['already_processed']}")
    print(f"  Newly processed this run: {bib_stats['success'] + bib_stats['failed']}")
    print(f"    ✓ Success (got timestamp): {bib_stats['success']}")
    print(f"    ✗ Failed (no timestamp): {bib_stats['failed']}")
    
    print(f"\n{'='*60}")
    print(f"✅ OCR PROCESSING COMPLETE")
    print(f"{'='*60}\n")
    
    client.close()

# ==========================================
# OCR ROI
# ==========================================
# Focus on right side where timestamp appears (avoid black background)
OCR_X1, OCR_Y1, OCR_X2, OCR_Y2 = 0, 0, 250, 95

# Directory to save cropped OCR images for inspection
OCR_DEBUG_DIR = "ocr_debug_crops"
os.makedirs(OCR_DEBUG_DIR, exist_ok=True)

# ==========================================
# TIME → MILLISECONDS
# ==========================================
def video_time_to_millis_since_midnight(video_dt):
    return (
        (video_dt.hour * 3600 +
         video_dt.minute * 60 +
         video_dt.second) * 1000
        + video_dt.microsecond // 1000
    )


# ==========================================
# OCR TEXT CLEANUP
# ==========================================
def clean_ocr_text(text):
    text = re.sub(
        r'(\d{2}[/-]\d{2}[/-]\d{4})\s+\d+\s+(\d{1,2}:\d{1,2}:\d{1,2})',
        r'\1 \2',
        text
    )
    return text


# ==========================================
# TIMESTAMP PARSER
# ==========================================
def parse_ocr_timestamp(timestamp_str):
    parts = re.findall(r'\d+', timestamp_str)

    if len(parts) >= 6:
        d, m, y = parts[0], parts[1], parts[2]
        H, M, S = parts[3], parts[4], parts[5]

        if len(d) == 4:
            y, m, d = parts[0], parts[1], parts[2]

        # Fix common OCR errors
        d = d.zfill(2)
        m = m.zfill(2)
        
        # Handle malformed dates like "0370572026" -> "03/05/2026"
        # or "437052026" -> "03/05/2026"
        if len(d) > 2:
            # Extract first 2 digits as day
            d = d[:2]
        if len(m) > 2:
            # Extract first 2 digits as month
            m = m[:2]
        if len(y) > 4:
            # Extract last 4 digits as year
            y = y[-4:]
        
        # If day is invalid (>31), try to fix OCR misread
        if int(d) > 31:
            # Common OCR error: 43 -> 03, 41 -> 01, 42 -> 02
            if d.startswith('4') and len(d) == 2:
                d = '0' + d[1]
        
        # If month is invalid (>12), try to fix
        if int(m) > 12:
            if m.startswith('4') and len(m) == 2:
                m = '0' + m[1]

        # VALIDATION: Check for invalid time values (minutes/seconds must be 0-59)
        try:
            h_val = int(H)
            m_val = int(M)
            s_val = int(S)
            if m_val > 59 or s_val > 59:
                return None
        except:
            return None

        # VALIDATION: Check for invalid year (should be current year or close)
        try:
            y_val = int(y)
            if y_val < 2020 or y_val > 2030:
                return None
        except:
            return None

        # VALIDATION: Check for missing day (if day is 2 digits but looks like month/year combo)
        if len(parts) < 6:
            return None

        clean_str = f"{d}/{m}/{y} {H}:{M}:{S}"

        try:
            parsed = datetime.strptime(clean_str, "%d/%m/%Y %H:%M:%S")
            return parsed
        except:
            try:
                parsed = datetime.strptime(clean_str, "%Y/%m/%d %H:%M:%S")
                return parsed
            except:
                return None

    elif len(parts) >= 3:
        H, M, S = parts[-3], parts[-2], parts[-1]
        dummy_date = "01/01/2000"
        clean_str = f"{dummy_date} {H}:{M}:{S}"
        try:
            parsed = datetime.strptime(clean_str, "%d/%m/%Y %H:%M:%S")
            return parsed
        except:
            return None

    return None


# ==========================================
# GRIDFS LOADER
# ==========================================
def load_image_from_gridfs(file_id, fs):
    """Fast image decode using direct OpenCV (avoids PIL overhead)"""
    try:
        if not isinstance(file_id, ObjectId):
            file_id = ObjectId(file_id)

        if not fs.exists(file_id):
            return None

        grid_out = fs.get(file_id)
        image_bytes = grid_out.read()

        # Direct OpenCV decode - much faster than PIL
        nparr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        return frame

    except Exception as e:
        logging.error(f"GridFS load error: {e}")
        return None


# ==========================================
# GRIDFS LOADER THREAD
# ==========================================
def gridfs_loader_thread(doc_queue, frame_queue, stop_event):
    """Thread function to pass file_ids to frame queue (no image loading in threads)"""
    while not stop_event.is_set():
        try:
            doc_info = doc_queue.get(timeout=1)
            if doc_info is None:  # Sentinel to stop
                break

            doc_id, file_id = doc_info
            frame_queue.put((doc_id, file_id))
        except queue.Empty:
            continue
        except Exception as e:
            logging.error(f"GridFS loader error: {e}")


# ==========================================
# DOCUMENT FEEDER THREAD
# ==========================================
def document_feeder_thread(cursor, doc_queue, num_loaders):
    """Thread function to feed documents to loader queue (streaming approach)"""
    doc_count = 0
    for doc in cursor:
        if doc.get("image"):
            doc_queue.put((doc["_id"], doc.get("image")))
            doc_count += 1

    # Signal loaders to stop
    for _ in range(num_loaders):
        doc_queue.put(None)


# ==========================================
# FRAME GENERATOR
# ==========================================
def frame_generator(frame_queue):
    """Generator to stream frames from queue without loading all in RAM"""
    while True:
        item = frame_queue.get()
        if item is None:
            break
        yield item


# ==========================================
# PARALLEL OCR WORKER
# ==========================================
def ocr_worker(file_info):
    """Worker function for multiprocessing - loads image and processes OCR"""
    doc_id, file_id = file_info
    global worker_ocr, worker_fs
    try:
        frame = load_image_from_gridfs(file_id, worker_fs)

        if frame is None:
            return {
                "_id": doc_id,
                "success": False,
                "error": "Failed to load image",
                "ocr_flag": 1,
                "ocr_timestamp": None,
                "ocr_timestamp_ms": None
            }

        # Save image locally if enabled
        if SAVE_IMAGES_LOCAL:
            image_path = os.path.join(LOCAL_SAVE_FOLDER, f"{doc_id}.jpg")
            cv2.imwrite(image_path, frame)

        timestamp_str = extract_timestamp(frame, worker_ocr)

        if not timestamp_str:
            return {
                "_id": doc_id,
                "success": False,
                "error": "No timestamp extracted",
                "ocr_flag": 1,
                "ocr_timestamp": None,
                "ocr_timestamp_ms": None
            }

        video_dt = parse_ocr_timestamp(timestamp_str)
        if not video_dt:
            return {
                "_id": doc_id,
                "success": False,
                "error": "Failed to parse timestamp",
                "ocr_flag": 1,
                "ocr_timestamp": None,
                "ocr_timestamp_ms": None
            }

        timestamp_ms = video_time_to_millis_since_midnight(video_dt)

        # Extract time in HH:MM:SS format
        time_match = re.search(r'(\d{1,2}):(\d{1,2}):(\d{1,2})', str(video_dt))
        if time_match:
            h, m, s = time_match.groups()
            display_time = f"{h.zfill(2)}:{m.zfill(2)}:{s.zfill(2)}"
        else:
            display_time = str(video_dt)

        return {
            "_id": doc_id,
            "success": True,
            "ocr_flag": 1,
            "ocr_timestamp": display_time,
            "ocr_timestamp_ms": timestamp_ms
        }

    except Exception as e:
        return {
            "_id": doc_id,
            "success": False,
            "error": str(e),
            "ocr_flag": 1,
            "ocr_timestamp": None,
            "ocr_timestamp_ms": None
        }


# ==========================================
# OCR TIMESTAMP EXTRACTION
# ==========================================
def extract_timestamp(frame, ocr):
    if frame is None:
        return None

    roi = frame[OCR_Y1:OCR_Y2, OCR_X1:OCR_X2]
    if roi.size == 0:
        return None

    # Optimized preprocessing: grayscale, contrast boost, resize, convert to BGR
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.convertScaleAbs(gray, alpha=1.5, beta=0)
    gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)

    # PaddleOCR expects a 3-channel image, so we convert back to BGR
    img_for_ocr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    result = ocr.ocr(img_for_ocr, cls=False)

    if not result or not result[0]:
        return None

    # Handle standard PaddleOCR format vs PaddleX format
    if isinstance(result[0], dict) and 'rec_texts' in result[0]:
        # PaddleX dict format
        ocr_text = " ".join(result[0]['rec_texts']).strip()
    elif isinstance(result[0], list):
        # Standard list format
        try:
            ocr_text = " ".join([line[1][0] for line in result[0]]).strip()
        except Exception:
            return None
    else:
        return None

    ocr_text = clean_ocr_text(ocr_text)

    # Normalize common OCR errors
    normalized_text = ocr_text.replace("O", "0").replace("o", "0") \
                              .replace("l", "1").replace("I", "1") \
                              .replace("Z", "2").replace("S", "5") \
                              .replace("B", "8").replace("Q", "0").replace("?", "7")

    # Fix time separator errors: replace . or , with : in time patterns
    normalized_text = re.sub(r'(\d{1,2})[.,;](\d{1,2})[.,;](\d{1,2})', r'\1:\2:\3', normalized_text)

    candidates = [ocr_text, normalized_text]

    # PRIORITY 1: Extract TIME first (right side of text)
    patt_time = r'(\d{1,2})\s*[:]\s*(\d{1,2})\s*[:]\s*(\d{1,2})'
    patt_full = r'(\d{1,2}[/-]\d{2}[/-]\d{4}).*?(\d{1,2}\s*[:]\s*\d{1,2}\s*[:]\s*\d{1,2})'

    for text_cand in candidates:
        match_time = re.search(patt_time, text_cand)
        if match_time:
            h, m, s = match_time.groups()
            time_str = f"{h}:{m}:{s}"

            match_full = re.search(patt_full, text_cand)
            if match_full:
                date_part = match_full.group(1)
                time_part = match_full.group(2)
                time_part_clean = re.sub(r'\s+', '', time_part)
                return f"{date_part} {time_part_clean}"
            else:
                return time_str

    # PRIORITY 2: Try full date+time pattern
    for text_cand in candidates:
        match = re.search(patt_full, text_cand)
        if match:
            date_part = match.group(1)
            time_part = match.group(2)
            time_part_clean = re.sub(r'\s+', '', time_part)
            return f"{date_part} {time_part_clean}"

    # PRIORITY 3: Try short time HH:MM (append :00 for seconds)
    patt_time_short = r'(\d{1,2})\s*[:]\s*(\d{1,2})(?:\s+|$)'
    for text_cand in candidates:
        match_short = re.search(patt_time_short, text_cand)
        if match_short:
            h, m = match_short.groups()
            time_str = f"{h}:{m}:00"
            return time_str

    return None

# ==========================================
# PROCESS COLLECTION UPDATE
# ==========================================
def process_collection(collection, name, query, mongo_uri, db_name, gridfs_bucket):
    """
    3-Stage Producer-Consumer Pipeline:
    Stage 1: GridFS Loader (I/O bound) - ThreadPoolExecutor
    Stage 2: OCR Processing (CPU/GPU bound) - multiprocessing.Pool
    Stage 3: Mongo Bulk Writer (DB bound) - main process
    """
    # Get total records matching batch/date filter (before ocr_flag filter)
    base_query = {k: v for k, v in query.items() if k != "$or"}
    total_in_db = collection.count_documents(base_query) if base_query else collection.count_documents({})

    # Get already processed count
    already_processed_query = base_query.copy()
    already_processed_query["ocr_flag"] = 1
    already_processed = collection.count_documents(already_processed_query)

    # Get pending count (to be processed this run)
    pending = collection.count_documents(query)

    logging.info(f"\n{'='*60}")
    logging.info(f"Collection: {name}")
    logging.info(f"{'='*60}")
    logging.info(f"Total records in database: {total_in_db}")
    logging.info(f"Already processed (skipped): {already_processed}")
    logging.info(f"Pending OCR this run: {pending}")
    logging.info(f"{'='*60}")

    # Optimize worker count based on CPU/GPU
    if USE_GPU:
        num_workers = 3  # GPU: limited workers
        loader_threads = 4
    else:
        num_workers = min(8, max(1, cpu_count() - 1))  # CPU: capped at 8 to prevent overload
        loader_threads = GRIDFS_LOADER_THREADS

    logging.info(f"Using {num_workers} OCR workers for batch processing")

    # Use persistent Mongo cursor with batch_size for efficiency
    cursor = collection.find(query, batch_size=500)

    processed = 0
    success = 0
    failed = 0
    bulk_ops = []

    # Load all file_ids first, then process in batches
    logging.info("Loading document IDs from MongoDB...")
    doc_ids = []
    for doc in cursor:
        if doc.get("image"):
            doc_ids.append((doc["_id"], doc.get("image")))
    logging.info(f"Loaded {len(doc_ids)} document IDs")

    # Process in batches
    batch_size = 100  # Reduced for more frequent updates
    total_docs = len(doc_ids)
    logging.info(f"Total documents to OCR: {total_docs}")
    logging.info(f"Using {num_workers} workers, batch size: {batch_size}")
    logging.info("="*60)

    with Pool(processes=num_workers, initializer=worker_initializer, initargs=(mongo_uri, db_name, gridfs_bucket)) as pool:
        for i in range(0, len(doc_ids), batch_size):
            batch = doc_ids[i:i + batch_size]
            chunk_num = i // batch_size + 1
            total_chunks = (len(doc_ids) + batch_size - 1) // batch_size
            logging.info(f"Processing chunk {chunk_num}/{total_chunks} ({len(batch)} documents)...")

            batch_results = pool.imap_unordered(ocr_worker, batch)

            for result in batch_results:
                doc_id = result.pop("_id")
                bulk_ops.append(pymongo.UpdateOne({"_id": doc_id}, {"$set": result}))

                if result.get("success"):
                    success += 1
                else:
                    failed += 1

                processed += 1

                # Show progress every 50 records (more frequent feedback)
                if processed % 50 == 0:
                    pct = (processed / total_docs) * 100
                    logging.info(f"  → Progress: {processed}/{total_docs} ({pct:.1f}%) | Success: {success} | Failed: {failed}")

                # Bulk write when buffer is full
                if len(bulk_ops) >= BULK_WRITE_SIZE:
                    collection.bulk_write(bulk_ops, ordered=False, bypass_document_validation=True)
                    bulk_ops = []

                    # Periodic logging every 1000 records
                    if processed % 1000 == 0:
                        logging.info(f"💾 Saved {processed} records to MongoDB")

            logging.info(f"  ✅ Chunk {chunk_num} complete ({success} success, {failed} failed so far)")

        # Write remaining bulk operations
        if bulk_ops:
            collection.bulk_write(bulk_ops, ordered=False, bypass_document_validation=True)

    # Print summary for this collection
    logging.info(f"\n{'='*60}")
    logging.info(f"SUMMARY: {name}")
    logging.info(f"{'='*60}")
    logging.info(f"Newly processed this run: {processed}")
    logging.info(f"  Success (got timestamp): {success}")
    logging.info(f"  Failed (no timestamp): {failed}")
    logging.info(f"{'='*60}")

    return {
        'total_in_db': total_in_db,
        'already_processed': already_processed,
        'pending': pending,
        'success': success,
        'failed': failed
    }


if __name__ == "__main__":
    main()
