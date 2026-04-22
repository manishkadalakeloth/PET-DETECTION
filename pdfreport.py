import pymongo
from gridfs import GridFS
from bson import ObjectId

import csv
import io
import os
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

# ReportLab
from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer,
    PageBreak, Image as RLImage,
    Table, TableStyle
)
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.units import inch

# Image optimize
import cv2
import numpy as np

# ================= CONFIG =================

# DB config: prefer environment variables (set by Flask from mongodb_config.properties),
# fall back to local hardcoded defaults for standalone use.
MONGO_URI     = os.environ.get("MONGO_URI",      "mongodb://localhost:27017/")
DB_NAME       = os.environ.get("DB_NAME",        "Gujarat_test_shajipur_new_test_19th")
LOCATION_NAME = os.environ.get("LOCATION_NAME", "")   # optional, set by Flask
COL_NAME      = "face_recognition_results"

# If your bucket is default fs.files → keep None
GRIDFS_BUCKET = "images"

THREADS = 8
IMG_MAX_W = 1080
IMG_MAX_H = 1080
JPEG_QUALITY =75

OUTPUT_FOLDER = "pdf_reports"

# Frame window rules
WINDOW_SEC = 10
MAX_FRAMES_PER_WINDOW = 3

# ================= DB =================

def get_db_connection():
    """Get database connection using current environment variables"""
    mongo_uri = os.environ.get("MONGO_URI", "mongodb://localhost:27017/")
    db_name = os.environ.get("DB_NAME", "Gujarat_test_shajipur_new_test_19th")
    
    client = pymongo.MongoClient(mongo_uri)
    db = client[db_name]
    col = db[COL_NAME]
    
    # GridFS bucket handling
    if GRIDFS_BUCKET:
        fs = GridFS(db, collection=GRIDFS_BUCKET)
    else:
        fs = GridFS(db)
    
    return client, db, col, fs

# Initialize with default connection
client, db, col, fs = get_db_connection()

# ================= TIME FORMAT =================

def ms_to_hms(ms):
    if ms is None:
        return "-"
    ms = int(ms)
    s, milli = divmod(ms, 1000)
    m, sec = divmod(s, 60)
    h, minute = divmod(m, 60)
    return f"{h:02d}:{minute:02d}:{sec:02d}.{milli:03d}"

# ================= IMAGE HELPERS =================

@lru_cache(maxsize=4096)
def fetch_gridfs_bytes_cached(fid):
    """Fetch image bytes from GridFS with caching"""
    try:
        if not fid:
            return None
        if not isinstance(fid, ObjectId):
            fid = ObjectId(fid)
        return fs.get(fid).read()
    except Exception as e:
        print(f"[WARN] Failed to fetch GridFS image {fid}: {e}")
        return None


def optimize_jpeg_bytes(img_bytes):
    try:
        arr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)

        if img is None:
            return img_bytes

        h, w = img.shape[:2]
        scale = min(IMG_MAX_W / w, IMG_MAX_H / h, 1.0)

        if scale < 1:
            img = cv2.resize(img, (int(w * scale), int(h * scale)))

        ok, buf = cv2.imencode(
            ".jpg",
            img,
            [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
        )

        return buf.tobytes() if ok else img_bytes

    except:
        return img_bytes

# ================= FRAME FILTER =================

def limit_frames_by_time(items):
    """
    Keep max N frames per time window.
    Uses timestamp_ms field (computed in aggregation pipeline).
    """

    items.sort(key=lambda x: x.get("timestamp_ms", 0))

    filtered = []
    window_start = None
    count = 0

    for it in items:

        ts = it.get("timestamp_ms")
        if ts is None or ts == 0:
            # Include items without timestamp at the end
            filtered.append(it)
            continue

        if window_start is None:
            window_start = ts
            count = 1
            filtered.append(it)
            continue

        diff_sec = (ts - window_start) / 1000

        if diff_sec <= WINDOW_SEC:

            if count < MAX_FRAMES_PER_WINDOW:
                filtered.append(it)
                count += 1

        else:
            window_start = ts
            count = 1
            filtered.append(it)

    return filtered

# ================= DATA =================

def build_report_data(batch_no):
    """Build report data from MongoDB - refreshes connection to use current env vars"""
    global client, db, col, fs
    
    # Refresh database connection to use current environment variables
    client, db, col, fs = get_db_connection()
    
    print(f"[DEBUG] Using database: {db.name}")
    print(f"[DEBUG] Collection: {COL_NAME}")

    # Updated query to include S (stream), FB (framecut face+bib), and M (manual)
    match = {
        "batch_no": int(batch_no),
        "output": {"$in": ["S", "FB", "M"]},  # Include all three output types
        "image": {"$exists": True, "$ne": None},
    }
    
    print(f"[DEBUG] Query: {match}")

    pipeline = [

        {"$match": match},

        {"$sort": {
            "bib_number": 1,  # Sort by BIB number
            "Lap": 1,         # Then by Lap
            "timestamp": 1    # Then by timestamp
        }},

        # Group by BIB and Lap to ensure at least 1 image per person per lap
        {"$group": {
            "_id": {
                "bib": {"$ifNull": ["$bib_number", "$final_verified_bib"]},
                "lap": {"$ifNull": ["$Lap", "Unknown"]}
            },
            "items": {"$push": {

                "pet_date": {"$ifNull": ["$pet_date", "-"]},

                "timestamp_ms": {"$ifNull": ["$timestamp", {"$ifNull": ["$ocr_timestamp_ms", 0]}]},

                "camera_id": {"$ifNull": ["$camera_id", "-"]},
                "Lap": {"$ifNull": ["$Lap", "-"]},
                "bib_number": {"$ifNull": ["$bib_number", {"$ifNull": ["$final_verified_bib", "-"]}]},
                "image": "$image",
                "output": {"$ifNull": ["$output", "N/A"]}

            }}
        }},

        # Flatten back to individual BIB entries with their laps
        {"$project": {
            "bib": "$_id.bib",
            "lap": "$_id.lap",
            "items": 1
        }},

        {"$sort": {"bib": 1, "lap": 1}},
    ]

    rows = list(col.aggregate(pipeline, allowDiskUse=True))
    
    print(f"[DEBUG] Found {len(rows)} BIB-Lap combinations")
    
    # Debug: Show sample of first result
    if rows:
        sample = rows[0]
        print(f"[DEBUG] Sample result - BIB: {sample.get('bib')}, Lap: {sample.get('lap')}, Items: {len(sample.get('items', []))}")
        if sample.get('items'):
            first_item = sample['items'][0]
            print(f"[DEBUG] Sample item keys: {list(first_item.keys())}")
            print(f"[DEBUG] Sample item - timestamp_ms: {first_item.get('timestamp_ms')}, image: {first_item.get('image')}, output: {first_item.get('output')}")
    
    # Flatten the structure for compatibility with existing code
    flattened_rows = []
    for r in rows:
        items_before = len(r["items"])
        limited_items = limit_frames_by_time(r["items"])
        items_after = len(limited_items)
        
        if items_before != items_after:
            print(f"[DEBUG] BIB {r['bib']} Lap {r['lap']}: {items_before} items -> {items_after} items after time filter")
        
        flattened_rows.append({
            "_id": r["bib"],
            "lap": r["lap"],
            "items": limited_items
        })

    return flattened_rows

# ================= PREFETCH =================

def fetch_and_optimize(image_id):
    """Worker function that fetches AND processes the image in parallel"""
    raw = fetch_gridfs_bytes_cached(image_id)
    if raw:
        return optimize_jpeg_bytes(raw)
    return None

def prefetch_and_optimize_images(data):

    futures = []
    total_items = 0

    with ThreadPoolExecutor(max_workers=THREADS) as ex:

        for block in data:
            for it in block["items"]:
                total_items += 1
                image_id = it.get("image")
                if not image_id:
                    print(f"[WARN] Item missing image ID: BIB={block.get('_id')}, Lap={block.get('lap')}")
                    it["img_pdf_bytes"] = None
                    continue
                    
                futures.append(
                    (it, image_id, ex.submit(
                        fetch_and_optimize,
                        image_id
                    ))
                )

        print(f"[DEBUG] Fetching and optimizing {len(futures)} images concurrently (total items: {total_items})...")
        
        success_count = 0
        fail_count = 0
        
        for it, image_id, fut in futures:
            processed_bytes = fut.result()
            if processed_bytes:
                it["img_pdf_bytes"] = processed_bytes
                success_count += 1
            else:
                it["img_pdf_bytes"] = None
                fail_count += 1
                if fail_count <= 5:  # Show first 5 failures
                    print(f"[WARN] Failed to fetch image: {image_id}")
        
        print(f"[DEBUG] Image fetch results: {success_count} success, {fail_count} failed")

    return data

# ================= PDF =================

def make_pdf(batch_no, save_path, location_name=""):
    """Generate PDF report - refreshes connection to use current env vars"""
    global client, db, col, fs
    
    # Refresh database connection to use current environment variables
    client, db, col, fs = get_db_connection()
    
    print(f"[INFO] PDF Generation - Using database: {db.name}")

    doc = SimpleDocTemplate(save_path, pagesize=A4, 
                           topMargin=0.5*inch, bottomMargin=0.5*inch,
                           leftMargin=0.5*inch, rightMargin=0.5*inch)
    styles = getSampleStyleSheet()

    title_text = "Batch Verification Report"
    if location_name:
        title_text = f"{location_name} — Batch {batch_no} Verification Report"
    elif batch_no:
        title_text = f"Batch {batch_no} Verification Report"

    story = [
        Paragraph(title_text, styles["Title"]),
        Spacer(1, 15)
    ]

    data = build_report_data(batch_no)
    data = prefetch_and_optimize_images(data)

    # Group data by BIB number (data is already grouped by BIB and Lap)
    # Reorganize to group all laps under each BIB
    bib_data = {}
    for block in data:
        bib = block['_id']
        lap = block.get('lap', 'Unknown')
        
        if bib not in bib_data:
            bib_data[bib] = {}
        
        bib_data[bib][lap] = block.get('items', [])
    
    # Dynamically find all laps that exist in the data
    all_laps = set()
    for laps in bib_data.values():
        all_laps.update(laps.keys())
        
    def lap_sort_key(lap_name):
        if str(lap_name).strip().lower() == "timestart":
            return -1
        try:
            # Handle standard "Lap_1" format
            parts = str(lap_name).split('_')
            return int(parts[-1])
        except:
            # Fallback if unknown lap format
            return 999
            
    lap_order = sorted(list(all_laps), key=lap_sort_key)
    
    # Image dimensions for 3-column grid
    IMG_W = 2.2 * inch
    IMG_H = 1.4 * inch
    
    # Process each BIB
    for bib_num in sorted(bib_data.keys()):
        # BIB Header - ensure bib_num is converted to string
        bib_str = str(bib_num) if bib_num is not None else "Unknown"
        story.append(
            Paragraph(f"<b>BIB: {bib_str}</b>", styles["Heading1"])
        )
        story.append(Spacer(1, 10))
        
        laps = bib_data[bib_num]
        
        # Process each lap in order
        for lap_name in lap_order:
            if lap_name not in laps or not laps[lap_name]:
                continue
            
            items = laps[lap_name]
            
            # Lap subheading
            story.append(
                Paragraph(f"<b>{lap_name}</b>", styles["Heading2"])
            )
            story.append(Spacer(1, 5))
            
            # Create 3-column grid for images
            image_rows = []
            current_row = []
            
            for it in items:
                img_bytes = it.get("img_pdf_bytes")
                
                if img_bytes:
                    # Create image cell with caption
                    try:
                        img = RLImage(
                            io.BytesIO(img_bytes),
                            width=IMG_W,
                            height=IMG_H
                        )
                        
                        # Caption without "Output: S" - ensure all values are strings
                        pet_date = str(it.get('pet_date', '-'))
                        camera_id = str(it.get('camera_id', '-'))
                        timestamp_str = ms_to_hms(it.get('timestamp_ms', 0))
                        
                        caption = (
                            f"<font size=7>"
                            f"Date: {pet_date}<br/>"
                            f"Camera: {camera_id}<br/>"
                            f"Time: {timestamp_str}"
                            f"</font>"
                        )
                        
                        cell = [
                            img,
                            Paragraph(caption, styles["Normal"])
                        ]
                        
                        current_row.append(cell)
                        
                        # When we have 3 images, add row and start new one
                        if len(current_row) == 3:
                            image_rows.append(current_row)
                            current_row = []
                    except Exception as e:
                        print(f"[WARN] Failed to add image to PDF: {e}")
                        continue
            
            # Add remaining images in last row
            if current_row:
                # Pad with empty cells if needed
                while len(current_row) < 3:
                    current_row.append([
                        Paragraph("", styles["Normal"]),
                        Paragraph("", styles["Normal"])
                    ])
                image_rows.append(current_row)
            
            # Create table if we have images
            if image_rows:
                table = Table(
                    image_rows,
                    colWidths=[doc.width / 3] * 3
                )
                
                table.setStyle(TableStyle([
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("BOX", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]))
                
                story.append(table)
                story.append(Spacer(1, 10))
            else:
                story.append(Paragraph("No images available", styles["Normal"]))
                story.append(Spacer(1, 10))
        
        # Add page break after each BIB
        story.append(PageBreak())

    doc.build(story)


# ================= CSV DATA =================

# Laps in order (Timestart + Lap_1 to Lap_10)
LAP_ORDER = ["Timestart", "Lap_1", "Lap_2", "Lap_3", "Lap_4", "Lap_5",
             "Lap_6", "Lap_7", "Lap_8", "Lap_9", "Lap_10"]

def ms_to_hms_csv(ms):
    """
    Convert milliseconds to a HH:MM:SS string for CSV.
    Prefixed with a tab so Excel treats the cell as plain text.
    """
    if ms is None:
        return ""
    ms = int(ms)
    s, _ = divmod(ms, 1000)
    m, sec = divmod(s, 60)
    h, minute = divmod(m, 60)
    hms = f"{h:02d}:{minute:02d}:{sec:02d}"
    return "\t" + hms

def ms_to_duration(start_ms, end_ms):
    """
    Compute net duration between two millisecond timestamps.
    Returns a tab-prefixed HH:MM:SS string.
    """
    if start_ms is None or end_ms is None:
        return ""
    diff = max(0, int(end_ms) - int(start_ms))
    s, _ = divmod(diff, 1000)
    m, sec = divmod(s, 60)
    h, minute = divmod(m, 60)
    return f"\t{h:02d}:{minute:02d}:{sec:02d}"

def build_csv_data(batch_no):
    """
    Query MongoDB and return (records, active_laps) for CSV generation.
    """
    global client, db, col, fs
    # Refresh connection to pick up any env-var changes set by Flask
    client, db, col, fs = get_db_connection()

    print(f"[CSV] Using database: {db.name}")

    match = {
        "batch_no": int(batch_no),
        "output": {"$in": ["S", "FB", "M"]},
    }

    pipeline = [
        {"$match": match},
        {"$group": {
            "_id": {
                "bib": {"$ifNull": ["$bib_number", "$final_verified_bib"]},
                "lap": {"$ifNull": ["$Lap", "Unknown"]},
            },
            "min_timestamp_ms": {"$min": {"$ifNull": ["$timestamp", {"$ifNull": ["$ocr_timestamp_ms", None]}]}},
            "rollno": {"$first": {"$ifNull": ["$rollno", None]}},
        }},
        {"$sort": {"_id.bib": 1, "_id.lap": 1}},
    ]

    rows = list(col.aggregate(pipeline, allowDiskUse=True))
    
    bib_map = {}
    for row in rows:
        bib = row["_id"]["bib"]
        lap = row["_id"]["lap"]
        ts  = row.get("min_timestamp_ms")
        rno = row.get("rollno")

        if bib not in bib_map:
            bib_map[bib] = {"rollno": rno, "laps_ms": {}}
        else:
            if bib_map[bib]["rollno"] is None and rno is not None:
                bib_map[bib]["rollno"] = rno

        if lap in LAP_ORDER:
            bib_map[bib]["laps_ms"][lap] = ts

    # Discover which lap columns actually have data
    active_laps = [
        lap for lap in LAP_ORDER
        if any(bib_map[bib]["laps_ms"].get(lap) is not None for bib in bib_map)
    ]

    records = []
    for sno, bib in enumerate(sorted(bib_map.keys()), start=1):
        info    = bib_map[bib]
        laps_ms = info["laps_ms"]

        lap_count = sum(1 for lap in LAP_ORDER if laps_ms.get(lap) is not None)
        
        finish_ms = None
        for lap in reversed(LAP_ORDER[1:]):
            if laps_ms.get(lap) is not None:
                finish_ms = laps_ms[lap]
                break

        start_ms = laps_ms.get("Timestart")

        rec = {
            "SNO": sno,
            "Roll Number": info["rollno"] if info["rollno"] is not None else "",
            "BIB Number": bib if bib is not None else "",
        }

        for lap in active_laps:
            rec[lap] = ms_to_hms_csv(laps_ms.get(lap))

        rec["Finish Time"] = ms_to_hms_csv(finish_ms)
        rec["Net Time"]    = ms_to_duration(start_ms, finish_ms)
        rec["Lap Count"]   = lap_count

        records.append(rec)

    return records, active_laps

def make_csv(batch_no, save_path, location_name="", date=""):
    """Generate CSV report and write to save_path."""
    records, active_laps = build_csv_data(batch_no)

    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)

    fieldnames = (
        ["SNO", "Roll Number", "BIB Number"]
        + active_laps
        + ["Finish Time", "Net Time", "Lap Count"]
    )

    if location_name and date:
        title = f"{location_name} — Batch {batch_no} Verification Report — {date}"
    elif location_name:
        title = f"{location_name} — Batch {batch_no} Verification Report"
    elif date:
        title = f"Batch {batch_no} Verification Report — {date}"
    else:
        title = f"Batch {batch_no} Verification Report"

    with open(save_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([title])
        writer.writerow([])
        writer.writerow(fieldnames)

        dict_writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            extrasaction="ignore",
            quoting=csv.QUOTE_ALL,
        )
        dict_writer.writerows(records)

    return len(records)

# ================= PDF Generator =================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Generate batch PDF from MongoDB")
    parser.add_argument("--batch_no",      default=None, help="Batch number to generate PDF for")
    parser.add_argument("--location_name", default=None, help="Location name to include in filename and title")
    args = parser.parse_args()

    if args.batch_no:
        batch_no = args.batch_no.strip()
    else:
        batch_no = input("Enter Batch No: ").strip()

    # Location name: CLI arg > env var > empty
    loc_name = (args.location_name or LOCATION_NAME or "").strip()

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    # Build filename:  LocationName_batch_N_report.pdf  (or batch_N_report.pdf)
    if loc_name:
        # Sanitize for filesystem: replace spaces with underscores, remove special chars
        loc_safe = "".join(c if c.isalnum() or c in "_-" else "_" for c in loc_name)
        filename = f"{loc_safe}_batch_{batch_no}_report.pdf"
    else:
        filename = f"batch_{batch_no}_report.pdf"

    save_path = os.path.join(OUTPUT_FOLDER, filename)

    print(f"Generating PDF  →  Location: {loc_name or '(none)'}  |  Batch: {batch_no}  |  DB: {DB_NAME}")
    print(f"Output file: {save_path}")

    make_pdf(batch_no, save_path, location_name=loc_name)

    print(f"Saved \u2192 {save_path}")
