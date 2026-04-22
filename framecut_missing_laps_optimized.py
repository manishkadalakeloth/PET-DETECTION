"""
Framecut Extractor — Optimized v2.1
- Single batch selection (UI / args)
- Dynamic MongoDB DB name from app.py
- Extract only missing laps
- Median batch time correction
- Smart frame offsets [-3,-2,-1,0,+1,+2,+3]
- RTSP batching (requests within 10 sec)
- Multi-threaded (3 workers)
- Direct GridFS + optional local save
"""
import os
import cv2
import time
import pymysql
import pymongo
import atexit
import statistics
import json
from gridfs import GridFS
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
from time import perf_counter
import traceback
from config import Config

config = Config()

# HARD EXIT PAUSE (WINDOWS)
atexit.register(lambda: input("\nProcess finished. Press ENTER to exit..."))

# -----------------------
# CONFIG - OPTIMIZED
# -----------------------
MAX_WORKERS = 3  # Restored to 3 for better throughput
MAX_GAP_SEC = 7   # Increased gap slightly for grouping
PRE_ROLL_SEC = 5   # Increased for 7 frames (-3 to +3)
POST_ROLL_SEC = 5
EARLY_LIMIT_MS = 2000
REQUEST_SLEEP = 0.1
OFFSETS = [-4, -3, -2, -1, 0, 1, 2, 3, 4]  # Using 7 frames per lap for better coverage

LAPNAMES = [
    "Timestart","Lap_1","Lap_2","Lap_3","Lap_4","Lap_5","Lap_6","Lap_7",
    "Lap_8","Lap_9","Lap_10","Lap_11","Lap_12","Lap_13"
]

SQL_LAP_MAP = {f"{lap}":f"time{i}" if lap!="Timestart" else "timeStart" 
               for i,lap in enumerate(LAPNAMES, start=0)}

# -----------------------
# ARGS
# -----------------------
def parse_args():
    import argparse
    parser = argparse.ArgumentParser(description="Framecut Extractor v2.1")
    parser.add_argument("--venue", required=True)
    parser.add_argument("--date", required=True)
    parser.add_argument("--batch_no", required=True)
    parser.add_argument("--location_short", required=True)
    parser.add_argument("--rtsp", required=True)
    parser.add_argument("--db_name", required=True)
    parser.add_argument("--save_local", action="store_true")
    parser.add_argument(
        "--time_offset", type=float, default=None,
        help="Manual time correction in seconds (camera_time - mysql_time). "
             "Overrides the auto-calibration. Use when calibration gives wrong results."
    )
    return parser.parse_args()

args = parse_args()
PET_LOCATION_ID = args.venue
PET_LOCATION_SHORT = args.location_short
PET_DATE = args.date
RTSP_URL = args.rtsp
SAVE_LOCAL = args.save_local
BATCH_NO = int(args.batch_no)
DB_NAME = args.db_name
MANUAL_TIME_OFFSET = args.time_offset  # None = use auto-calibration
try:
    BASE_DATE = datetime.strptime(PET_DATE, "%Y-%m-%d")
except ValueError:
    BASE_DATE = datetime.strptime(PET_DATE, "%d-%m-%Y")

# LOCAL SAVE DIR
LOCAL_SAVE_DIR = None
if SAVE_LOCAL:
    dir_name = f"{PET_LOCATION_SHORT.replace(' ','_')}_{PET_DATE.replace('-','_')}"
    LOCAL_SAVE_DIR = os.path.join("framecut_output", dir_name)
    os.makedirs(LOCAL_SAVE_DIR, exist_ok=True)

# -----------------------
# TIME HELPER
# -----------------------
def ms_to_dt(ms):
    sec = int(ms)//1000
    return BASE_DATE.replace(hour=sec//3600, minute=(sec%3600)//60, second=sec%60)

# -----------------------
# LOAD LAP TIMES
# -----------------------
def load_laps():
    conn = pymysql.connect(
        host=config.mysql_host, port=3306,
        user=config.mysql_user, password=config.mysql_password,
        database=config.mysql_db, charset="utf8mb4"
    )
    cur = conn.cursor()
    
    formatted_date = BASE_DATE.strftime("%d-%m-%Y")
    
    q = """
        SELECT bib, RollNo, runsession,
               TimeStart, Time1, Time2, Time3, Time4,
               Time5, Time6, Time7, Time8,
               Time9, Time10, Time11, Time12, Time13
        FROM results
        WHERE DATE_FORMAT(STR_TO_DATE(PETDate, '%%d-%%m-%%Y'), '%%d-%%m-%%Y') = %s 
          AND PETLocation = %s 
          AND runsession = %s
    """
    cur.execute(q, [formatted_date, PET_LOCATION_ID, BATCH_NO])
    rows = cur.fetchall()
    cur.close()
    conn.close()
    result = []
    for row in rows:
        result.append({k: row[i+3] if i+3<len(row) else None for i,k in enumerate(SQL_LAP_MAP.values())})
        try:
            clean_bib = str(int(float(str(row[0])))).zfill(4) if row[0] is not None else ""
        except ValueError:
            clean_bib = str(row[0]) if row[0] is not None else ""
            
        result[-1].update({'bib': clean_bib, 'roll_no': row[1], 'batch': row[2]})
    return result

# -----------------------
# LOAD EXISTING MONGO - OPTIMIZED
# -----------------------
def load_existing_from_mongo(col):
    """Load existing records for this batch covering ALL output types:
       S = live stream detection
       F = framecut
       B = face-bib detection
       M = manual
    A lap is considered 'done' if ANY of these outputs already has a record.
    """
    existing = {}

    formatted_mongo_date = BASE_DATE.strftime("%Y-%m-%d")
    
    query = {
    "$and": [
        {"batch_no": BATCH_NO},
        {"batch_no": {"$type": "int"}},
        {"pet_date": {"$in": [PET_DATE, formatted_mongo_date]}},
        {"output": {"$in": ["S", "F", "FB", "M"]}},
        {"image": {"$exists": True, "$ne": None}}
        ]
    }

    print(f"🔍 Checking existing records (S/FB/M) for batch {BATCH_NO}...")

    pipeline = [
        {"$match": query},
        {"$group": {
            "_id": {
                "bib": "$bib_number",
                "lap": "$Lap"
            },
            "outputs": {"$addToSet": "$output"}
        }}
    ]

    for doc in col.aggregate(pipeline):
        raw_bib = doc["_id"]["bib"]
        try:
            bib = str(int(float(str(raw_bib)))).zfill(4) if raw_bib is not None else ""
        except ValueError:
            bib = str(raw_bib).zfill(4) if raw_bib is not None else ""
            
        lap = doc["_id"]["lap"]
        if bib and lap:
            existing.setdefault(bib, set()).add(lap)

    total_existing = sum(len(laps) for laps in existing.values())
    print(f"📋 Found {total_existing} existing lap records (across S/FB/M outputs)")

    return existing

# -----------------------
# FIND MISSING - OPTIMIZED
# -----------------------
def find_missing_records(mysql_rows, mongo_existing):
    """Find missing lap records that need framecut extraction"""
    missing_records = []
    total_missing = 0
    
    for r in mysql_rows:
        bib = str(r['bib']).zfill(4)
        done = mongo_existing.get(bib, set())
        
        for lap_name in LAPNAMES:
            sql_col = SQL_LAP_MAP.get(lap_name)
            lap_time = r.get(sql_col)
            
            if lap_time and lap_name not in done:
                missing_records.append({
                    'bib': bib,
                    'roll_no': r['roll_no'],
                    'batch': r['batch'],
                    'lap': lap_name,
                    'time_ms': lap_time
                })
                total_missing += 1
    
    print(f"📊 Found {total_missing} missing lap records for batch {BATCH_NO}")
    return missing_records, total_missing

# -----------------------
# CALIBRATION SHIFT
# -----------------------
def load_time_correction(col):
    """Compute median (camera_timestamp_ms - mysql_lap_ms) / 1000 in seconds.

    A positive result means the camera clock is AHEAD of MySQL.
    A negative result means the camera clock is BEHIND MySQL.
    """
    if MANUAL_TIME_OFFSET is not None:
        print(f"⏰ Using MANUAL time offset: {MANUAL_TIME_OFFSET:+.1f} seconds (auto-calibration skipped)")
        return MANUAL_TIME_OFFSET

    formatted_mongo_date = BASE_DATE.strftime("%Y-%m-%d")
    docs = list(col.find(
        {"batch_no": {"$in": [BATCH_NO]},
         "pet_date": {"$in": [PET_DATE, formatted_mongo_date]},
         "output": "S",
         "Lap": {"$in": list(SQL_LAP_MAP.keys())}},
        {"bib_number": 1, "timestamp": 1, "Lap": 1}).limit(CALIB_LIMIT))

    if not docs:
        print("⚠️  CALIBRATION: No 'S' output docs found for this batch — defaulting to 0.")
        print("   💡 If frames land at wrong time, pass --time_offset <seconds> manually.")
        return 0

    conn = pymysql.connect(
        host=config.mysql_host, port=3306,
        user=config.mysql_user, password=config.mysql_password,
        database=config.mysql_db, charset="utf8mb4"
    )
    cur = conn.cursor()
    deltas = []
    
    formatted_date = BASE_DATE.strftime("%d-%m-%Y")
    
    print(f"\n[CALIBRATION] Checking {len(docs)} docs for batch {BATCH_NO}:")
    for d in docs:
        sql_col = SQL_LAP_MAP.get(d["Lap"])
        if not sql_col:
            continue
        query = f"""
            SELECT {sql_col} 
            FROM results
            WHERE bib=%s 
              AND runsession=%s 
              AND DATE_FORMAT(STR_TO_DATE(PETDate, '%%d-%%m-%%Y'), '%%d-%%m-%%Y') = %s 
              AND PETLocation=%s
            LIMIT 1
        """
        cur.execute(query, (str(d["bib_number"]), BATCH_NO, formatted_date, PET_LOCATION_ID))
        row = cur.fetchone()
        if row and row[0]:
            diff = (d["timestamp"] - row[0]) / 1000
            flag = "✅" if abs(diff) <= MAX_SHIFT_SEC else "❌ (too large, ignored)"
            def _ms_to_hms(ms):
                s = int(ms) // 1000
                return f"{s//3600:02d}:{(s%3600)//60:02d}:{s%60:02d}"
            print(f"  BIB {d['bib_number']} {d['Lap']}: "
                  f"mongo={_ms_to_hms(d['timestamp'])} "
                  f"mysql={_ms_to_hms(row[0])} → Δ {diff:+.2f}s {flag}")
            if abs(diff) <= MAX_SHIFT_SEC:
                deltas.append(diff)
        else:
            print(f"  BIB {d['bib_number']} {d['Lap']}: no MySQL row found")
    cur.close()
    conn.close()

    if not deltas:
        print("⚠️  CALIBRATION: All deltas were out of range — defaulting to 0.")
        print("   💡 If frames land at wrong time, pass --time_offset <seconds> manually.")
        return 0

    shift = statistics.median(deltas)
    print(f"[CALIBRATION] MEDIAN SHIFT = {shift:+.2f} seconds\n")
    return shift

# -----------------------
# BUILD REQUESTS
# -----------------------
def build_requests(rows, existing, shift):
    reqs = []

    # Compute the earliest timeStart in this batch to use as a floor.
    # No target frame should ever be requested BEFORE the batch gun-time.
    all_start_ms = [
        r.get(SQL_LAP_MAP["Timestart"])
        for r in rows
        if r.get(SQL_LAP_MAP["Timestart"])
    ]
    if all_start_ms:
        earliest_start_ms = min(all_start_ms)
        batch_start_floor = ms_to_dt(earliest_start_ms) + timedelta(seconds=shift)
        print(f"🛡️  Batch start floor (earliest timeStart + shift): {batch_start_floor:%H:%M:%S}")
    else:
        batch_start_floor = None

    skipped_before_floor = 0

    for r in rows:
        bib = str(r['bib']).zfill(4)
        roll = r['roll_no']
        batch = int(r['batch'])
        done = existing.get(bib, set())
        for lap_name in LAPNAMES:
            sql_col = SQL_LAP_MAP.get(lap_name)
            ms = r.get(sql_col)
            if not ms or lap_name in done:
                continue
            base = ms_to_dt(ms)
            for off in OFFSETS:
                target_dt = base + timedelta(seconds=off)
                # Guard: never extract before the batch gun-time
                if batch_start_floor and target_dt < batch_start_floor:
                    skipped_before_floor += 1
                    continue
                reqs.append({
                    "bib": bib, "roll": roll, "batch": batch,
                    "lap": lap_name, "variant": f"{lap_name}_{off:+d}s",
                    "dt": target_dt, "ms": ms
                })

    if skipped_before_floor:
        print(f"⚠️  Skipped {skipped_before_floor} requests that fell before batch start floor")

    return sorted(reqs, key=lambda x: x["dt"])

# -----------------------
# GROUP BATCHES
# -----------------------
def group_batches(reqs):
    groups, cur = [], []
    for r in reqs:
        if not cur or (r["dt"] - cur[-1]["dt"]).total_seconds()<=MAX_GAP_SEC:
            cur.append(r)
        else:
            groups.append(cur)
            cur=[r]
    if cur: groups.append(cur)
    return groups

# -----------------------
# EXTRACT FRAMES
# -----------------------
def update_stats_file(col, total_missing_count):
    """Update statistics file for web UI - OPTIMIZED"""
    try:
        formatted_mongo_date = BASE_DATE.strftime("%Y-%m-%d")
        
        # Count framecut records (output="F") for this batch
        framecut_count = col.count_documents({
            "batch_no": {"$in": [BATCH_NO]},
            "pet_date": {"$in": [PET_DATE, formatted_mongo_date]},
            "output": "F"
        })
        
        remaining = max(0, total_missing_count - framecut_count)
        
        stats = {
            "running": True,
            "frames_processed": framecut_count,
            "total_missing": total_missing_count,
            "remaining": remaining,
            "current_batch": str(BATCH_NO),
            "status": f"Extracting frames... ({framecut_count}/{total_missing_count})",
            "progress_percent": round((framecut_count / total_missing_count * 100), 1) if total_missing_count > 0 else 100,
            "last_update": time.time()
        }
        
        with open("framecut_stats.json", "w") as f:
            json.dump(stats, f)
    except Exception as e:
        print(f"⚠️ Stats update failed: {e}")

def extract_group(group, fs, col, total_missing_count, session_counter):
    """
    Extract frames for a group of sorted requests.
    Returns the number of frames actually inserted in this call.
    """
    inserts = []
    start = group[0]["dt"] - timedelta(seconds=PRE_ROLL_SEC)
    end = group[-1]["dt"] + timedelta(seconds=POST_ROLL_SEC)
    sep = "&" if "?" in RTSP_URL else "?"
    rtsp = f"{RTSP_URL}{sep}playBackMode=1&beginTime={start:%Y%m%dT%H%M%S}&endTime={end:%Y%m%dT%H%M%S}"
    
    print(f"🎥 Extracting {len(group)} frames from {start:%H:%M:%S} to {end:%H:%M:%S}")
    
    cap = cv2.VideoCapture(rtsp, cv2.CAP_FFMPEG)
    if not cap.isOpened(): 
        print(f"❌ Failed to open RTSP stream")
        return 0
    
    # Set buffer size to reduce latency
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    
    targets = [int((r["dt"] - start).total_seconds() * 1000) for r in group]
    idx, prev_frame, prev_ms = 0, None, None
    frames_inserted = 0

    while idx < len(group):
        ok, frame = cap.read()
        if not ok:
            break

        cur_ms = cap.get(cv2.CAP_PROP_POS_MSEC)

        if prev_frame is not None:
            # Inner while: handle ALL targets that fall within this frame interval
            # [prev_ms, cur_ms]. This fixes the "early=-Xms" skip problem when
            # multiple bibs share the same gun-time (Timestart) — their targets
            # all cluster in the same ~33ms window and a single `if` missed them.
            while idx < len(group) and cur_ms >= targets[idx]:
                early = targets[idx] - prev_ms
                if 0 <= early <= EARLY_LIMIT_MS:
                    # Save prev_frame: the last frame BEFORE we crossed the target
                    ok2, buf = cv2.imencode(".jpg", prev_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    if ok2:
                        try:
                            img_id = fs.put(buf.tobytes(), contentType="image/jpeg")
                            if SAVE_LOCAL and LOCAL_SAVE_DIR:
                                fname = (f"frame_{group[idx]['bib']}_"
                                         f"{group[idx]['lap']}_{group[idx]['variant']}.jpg")
                                cv2.imwrite(os.path.join(LOCAL_SAVE_DIR, fname), prev_frame)

                            inserts.append({
                                "bib_number": group[idx]["bib"],
                                "Lap":        group[idx]["lap"],
                                "variant":    group[idx]["variant"],
                                "timestamp":  group[idx]["ms"],
                                "image":      img_id,
                                "output":     "F",
                                "rollno":     group[idx]["roll"],
                                "batch_no":   BATCH_NO,
                                "pet_date":   PET_DATE,
                                "pet_location_id": PET_LOCATION_ID,
                                "camera_id":  "framecut",
                                "extracted_at": datetime.now()
                            })
                            frames_inserted += 1

                        except Exception as e:
                            print(f"⚠️ Failed to save frame: {e}")
                else:
                    # early < 0  → prev_ms already past target (frame too late)
                    # early > EARLY_LIMIT_MS → too far before target (frame too early)
                    print(f"⚠️ Skipped {group[idx]['bib']} {group[idx]['lap']} "
                          f"(early={early:.0f}ms)")
                idx += 1   # advance inside inner while

        prev_frame, prev_ms = frame, cur_ms
    
    cap.release()
    
    if inserts:
        try:
            col.insert_many(inserts)
            storage_msg = "GridFS + Disk" if SAVE_LOCAL else "GridFS"
            print(f"✅ Saved {len(inserts)} frames to {storage_msg}")
            
            # Update stats after every group
            with session_counter["lock"]:
                session_counter["count"] += frames_inserted
            update_stats_file(col, total_missing_count)
                
        except Exception as e:
            print(f"❌ Failed to insert frames: {e}")
    
    time.sleep(REQUEST_SLEEP)
    return frames_inserted

# -----------------------
# MAIN
# -----------------------
def main():
    import threading

    print(f"🚀 Starting Framecut Extraction for Batch {BATCH_NO}")
    print(f"📍 Location: {PET_LOCATION_SHORT} ({PET_LOCATION_ID})")
    print(f"📅 Date: {PET_DATE}")
    print(f"🎥 RTSP: {RTSP_URL[:50]}...")
    
    client = pymongo.MongoClient(config.mongo_uri)
    db = client[DB_NAME]
    col = db[config.face_recognition_tablename]
    fs = GridFS(db, "images")

    existing = load_existing_from_mongo(col)
    rows = load_laps()
    missing_records, total_missing = find_missing_records(rows, existing)
    
    if total_missing == 0:
        print("🎉 All laps already exist. Nothing to extract.")
        client.close()
        return

    print(f"📊 Need to extract {total_missing} missing lap records")

    # Initialize stats file
    try:
        stats = {
            "running": True,
            "frames_processed": 0,
            "total_missing": total_missing,
            "remaining": total_missing,
            "current_batch": str(BATCH_NO),
            "status": "Starting framecut extraction...",
            "progress_percent": 0,
            "last_update": time.time()
        }
        with open("framecut_stats.json", "w") as f:
            json.dump(stats, f)
    except Exception as e:
        print(f"⚠️ Initial stats write failed: {e}")

    shift = 0
    print(f"⏰ Time correction: {shift:.1f} seconds")
    
    reqs = build_requests(rows, existing, shift)
    if not reqs:
        print("✅ No frame extraction needed.")
        client.close()
        return

    groups = group_batches(reqs)
    print(f"📦 Created {len(groups)} RTSP request groups")

    # FIX 3: Track only THIS session's inserts (not all DB records)
    session_counter = {"count": 0, "lock": threading.Lock()}
    
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = [ex.submit(extract_group, g, fs, col, total_missing, session_counter) for g in groups]
        completed = 0
        for f in as_completed(futures):
            try:
                result = f.result()
                completed += 1
                with session_counter["lock"]:
                    current_inserted = session_counter["count"]
                print(f"📈 Progress: {completed}/{len(groups)} groups completed | Session frames: {current_inserted}/{total_missing}")
            except Exception as e:
                print(f"❌ Worker error: {e}")

    elapsed = round(perf_counter() - start, 2)
    session_total = session_counter["count"]
    print(f"\n✅ FRAMECUT COMPLETED in {elapsed}s")
    print(f"📊 Requests: {len(reqs)} | Session inserted: {session_total} | Speed: {round(len(reqs)/elapsed, 1)} req/s")
    if SAVE_LOCAL:
        print(f"💾 Local frames saved to: {LOCAL_SAVE_DIR}")
    
    # Final stats update — use session count, NOT total DB count
    try:
        coverage = round(session_total / total_missing * 100, 1) if total_missing > 0 else 100
        final_stats = {
            "running": False,
            "frames_processed": session_total,
            "total_missing": total_missing,
            "remaining": max(0, total_missing - session_total),
            "current_batch": BATCH_NO,
            "status": "Framecut extraction complete!",
            "progress_percent": coverage,
            "last_update": time.time()
        }
        
        with open("framecut_stats.json", "w") as f:
            json.dump(final_stats, f)
            
        print(f"📋 Final: {session_total}/{total_missing} lap records covered ({coverage}%)")
        
    except Exception as e:
        print(f"⚠️ Final stats update failed: {e}")
    
    client.close()

if __name__=="__main__":
    try:
        main()
    except Exception:
        print("\n❌ FATAL ERROR ❌")
        traceback.print_exc()