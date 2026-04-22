import pymysql
import pymongo
import os
from datetime import datetime
from gridfs import GridFS

# ------------------ Config ------------------
keys = {}
separator = "="

config_file = "mongodb_config.properties"
if os.path.exists("region_config.json"):
    import json
    with open("region_config.json", 'r') as f:
        region_config = json.load(f)
        if region_config.get("mumbai_mode", False):
            config_file = "mongodb_config_maha.properties"

if os.path.exists(config_file):
    with open(config_file, encoding='utf-8', errors='ignore') as f:
        for line in f:
            if separator in line and not line.strip().startswith("#"):
                name, value = line.split(separator, 1)
                keys[name.strip()] = value.strip()

PET_LOCATION_ID = os.getenv('PET_LOCATION_ID')
PET_DATE        = os.getenv('PET_DATE')

# ------------------ Helpers ------------------
def normalise_batch(val):
    """Convert any batch_no (int/float/str) to plain integer string e.g. '1'"""
    try:
        return str(int(float(str(val))))
    except (ValueError, TypeError):
        return str(val).strip()

def log(msg):
    print(msg)
    try:
        with open('statistics_debug.log', 'a', encoding='utf-8') as f:
            f.write(msg + '\n')
    except Exception:
        pass

def format_time_hhmmss(val):
    """Format time value to HH:MM:SS — handles timedelta, datetime, time, and HHMMSS integers."""
    if val is None:
        return '-'

    from datetime import timedelta, datetime as _datetime, time as _time

    # ── timedelta (pymysql TIME column) ──────────────────────────────────────
    if isinstance(val, timedelta):
        total_seconds = int(val.total_seconds())
        h, rem = divmod(total_seconds, 3600)
        m, s   = divmod(rem, 60)
        return f'{h:02}:{m:02}:{s:02}'

    # ── datetime.datetime (pymysql DATETIME column) ──────────────────────────
    if isinstance(val, _datetime):
        return val.strftime('%H:%M:%S')

    # ── datetime.time ────────────────────────────────────────────────────────
    if isinstance(val, _time):
        return val.strftime('%H:%M:%S')

    # ── numeric / string — milliseconds OR HHMMSS integer ───────────────────
    #
    # Detection heuristic (mutually exclusive ranges):
    #   val ≤ 235959            → HHMMSS integer  (e.g. 83500    → 08:35:00)
    #   235959 < val ≤ 86400000 → ms since midnight (e.g. 21825000 → 06:03:45)
    #   val > 86400000          → unknown, return raw string
    try:
        ival = int(float(str(val)))

        if ival > 86400000:
            return str(val)

        elif ival > 235959:
            # Milliseconds since midnight
            total_seconds = ival // 1000

        else:
            # HHMMSS integer — zero-pad to handle leading zeros
            val_str = str(ival).zfill(6)
            h = int(val_str[0:2])
            m = int(val_str[2:4])
            s = int(val_str[4:6])
            if h < 24 and m < 60 and s < 60:
                total_seconds = h * 3600 + m * 60 + s
            else:
                return str(val)

        hh, rem = divmod(total_seconds, 3600)
        mm, ss  = divmod(rem, 60)
        return f'{hh:02}:{mm:02}:{ss:02}'

    except (ValueError, TypeError):
        pass

    # ── Fallback ─────────────────────────────────────────────────────────────
    return str(val)

# ------------------ MySQL Connection ------------------
def get_mysql_connection():
    try:
        conn = pymysql.connect(
            host=keys.get('mysql_host'),
            port=int(keys.get('mysql_port', 3306)),
            user=keys.get('mysql_user'),
            password=keys.get('mysql_password', ''),
            database=keys.get('mysql_db')
        )
        return conn
    except Exception as e:
        log(f"[FAIL] MySQL connection failed: {e}")
        return None

# ------------------ MongoDB Connection ------------------
def get_mongodb_client():
    try:
        client = pymongo.MongoClient(keys.get('mongo_uri', 'mongodb://localhost:27017'))
        return client
    except Exception as e:
        log(f"[FAIL] MongoDB connection failed: {e}")
        return None

# ------------------ Statistics Fetch ------------------
def fetch_statistics(location, date, collection_override=None):
    """
    date: YYYY-MM-DD (HTML input)
    MongoDB confirmed: pet_date stored as DD-MM-YYYY (debug log shows 10758 docs with '13-04-2026')
                       batch_no as int, Lap as "Lap_1" etc, output as "S"/"M"/"FB"
    """
    log(f"\n[DEBUG] fetch_statistics: location={location}, date={date}")

    # HTML date picker sends DD-MM-YYYY format
    # Convert to both formats for MongoDB query (mixed formats in DB)
    try:
        # Try parsing as DD-MM-YYYY (HTML format)
        date_obj = datetime.strptime(date, '%d-%m-%Y')
        date_mysql = date  # DD-MM-YYYY for MySQL
        date_mongo_ddmm = date  # DD-MM-YYYY for FB records
        date_mongo_yyyymmdd = date_obj.strftime('%Y-%m-%d')  # YYYY-MM-DD for S records
    except ValueError:
        try:
            # Try parsing as YYYY-MM-DD
            date_obj = datetime.strptime(date, '%Y-%m-%d')
            date_mysql = date_obj.strftime('%d-%m-%Y')  # Convert to DD-MM-YYYY for MySQL
            date_mongo_ddmm = date_mysql  # DD-MM-YYYY for FB records
            date_mongo_yyyymmdd = date  # YYYY-MM-DD for S records
        except ValueError:
            date_mysql = date
            date_mongo_ddmm = date
            date_mongo_yyyymmdd = date

    log(f"[DEBUG] date_mysql={date_mysql}  date_mongo_ddmm={date_mongo_ddmm}  date_mongo_yyyymmdd={date_mongo_yyyymmdd}")

    # ---- MySQL: get batch-wise registered counts and expected laps ----------
    conn = get_mysql_connection()
    if not conn:
        return None, None, None, "MySQL connection failed"

    try:
        cursor = conn.cursor(pymysql.cursors.DictCursor)
        cursor.execute("""
            SELECT
                r.PETLocation            AS location,
                r.runsession             AS batch_no,
                MIN(r.TimeStart)         AS start_time,
                MAX(r.TimeFinish)        AS end_time,
                COUNT(DISTINCT r.RollNo) AS batch_count,
                SUM(r.laps + 1)          AS post_process_laps
            FROM results r
            WHERE r.PETDate = %s AND r.PETLocation = %s
              AND r.runsession IS NOT NULL AND r.runsession != ''
            GROUP BY r.runsession, r.PETLocation
            ORDER BY r.runsession
        """, (date_mysql, location))
        mysql_rows = cursor.fetchall()

        log(f"[DEBUG] MySQL rows returned: {len(mysql_rows)}")
        for row in mysql_rows:
            log(f"[DEBUG]   Batch={row['batch_no']}  Count={row['batch_count']}  PostLaps={row['post_process_laps']}")

        cursor.execute("""
            SELECT COUNT(*) AS total FROM results
            WHERE PETDate=%s AND PETLocation=%s
              AND runsession IS NOT NULL AND runsession != ''
        """, (date_mysql, location))
        mysql_total = (cursor.fetchone() or {}).get('total', 0)

        cursor.close()
        conn.close()

    except Exception as e:
        import traceback; traceback.print_exc()
        if conn: conn.close()
        return None, None, None, f"MySQL error: {e}"

    # ---- MongoDB: get detected laps per batch --------------------------------
    mongo_client = None
    try:
        if collection_override is not None:
            collection   = collection_override
            db           = collection.database
            mongo_client = db.client
            fs           = GridFS(db, keys.get('gridfs_bucket', 'fs'))
            log(f"[DEBUG] Using override collection: {db.name}.{collection.name}")
        else:
            mongo_client = get_mongodb_client()
            if not mongo_client:
                return None, None, None, "MongoDB connection failed"
            db_name    = keys.get('mongo_database_name', keys.get('database_name', 'face_recognition'))
            db         = mongo_client[db_name]
            collection = db[keys.get('face_recognition_tablename', 'face_recognition_results')]
            fs         = GridFS(db, keys.get('gridfs_bucket', 'fs'))
            log(f"[DEBUG] Using default collection: {db_name}.{collection.name}")

        mongo_total_docs = collection.count_documents({})
        gridfs_count     = len(list(fs.list()))

        # Verify doc count for both date formats
        c_date_ddmm = collection.count_documents({"pet_date": date_mongo_ddmm})
        c_date_yyyymmdd = collection.count_documents({"pet_date": date_mongo_yyyymmdd})
        c_date_both = collection.count_documents({
            "$or": [
                {"pet_date": date_mongo_yyyymmdd},
                {"pet_date": date_mongo_ddmm}
            ]
        })
        log(f"[DEBUG] Docs for pet_date='{date_mongo_yyyymmdd}' (YYYY-MM-DD): {c_date_yyyymmdd}")
        log(f"[DEBUG] Docs for pet_date='{date_mongo_ddmm}' (DD-MM-YYYY): {c_date_ddmm}")
        log(f"[DEBUG] Docs for both formats: {c_date_both}")

        # ---- MongoDB has mixed date formats: YYYY-MM-DD (S records) and DD-MM-YYYY (FB records) --
        # Use $or to match both formats
        mongo_pipeline = [
            # 1. Filter by date (both formats) and non-null bib
            {
                "$match": {
                    "$or": [
                        {"pet_date": date_mongo_yyyymmdd},  # YYYY-MM-DD format (S records)
                        {"pet_date": date_mongo_ddmm}  # DD-MM-YYYY format (FB records)
                    ],
                    "bib_number": {"$ne": None}
                }
            },
            # 2. Normalise bib: "0200" -> 200
            {
                "$addFields": {
                    "normalized_bib": {"$toInt": "$bib_number"}
                }
            },
            # 3. Group by batch + bib, collect unique valid laps
            {
                "$group": {
                    "_id": {
                        "batch_no": "$batch_no",
                        "bib":      "$normalized_bib"
                    },
                    "detected_laps": {
                        "$addToSet": {
                            "$cond": [
                                {
                                    "$and": [
                                        {
                                            "$in": [
                                                "$Lap",
                                                ["Timestart","Lap_1","Lap_2","Lap_3",
                                                 "Lap_4","Lap_5","Lap_6","Lap_7","Lap_8"]
                                            ]
                                        },
                                        {
                                            "$or": [
                                                {"$eq": ["$output", "S"]},
                                                {"$eq": ["$output", "M"]},
                                                {"$eq": ["$output", "FB"]}
                                            ]
                                        }
                                    ]
                                },
                                "$Lap",
                                "$$REMOVE"
                            ]
                        }
                    }
                }
            },
            # 4. Keep only bibs with at least 1 valid lap
            {
                "$match": {
                    "$expr": {"$gt": [{"$size": "$detected_laps"}, 0]}
                }
            },
            # 5. Roll up totals per batch
            {
                "$group": {
                    "_id":                       "$_id.batch_no",
                    "total_detected_unique_bibs": {"$sum": 1},
                    "total_detected_laps":        {"$sum": {"$size": "$detected_laps"}}
                }
            },
            # 6. Project final fields
            {
                "$project": {
                    "_id":                        0,
                    "batch_no":                   "$_id",
                    "total_detected_unique_bibs": 1,
                    "total_detected_laps":        1
                }
            },
            # 7. Sort by batch
            {"$sort": {"batch_no": 1}}
        ]

        mongo_results = list(collection.aggregate(mongo_pipeline))

        log(f"[DEBUG] Mongo pipeline results: {len(mongo_results)}")
        for doc in mongo_results:
            log(f"[DEBUG]   batch_no={doc['batch_no']}  laps={doc['total_detected_laps']}  bibs={doc['total_detected_unique_bibs']}")

        # Build lookup dict: normalised batch key -> stats
        mongo_stats = {}
        for doc in mongo_results:
            key = normalise_batch(doc['batch_no'])
            mongo_stats[key] = doc

        log(f"[DEBUG] mongo_stats keys: {list(mongo_stats.keys())}")

        # ---- Secondary pipeline for raw S/FB/M counts per batch for detailed breakdown ----
        # Count unique laps by output type (similar to main pipeline but with output grouping)
        raw_counts_pipeline = [
            {
                "$match": {
                    "$or": [
                        {"pet_date": date_mongo_yyyymmdd},
                        {"pet_date": date_mongo_ddmm}
                    ],
                    "bib_number": {"$ne": None}
                }
            },
            {
                "$addFields": {
                    "normalized_bib": {"$toInt": "$bib_number"}
                }
            },
            {
                "$group": {
                    "_id": {
                        "batch_no": "$batch_no",
                        "bib": "$normalized_bib",
                        "output": "$output"
                    },
                    "detected_laps": {
                        "$addToSet": {
                            "$cond": [
                                {
                                    "$and": [
                                        {
                                            "$in": [
                                                "$Lap",
                                                ["Timestart","Lap_1","Lap_2","Lap_3",
                                                 "Lap_4","Lap_5","Lap_6","Lap_7","Lap_8"]
                                            ]
                                        },
                                        {
                                            "$or": [
                                                {"$eq": ["$output", "S"]},
                                                {"$eq": ["$output", "M"]},
                                                {"$eq": ["$output", "FB"]}
                                            ]
                                        }
                                    ]
                                },
                                "$Lap",
                                "$$REMOVE"
                            ]
                        }
                    }
                }
            },
            {
                "$match": {
                    "$expr": {"$gt": [{"$size": "$detected_laps"}, 0]}
                }
            },
            {
                "$group": {
                    "_id": {
                        "batch_no": "$_id.batch_no",
                        "output": "$_id.output"
                    },
                    "total_detected_laps": {"$sum": {"$size": "$detected_laps"}}
                }
            }
        ]
        raw_stats = {}
        for res in list(collection.aggregate(raw_counts_pipeline)):
            batch_number = res["_id"].get("batch_no")
            out_type = res["_id"].get("output")
            count = res.get("total_detected_laps", 0)

            key = normalise_batch(batch_number)
            if key not in raw_stats:
                raw_stats[key] = {"S": 0, "FB": 0, "M": 0}
            if out_type in ["S", "FB", "M"]:
                raw_stats[key][out_type] += count

        log(f"[DEBUG] raw_stats keys: {list(raw_stats.keys())}")
        for key, counts in raw_stats.items():
            log(f"[DEBUG]   batch={key}  S={counts['S']}  FB={counts['FB']}  M={counts['M']}")

        # ---- Merge MySQL rows with MongoDB stats ----------------------------
        merged_data         = []
        total_detected_laps = 0
        total_registered    = 0

        for row in mysql_rows:
            batch_key  = normalise_batch(row['batch_no'])
            mongo_stat = mongo_stats.get(batch_key, {
                'total_detected_laps': 0, 'total_detected_unique_bibs': 0
            })
            batch_raw_counts = raw_stats.get(batch_key, {"S": 0, "FB": 0, "M": 0})
            log(f"[DEBUG] Merge batch='{batch_key}' detected={mongo_stat['total_detected_laps']} S={batch_raw_counts['S']} FB={batch_raw_counts['FB']} M={batch_raw_counts['M']}")

            detected_laps     = mongo_stat['total_detected_laps']
            post_process_laps = row['post_process_laps'] or 0
            percentage        = round((detected_laps / post_process_laps) * 100, 1) \
                                if post_process_laps > 0 else 0

            merged_row = {
                'location':          row['location'],
                'batch_no':          row['batch_no'],
                'start_time':        format_time_hhmmss(row['start_time']),
                'end_time':          format_time_hhmmss(row['end_time']),
                'batch_count':       row['batch_count'],
                'post_process_laps': post_process_laps,
                'detected_laps':     detected_laps,
                'percentage':        percentage,
                'detected_fb':       batch_raw_counts['FB'],
                'detected_m':        batch_raw_counts['M'],
                'detected_s':        batch_raw_counts['S']
            }
            merged_data.append(merged_row)
            log(f"[DEBUG] Merged row: batch_no={merged_row['batch_no']} detected_fb={merged_row['detected_fb']} detected_m={merged_row['detected_m']} detected_s={merged_row['detected_s']}")
            
            total_detected_laps += detected_laps
            total_registered    += row['batch_count']

        total_post_laps = sum((r['post_process_laps'] or 0) for r in mysql_rows)
        overall_pct     = round((total_detected_laps / total_post_laps) * 100, 1) \
                          if total_post_laps > 0 else 0

        summary = {
            'total_batches':           len(mysql_rows),
            'total_registered':        total_registered,
            'total_post_process_laps': total_post_laps,
            'total_detected_laps':     total_detected_laps,
            'overall_percentage':      overall_pct,
            'location':                location,
            'date':                    date
        }
        db_stats = {
            'mongo_total_docs':    mongo_total_docs,
            'gridfs_count':        gridfs_count,
            'database_name':       db.name,
            'mysql_total_records': mysql_total
        }

        if collection_override is None and mongo_client:
            mongo_client.close()

        return merged_data, summary, db_stats, None

    except Exception as e:
        import traceback; traceback.print_exc()
        if collection_override is None and mongo_client:
            mongo_client.close()
        return None, None, None, f"MongoDB error: {e}"


# ------------------ Main ------------------
def main():
    if not PET_LOCATION_ID or not PET_DATE:
        print("ERROR: set PET_LOCATION_ID and PET_DATE env vars")
        import sys; sys.exit(1)

    print(f"\n{'='*60}\nSTATISTICS  location={PET_LOCATION_ID}  date={PET_DATE}\n{'='*60}")
    data, summary, db_stats, error = fetch_statistics(PET_LOCATION_ID, PET_DATE)
    if error:
        print(f"[FAIL] {error}"); return

    print(f"  Batches:       {summary['total_batches']}")
    print(f"  Registered:    {summary['total_registered']}")
    print(f"  Expected laps: {summary['total_post_process_laps']}")
    print(f"  Detected laps: {summary['total_detected_laps']}")
    print(f"  Coverage:      {summary['overall_percentage']}%")
    print(f"  DB:            {db_stats['database_name']}")
    print(f"  Mongo docs:    {db_stats['mongo_total_docs']}")

if __name__ == "__main__":
    main()