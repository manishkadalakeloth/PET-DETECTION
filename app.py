import sys
import subprocess
import pymysql
from flask import Flask, render_template, request, jsonify, send_file
import os
from datetime import datetime
import json  # For writing batch config
from pymongo import MongoClient
from gridfs import GridFS
from bson import ObjectId
from urllib.parse import unquote  # URL decode for RTSP URLs

import pandas as pd
# Import config and db_manager
from config import config
from db_manager import db_manager
from output_f import output_f_bp

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

app = Flask(__name__)
app.config['TEMPLATES_AUTO_RELOAD'] = True
app.jinja_env.auto_reload = True
app.register_blueprint(output_f_bp)




# For backward compatibility, keep keys dict
keys = {}
config_file = "mongodb_config.properties"
if os.path.exists(config_file):
    with open(config_file, encoding="utf-8", errors="ignore") as f:
        for line in f:
            if "=" in line and not line.strip().startswith("#"):
                name, value = line.split("=", 1)
                keys[name.strip()] = value.strip()

# MongoDB connection (use db_manager)
mongo = db_manager.mongo_client if db_manager.mongo_client else MongoClient(config.mongo_uri)

# Global variables for dynamic database access
current_mdb = None
current_face_col = None
current_fs = None

def normalise_batch(val):
    """Convert any batch_no (int/float/str) to plain integer string e.g. '1'"""
    try:
        if val is None: return "0"
        return str(int(float(str(val))))
    except (ValueError, TypeError):
        return str(val).strip()

def format_time_hhmmss(val):
    """Format time value to HH:MM:SS format with proper overflow handling"""
    if val is None or val == '-':
        return '-'
    
    total_seconds = 0
    if hasattr(val, 'seconds'): # timedelta from pymysql TIME column
        total_seconds = int(val.total_seconds())
    else:
        try:
            val_str = str(int(float(val)))
            if len(val_str) >= 6:
                h = int(val_str[0:2])
                m = int(val_str[2:4])
                s = int(val_str[4:6])
                total_seconds = h * 3600 + m * 60 + s
            elif len(val_str) == 4:
                m = int(val_str[0:2])
                s = int(val_str[2:4])
                total_seconds = m * 60 + s
            else:
                return str(val)
        except:
            return str(val)
    
    h, rem = divmod(total_seconds, 3600)
    m, s   = divmod(rem, 60)
    return f'{h:02d}:{m:02d}:{s:02d}'

def get_dynamic_database(location_id, date, location_name=None):
    """Create/get MongoDB database based on location and date"""
    return db_manager.get_dynamic_database(location_id, date, location_name)

def get_location_name_from_mysql(location_id):
    """Get location name - in new schema PETLocation IS the name directly"""
    # In new DB schema, location is already the name string (PETLocation), not an ID
    if location_id:
        return str(location_id).strip()
    return None

def get_database_for_location(location_id, date):
    """Get the correct MongoDB database for a location+date, even if MySQL is down.

    `date` may arrive as YYYY-MM-DD (HTML date-picker) or DD-MM-YYYY.
    We normalise both forms so the pet_date check works regardless of which
    format documents are stored in.
    """
    location_name = get_location_name_from_mysql(location_id)

    # Normalise date into both storage formats
    try:
        try:
            _d = datetime.strptime(date, '%Y-%m-%d')
        except ValueError:
            _d = datetime.strptime(date, '%d-%m-%Y')
        date_yyyymmdd = _d.strftime('%Y-%m-%d')   # e.g. "2026-04-16"
        date_ddmmyyyy = _d.strftime('%d-%m-%Y')   # e.g. "16-04-2026"
        date_str      = _d.strftime('%Y_%m_%d')   # DB suffix  "2026_04_16"
    except Exception:
        date_yyyymmdd = date
        date_ddmmyyyy = date
        date_str      = date.replace('-', '_')

    print(f"[INFO] Scanning databases for location={location_id}, "
          f"date_yyyymmdd={date_yyyymmdd}, date_ddmmyyyy={date_ddmmyyyy}")

    try:
        for db_name in db_manager.mongo_client.list_database_names():
            if db_name in ['admin', 'config', 'local', 'Users']:
                continue
            if not db_name.endswith(f"_{date_str}"):
                continue

            test_db  = db_manager.mongo_client[db_name]
            test_col = test_db[config.face_recognition_tablename]

            # Accept the DB if *either* date format is present in documents
            count = test_col.count_documents(
                {"pet_date": {"$in": [date_yyyymmdd, date_ddmmyyyy]}},
                limit=1
            )
            if count > 0:
                print(f"[INFO] Found database by scan: {db_name}")
                dynamic_fs = GridFS(test_db, config.gridfs_bucket)
                return test_db, test_col, dynamic_fs

            else:
                print(f"[DEBUG] DB {db_name} matched suffix but has 0 docs "
                      f"for pet_date in [{date_yyyymmdd}, {date_ddmmyyyy}] — skipping")

    except Exception as e:
        print(f"[ERROR] Database scan failed: {e}")

    # Fallback: use location name from MySQL
    if location_name:
        print(f"[WARN] Scan found no match, falling back to MySQL location name: {location_name}")
        return get_dynamic_database(location_id, date, location_name)

    print(f"[WARN] Could not find database, using default")
    return get_dynamic_database(location_id, date, None)

# Initialize with default database for backward compatibility
mdb = mongo[config.database_name] if mongo is not None else None
face_col = mdb[config.face_recognition_tablename] if mdb is not None else None
fs = GridFS(mdb, config.gridfs_bucket) if mdb is not None else None

def get_mysql_connection():
    """Create MySQL connection"""
    try:
        conn = pymysql.connect(
            host=keys.get("mysql_host", ""),
            user=keys.get("mysql_user", ""),
            passwd=keys.get("mysql_password", ""),
            port=3306,
            db=keys.get("mysql_db", "")
        )
        return conn
    except Exception as e:
        print(f"❌ MySQL connection failed: {e}")
        return None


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

def save_timestamp_config(use_ocr, start_time):
    """Save timestamp configuration to JSON file"""
    config_data = {
        "use_ocr_timestamp": use_ocr,
        "video_start_time": start_time,
        "description": "Timestamp Configuration - use_ocr_timestamp: true=OCR mode, false=Calculated mode"
    }
    with open(TIMESTAMP_CONFIG_FILE, 'w') as f:
        json.dump(config_data, f, indent=2)
    return config_data


# ==================== REGION CONFIGURATION (MUMBAI MODE) ====================
REGION_CONFIG_FILE = "region_config.json"

def load_region_config():
    """Load region configuration from JSON file"""
    if os.path.exists(REGION_CONFIG_FILE):
        with open(REGION_CONFIG_FILE, 'r') as f:
            return json.load(f)
    # Default config
    return {
        "mumbai_mode": False,
        "config_file": "mongodb_config.properties"
    }

def save_region_config(mumbai_mode):
    """Save region configuration to JSON file"""
    config_file = "mongodb_config_maha.properties" if mumbai_mode else "mongodb_config.properties"
    config_data = {
        "mumbai_mode": mumbai_mode,
        "config_file": config_file,
        "description": "Region Configuration - false=Rajasthan, true=Maharashtra"
    }
    with open(REGION_CONFIG_FILE, 'w') as f:
        json.dump(config_data, f, indent=2)
    
    # Reload the global config
    config.reload(config_file)
    
    # Reinitialize MySQL connection pool with new config
    db_manager.mysql_pool.reinitialize_pool()
    
    # Reinitialize MongoDB connections
    global mongo, mdb, face_col, fs
    mongo = db_manager.mongo_client if db_manager.mongo_client else MongoClient(config.mongo_uri)
    mdb = mongo[config.database_name] if mongo is not None else None
    face_col = mdb[config.face_recognition_tablename] if mdb is not None else None
    fs = GridFS(mdb, config.gridfs_bucket) if mdb is not None else None
    
    return config_data



def format_time(ms_value):
    """Convert ms to hh:mm:ss"""
    if ms_value is None:
        return None
    seconds = ms_value / 1000
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02}:{minutes:02}:{secs:02}"


def get_dropdown_data():
    """Get dropdowns for cameras"""
    conn = get_mysql_connection()
    if not conn:
        return {"venues": [], "dates": [], "runsessiones": [], "PETLocations": [], "locations": [], "batches": []}

    try:
        cursor = conn.cursor()

        # Venues
        cursor.execute("""
            SELECT DISTINCT PETLocation
            FROM results
            WHERE PETLocation IS NOT NULL AND TRIM(PETLocation) != ''
            ORDER BY PETLocation
        """)
        venues = [row[0] for row in cursor.fetchall()]

        # Dates
        cursor.execute("""
            SELECT DISTINCT PETDate
            FROM results
            WHERE PETDate IS NOT NULL 
              AND TRIM(PETDate) != ''
            ORDER BY STR_TO_DATE(PETDate, '%d-%m-%Y') DESC
        """)
        dates = [str(row[0]) for row in cursor.fetchall()]

        # runsessiones
        cursor.execute("""
            SELECT DISTINCT runsession
            FROM results
            WHERE runsession IS NOT NULL AND TRIM(runsession) != ''
            ORDER BY runsession
        """)
        runsessiones = [str(int(float(row[0]))) if row[0] is not None else str(row[0]) for row in cursor.fetchall()]

        # Pet Locations (for dashboard)
        cursor.execute("""
            SELECT DISTINCT PETLocation
            FROM results
            WHERE PETLocation IS NOT NULL 
              AND TRIM(PETLocation)!= ''
            ORDER BY PETLocation
        """)
        PETLocations = [row[0] for row in cursor.fetchall()]

        cursor.close()
        conn.close()

        # Build locations as (id, name) tuples — in new schema PETLocation IS the name
        locations = [(v, v) for v in venues]
        # Batches from runsession
        batches = runsessiones

        print(f"✅ Dropdowns loaded: {len(venues)} venues, {len(dates)} dates, {len(batches)} batches, {len(PETLocations)} pet locations")
        return {
            "venues": venues,
            "dates": dates,
            "runsessiones": runsessiones,
            "PETLocations": PETLocations,
            "locations": locations,
            "batches": batches
        }
    except Exception as e:
        print(f"❌ Dropdown query error: {e}")
        return {"venues": [], "dates": [], "runsessiones": [], "PETLocations": [], "locations": [], "batches": []}

@app.route('/api/get_filtered_batches')
def get_filtered_batches():
    """Get batches filtered by location and date from MySQL"""
    location = request.args.get('location')
    date = request.args.get('date')
    
    if not location or not date:
        return jsonify({"success": False, "message": "Location and Date required"}), 400
    
    # Handle HTML date (YYYY-MM-DD) vs DB date (DD-MM-YYYY)
    try:
        db_date = datetime.strptime(date, "%Y-%m-%d").strftime("%d-%m-%Y")
    except:
        db_date = date
        
    conn = get_mysql_connection()
    if not conn:
        return jsonify({"success": False, "message": "Database connection failed"}), 500
        
    try:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT DISTINCT runsession
            FROM results
            WHERE PETLocation = %s AND PETDate = %s
            AND runsession IS NOT NULL AND TRIM(runsession) != ''
            ORDER BY runsession
        """, (location, db_date))
        
        batches = [str(int(float(row[0]))) if row[0] is not None else str(row[0]) for row in cursor.fetchall()]
        cursor.close()
        conn.close()
        
        return jsonify({"success": True, "batches": batches})
    except Exception as e:
        print(f"❌ Filtered batches error: {e}")
        return jsonify({"success": False, "message": str(e)}), 500


def run_script_in_terminal(
        cam_id: str,
        rtsp_url: str,
        venue: str | None = None,
        date: str | None = None,
        batch_no: str | None = None,
        display: bool = False,
        gpu_id: int = 0
):
    script_path = "realtime_video_processor.py"

    cmd_args = [
        sys.executable,
        script_path,
        "--cam_id", cam_id,
        "--rtsp", rtsp_url
    ]

    if venue:
        cmd_args += ["--venue", str(venue).strip()]
    if date:
        cmd_args += ["--date", str(date).strip()]
    if batch_no:
        cmd_args += ["--batch_no", batch_no]
    if display:
        cmd_args.append("--display")

    cmd_args += ["--gpu_id", str(gpu_id)]

    try:
        if os.name == "nt":
            subprocess.Popen(
                cmd_args,
                creationflags=subprocess.CREATE_NEW_CONSOLE
            )
        else:
            subprocess.Popen(
                ["gnome-terminal", "--"] + cmd_args
            )

        print(f"✅ Started {cam_id} with args: {cmd_args}")
        return True

    except Exception as exc:
        print(f"❌ Failed to start {cam_id}: {exc}")
        return False




@app.route('/')
def index():
    dropdown_data = get_dropdown_data()
    return render_template('index.html', dropdown_data=dropdown_data)


# ==================== STATISTICS PAGE ====================

@app.route('/statistics_page')
def statistics_page():
    """Render the Statistics dashboard page"""
    dropdown_data = get_dropdown_data()
    return render_template('statistics.html', dropdown_data=dropdown_data)


# ==================== DETECTION GAPS PAGE ====================

@app.route('/detection_gaps')
def detection_gaps_page():
    """Face detection gap analysis — BIBs with zero face detections"""
    dropdown_data = get_dropdown_data()
    
    # Calculate a dynamic DB name based on the latest date
    current_db = config.database_name
    if dropdown_data.get('dates'):
        latest_date = dropdown_data['dates'][0]  # Sorted DESC by default
        try:
            # Normalize date for DB suffix (YYYY_MM_DD)
            try:
                _d = datetime.strptime(latest_date, '%d-%m-%Y')
            except ValueError:
                _d = datetime.strptime(latest_date, '%Y-%m-%d')
            date_suffix = _d.strftime('%Y_%m_%d')
            current_db = f"{config.database_name}_{date_suffix}"
        except Exception:
            pass

    return render_template(
        'detection_gaps.html',
        dropdown_data=dropdown_data,
        current_db=current_db
    )



@app.route('/api/detection_gaps_data', methods=['POST'])
def api_detection_gaps_data():
    """
    Per batch + petdate:
      1. MySQL   → all BIBs (by runsession + PETDate)
      2. MongoDB → per BIB, count unique Laps where detection_type='face'
      3. Show BIBs with face_laps <= 1
    """
    import pymongo as _pymongo

    try:
        body    = request.get_json(force=True)
        db_name = (body.get('db_name') or '').strip()
        batches = body.get('batches', [])
        petdate = (body.get('petdate') or '').strip()

        # Normalize petdate for Queries (both SQL and MongoDB)
        # We handle both YYYY-MM-DD (UI default) and DD-MM-YYYY (SQL default)
        date_variants = [petdate]
        sql_date = petdate
        try:
            parsed = datetime.strptime(petdate, "%Y-%m-%d")
            fmt2 = parsed.strftime("%d-%m-%Y")
            date_variants.append(fmt2)
            sql_date = fmt2
        except ValueError:
            try:
                parsed = datetime.strptime(petdate, "%d-%m-%Y")
                fmt2 = parsed.strftime("%Y-%m-%d")
                date_variants.append(fmt2)
                sql_date = petdate
            except ValueError:
                pass
        
        print(f"[FACE_CHECK] DB: {db_name}, Date Variants: {date_variants}, SQL Date: {sql_date}, Batches: {batches}")



        if not db_name:
            return jsonify({'success': False, 'error': 'db_name is required'})

        # ── MongoDB connection ────────────────────────────────────────
        try:
            _client = _pymongo.MongoClient(config.mongo_uri, serverSelectionTimeoutMS=5000)
            col = _client[db_name][config.face_recognition_tablename]
        except Exception as e:
            return jsonify({'success': False, 'error': f'MongoDB: {e}'})

        # ── MySQL connection ──────────────────────────────────────────
        try:
            conn = get_mysql_connection()
            if not conn:
                return jsonify({'success': False, 'error': 'MySQL connection failed'})
            cur = conn.cursor(pymysql.cursors.DictCursor)
        except Exception as e:
            return jsonify({'success': False, 'error': f'MySQL: {e}'})

        # ── Process each batch ────────────────────────────────────────
        batches_result = []
        all_gap_bibs = []
        total_all = 0
        total_ok  = 0

        for batch in batches:
            # 1. MySQL: all BIBs in this batch + petdate (Unique BIBs)
            try:
                sql = "SELECT bib, MAX(laps + 1) AS total_laps FROM results WHERE bib IS NOT NULL AND runsession = %s"
                params = [batch]
                if sql_date:
                    sql += " AND PETDate = %s"
                    params.append(sql_date)
                sql += " GROUP BY bib"
                cur.execute(sql, params)


                mysql_bibs = {}
                for row in cur.fetchall():
                    try:
                        bib = str(int(float(str(row['bib']).strip()))).zfill(4)
                    except:
                        bib = str(row['bib']).strip().zfill(4)
                    mysql_bibs[bib] = int(row['total_laps'] or 0)
            except Exception:
                mysql_bibs = {}

            if not mysql_bibs:
                continue

            # 2. MongoDB: per BIB, count total frames with face detection vs BIB-only detection
            # Robust logic: check both 'batch_no' and 'batch' fields, and filter by date variants
            try:
                int_batch = int(batch) if str(batch).isdigit() else batch
                pipeline = [
                    {'$match': {
                        'pet_date': {'$in': date_variants},
                        'output': {'$in': ['S', 'FB', 'M']}, # Include Manual (M) as valid detection
                        '$or': [
                            {'batch_no': {'$in': [batch, int_batch]}},
                            {'batch': {'$in': [batch, int_batch]}}
                        ]
                    }},
                    # Prioritize 'both' > 'face' > 'bib' for the representative image
                    {'$addFields': {
                        'rank': {
                            '$switch': {
                                'branches': [
                                    {'case': {'$eq': ['$detection_type', 'both']}, 'then': 1},
                                    {'case': {'$eq': ['$detection_type', 'face']}, 'then': 2},
                                    {'case': {'$eq': ['$detection_type', 'bib']}, 'then': 3}
                                ],
                                'default': 4
                            }
                        }
                    }},
                    {'$sort': {'rank': 1, 'timestamp': 1}},
                    {'$group': {
                        '_id': {'$ifNull': ['$bib_number', '$rollno']},
                        'face_count': {
                            '$sum': {
                                '$cond': [{'$in': ['$detection_type', ['face', 'both']]}, 1, 0]
                            }
                        },
                        'bib_only_count': {
                            '$sum': {
                                '$cond': [{'$eq': ['$detection_type', 'bib']}, 1, 0]
                            }
                        },
                        'sample_image': {'$first': '$image'},
                        'timestamp': {'$first': '$timestamp'},
                        'camera_id': {'$first': '$camera_id'}
                    }},
                ]

                face_docs = list(col.aggregate(pipeline))
                print(f"[FACE_CHECK] Batch {batch}: Found {len(face_docs)} BIBs in MongoDB")
            except Exception as e:
                print(f"[FACE_CHECK] MongoDB Error in Batch {batch}: {e}")
                face_docs = []


            # Build bib -> data map
            mongo_data_map = {}
            for doc in face_docs:
                raw = str(doc['_id'] or '')
                try:
                    bib = str(int(float(raw))).zfill(4)
                except:
                    bib = raw.strip().zfill(4)
                
                mongo_data_map[bib] = {
                    'face_count': doc.get('face_count', 0),
                    'bib_only_count': doc.get('bib_only_count', 0),
                    'sample_image': str(doc.get('sample_image', '')),
                    'timestamp': doc.get('timestamp'),
                    'camera_id': doc.get('camera_id')
                }

            # 3. Check each MySQL BIB — show if face_count <= 1
            missing = []
            for bib in sorted(mysql_bibs.keys(), key=lambda x: int(x) if x.isdigit() else 0):
                m_data = mongo_data_map.get(bib, {
                    'face_count': 0, 'bib_only_count': 0, 'sample_image': '', 
                    'timestamp': None, 'camera_id': ''
                })
                
                face_count = m_data['face_count']
                if face_count <= 1:
                    missing.append({
                        'bib':            bib,
                        'batch':          str(batch),
                        'total_laps':     mysql_bibs[bib],
                        'face_count':     face_count,
                        'bib_only_count': m_data['bib_only_count'],
                        'sample_image':   m_data['sample_image'],
                        'timestamp':      m_data['timestamp'],
                        'camera_id':      m_data['camera_id'],
                        'status':         'CRITICAL' if face_count == 0 and m_data['bib_only_count'] == 0 else 'WARNING'
                    })


            total_all += len(mysql_bibs)
            total_ok  += len(mysql_bibs) - len(missing)
            all_gap_bibs.extend(missing)

            batches_result.append({
                'batch':         str(batch),
                'total_members': len(mysql_bibs),
                'ok_count':      len(mysql_bibs) - len(missing),
                'gap_count':     len(missing),
            })

        cur.close()
        conn.close()

        return jsonify({
            'success':         True,
            'gap_bibs':        all_gap_bibs,
            'total_bibs':      total_all,
            'ok_bibs':         total_ok,
            'batches_summary': batches_result,
        })

    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)})





def format_time_hhmmss(val):
    """Format time value. Prioritizes millisecond-to-HMS conversion to match Analytics Card."""
    if val is None or val == '-':
        return '-'

    # If it's a timedelta (TIME column), return as-is (already HH:MM:SS string)
    if hasattr(val, 'seconds'):
        return str(val)

    # Handle numeric values as milliseconds since midnight (matching format_time)
    try:
        ms_value = float(val)
        if ms_value == 0: return "00:00:00"
        
        seconds = ms_value / 1000
        h, rem = divmod(int(seconds), 3600)
        m, s = divmod(rem, 60)
        return f'{h:02d}:{m:02d}:{s:02d}'
    except (ValueError, TypeError):
        return str(val)


@app.route('/api/get_statistics')
def get_statistics():
    """
    Return batch-wise lap detection statistics.
    Aligined with canonical dual-pipeline implementation for perfect de-duplication.
    """
    location = request.args.get('location', '').strip()
    date     = request.args.get('date', '').strip()
    laps_arg = request.args.get('laps', '8').strip()

    if not location or not date:
        return jsonify({'success': False, 'message': 'Location and Date are required'})

    try:
        num_laps = int(laps_arg)
    except ValueError:
        num_laps = 8
    lap_list = ['Timestart'] + [f'Lap_{i}' for i in range(1, num_laps + 1)]

    # Date format handling (mixed storage formats)
    try:
        date_obj = datetime.strptime(date, '%d-%m-%Y')
        date_mysql = date
        date_mongo_ddmm = date
        date_mongo_yyyymmdd = date_obj.strftime('%Y-%m-%d')
    except ValueError:
        try:
            date_obj = datetime.strptime(date, '%Y-%m-%d')
            date_mysql = date_obj.strftime('%d-%m-%Y')
            date_mongo_ddmm = date_mysql
            date_mongo_yyyymmdd = date
        except ValueError:
            date_mysql = date
            date_mongo_ddmm = date
            date_mongo_yyyymmdd = date

    # ── MySQL: get batch-wise registered counts and expected laps ──────────
    conn = get_mysql_connection()
    if not conn:
        return jsonify({'success': False, 'message': 'MySQL connection failed'})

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

        cursor.execute("""
            SELECT COUNT(*) AS total FROM results
            WHERE PETDate=%s AND PETLocation=%s
              AND runsession IS NOT NULL AND runsession != ''
        """, (date_mysql, location))
        mysql_total = (cursor.fetchone() or {}).get('total', 0)
        cursor.close()
    except Exception as e:
        if conn: conn.close()
        return jsonify({'success': False, 'message': f'MySQL error: {e}'})

    # ── MongoDB: Dual-Pipeline Aggregation ─────────────────────────────────
    working_db, working_face_col, working_fs = get_database_for_location(location, date)
    if working_face_col is None:
        return jsonify({'success': False, 'message': 'MongoDB collection not found'})

    try:
        mongo_total_docs = working_face_col.estimated_document_count()
        gridfs_count = working_db[config.gridfs_bucket + '.files'].estimated_document_count()

        # PIPELINE 1: Total unique BIBs and detected laps (matched de-duplication)
        mongo_pipeline = [
            {
                "$match": {
                    "$or": [
                        {"pet_date": date_mongo_yyyymmdd},
                        {"pet_date": date_mongo_ddmm}
                    ],
                    "bib_number": {"$ne": None}
                }
            },
            {"$addFields": {"normalized_bib": {"$toInt": "$bib_number"}}},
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
                                        {"$in": ["$Lap", lap_list]},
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
            {"$match": {"$expr": {"$gt": [{"$size": "$detected_laps"}, 0]}}},
            {
                "$group": {
                    "_id":                       "$_id.batch_no",
                    "total_detected_unique_bibs": {"$sum": 1},
                    "total_detected_laps":        {"$sum": {"$size": "$detected_laps"}}
                }
            }
        ]

        # PIPELINE 2: Detailed breakdown (FB/M/S) per batch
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
            {"$addFields": {"normalized_bib": {"$toInt": "$bib_number"}}},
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
                                        {"$in": ["$Lap", lap_list]},
                                        {
                                            "$or": [
                                                {"$eq": ["$output", "S"]},
                                                {"$eq": ["$output", "M"]},
                                                {"$eq": ["$output", "FB"]},
                                                {"$eq": ["$output", "F"]}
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
            {"$match": {"$expr": {"$gt": [{"$size": "$detected_laps"}, 0]}}},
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

        # Execute pipelines
        mongo_results = list(working_face_col.aggregate(mongo_pipeline))
        raw_results = list(working_face_col.aggregate(raw_counts_pipeline))

        # Build lookup dicts
        mongo_stats = {}
        for doc in mongo_results:
            key = normalise_batch(doc['_id'])
            mongo_stats[key] = doc

        raw_stats = {}
        for res in raw_results:
            batch_number = res["_id"].get("batch_no")
            out_type = str(res["_id"].get("output")).strip().upper()
            count = res.get("total_detected_laps", 0)
            key = normalise_batch(batch_number)
            if key not in raw_stats:
                raw_stats[key] = {"S": 0, "FB": 0, "M": 0}
            
            if out_type in ["S", "FB", "M"]:
                raw_stats[key][out_type] += count
            elif out_type == 'F':
                raw_stats[key]["FB"] += count

        # ── Merge Results ──────────────────────────────────────────────────────
        results = []
        total_detected_laps_sum = 0
        total_registered_sum    = 0

        for row in mysql_rows:
            batch_key  = normalise_batch(row['batch_no'])
            mongo_stat = mongo_stats.get(batch_key, {
                'total_detected_laps': 0, 'total_detected_unique_bibs': 0
            })
            batch_raw_counts = raw_stats.get(batch_key, {"S": 0, "FB": 0, "M": 0})

            det_laps     = mongo_stat['total_detected_laps']
            post_process = row['post_process_laps'] or 0
            percentage   = round((det_laps / post_process) * 100, 1) if post_process > 0 else 0

            results.append({
                'location':          str(row['location']),
                'batch_no':          int(float(str(row['batch_no']))),
                'start_time':        format_time_hhmmss(row['start_time']),
                'end_time':          format_time_hhmmss(row['end_time']),
                'batch_count':       row['batch_count'],
                'post_process_laps': post_process,
                'detected_laps':     det_laps,
                'percentage':        percentage,
                'detected_fb':       batch_raw_counts['FB'],
                'detected_m':        batch_raw_counts['M'],
                'detected_s':        batch_raw_counts['S'],
                'unique_bibs':       mongo_stat['total_detected_unique_bibs']
            })
            total_detected_laps_sum += det_laps
            total_registered_sum    += row['batch_count']

        total_post_laps_sum = sum((r['post_process_laps'] or 0) for r in results)
        overall_pct_val     = round((total_detected_laps_sum / total_post_laps_sum) * 100, 1) if total_post_laps_sum > 0 else 0

        return jsonify({
            'success': True,
            'data': results,
            'summary': {
                'total_batches':           len(results),
                'total_registered':        total_registered_sum,
                'total_post_process_laps': total_post_laps_sum,
                'total_detected_laps':     total_detected_laps_sum,
                'overall_percentage':      overall_pct_val,
                'location':                location,
                'date':                    date
            },
            'db_stats': {
                'mongo_total_docs':    mongo_total_docs,
                'gridfs_count':        gridfs_count,
                'database_name':       working_db.name,
                'mysql_total_records': mysql_total
            }
        })

    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({'success': False, 'message': f'Internal error: {e}'})




@app.route('/api/load_cams_links', methods=['GET'])
def load_cams_links():
    """Load camera RTSP links from Excel (with fallback to JSON)"""
    try:
        excel_file = os.path.join(os.path.dirname(__file__), 'camera_links.xlsx')
        json_file = os.path.join(os.path.dirname(__file__), 'camera_links.json')
        
        data = {}
        
        # 1. Try Loading from Excel
        if os.path.exists(excel_file):
            try:
                df = pd.read_excel(excel_file)
                # Expecting columns: "Camera Identifier", "RTSP Link"
                if not df.empty:
                    data = dict(zip(df["Camera Identifier"], df["RTSP Link"]))
                print(f"[INFO] Camera links loaded from Excel: {len(data)} records")
            except Exception as e:
                print(f"[WARN] Failed to read Excel, falling back to JSON: {e}")

        # 2. Migration/Fallback: If Excel failed/missing but JSON exists
        if not data and os.path.exists(json_file):
            try:
                with open(json_file, 'r') as f:
                    data = json.load(f)
                print(f"[INFO] Migrated camera links from JSON: {len(data)} records")
                # Optional: Auto-create Excel during first load
                _save_to_excel(data, excel_file)
            except Exception as e:
                print(f"[ERROR] JSON fallback failed: {e}")

        return jsonify({'success': True, 'data': data})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/save_cams_links', methods=['POST'])
def save_cams_links():
    """Save camera RTSP links to Excel"""
    try:
        new_data = request.json or {}
        excel_file = os.path.join(os.path.dirname(__file__), 'camera_links.xlsx')
        
        # Load existing first to merge (to prevent accidental overwrite of missing keys)
        current_data = {}
        if os.path.exists(excel_file):
            try:
                df = pd.read_excel(excel_file)
                if not df.empty:
                    current_data = dict(zip(df["Camera Identifier"], df["RTSP Link"]))
            except: pass
            
        current_data.update(new_data)
        
        # Save to Excel
        _save_to_excel(current_data, excel_file)
        
        return jsonify({'success': True, 'message': 'Camera links saved to Excel'})
    except Exception as e:
        print(f"[ERROR] Failed to save camera links: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

def _save_to_excel(data, filepath):
    """Helper to write dict to Excel"""
    # Create list of dicts for DataFrame
    rows = [{"Camera Identifier": k, "RTSP Link": v} for k, v in data.items()]
    df = pd.DataFrame(rows)
    df.to_excel(filepath, index=False)
    print(f"[INFO] Updated {filepath}")

@app.route('/api/get_cams_links', methods=['GET'])
def get_cams_links():
    """Proxy for load_cams_links for backward compatibility"""
    return load_cams_links()


@app.route('/start_streams', methods=['POST'])
def start_streams():
    """Launch Face + BIB Detector (simultaneous detection) - Main processing"""
    data = request.json or {}
    streams = data.get('streams', [])
    results = []

    for i, stream_cfg in enumerate(streams, 1):
        cam_id = f"cam{stream_cfg.get('id', i)}"  # Use channel ID from UI
        base_rtsp = stream_cfg.get('base_rtsp_url', '').strip()
        begin_time = stream_cfg.get('begin_time')
        end_time = stream_cfg.get('end_time')
        venue = stream_cfg.get('venue', '').strip()
        venue_name = stream_cfg.get('venue_name', '').strip()  # Get location name from UI
        date = stream_cfg.get('date', '').strip()
        batch_list = stream_cfg.get("batch_no", [])
        display = stream_cfg.get('display', False)
        gpu_id = stream_cfg.get('gpu_id', 0)

        if not (base_rtsp and begin_time and end_time):
            results.append({"cam_id": cam_id, "success": False, "message": "Missing required fields"})
            continue

        # Use venue_name from UI, fallback to venue (PETLocation is already the name)
        location_name = venue_name
        if not location_name and venue:
            location_name = venue  # In new schema, venue IS the location name (PETLocation)

        # Create/get dynamic database based on UI selections
        if venue and date:
            get_dynamic_database(venue, date, location_name)
            
            # Get region prefix for display
            region_config = load_region_config()
            region_prefix = "Maharashtra" if region_config.get("mumbai_mode", False) else "Rajasthan"
            
            print(f"[INFO] ✅ Dynamic Database: {region_prefix}_{location_name or venue}_{date.replace('-', '_')}")
            print(f"[INFO] Location: {location_name or venue}, Date: {date}")

        # Safe parsing of datetime-local input
        begin_str = datetime.strptime(begin_time[:16], "%Y-%m-%dT%H:%M").strftime("%Y%m%dT%H%M%S")
        end_str = datetime.strptime(end_time[:16], "%Y-%m-%dT%H:%M").strftime("%Y%m%dT%H%M%S")

        if "?" in base_rtsp:
            full_rtsp = f"{base_rtsp}&beginTime={begin_str}&endTime={end_str}"
        else:
            full_rtsp = f"{base_rtsp}?playBackMode=1&beginTime={begin_str}&endTime={end_str}"

        # Use combined face_bib_detector.py for single window with both detections
        combined_script = "face_bib_detector.py"
        
        # Check if combined script exists
        if not os.path.exists(combined_script):
            print(f"[ERROR] {combined_script} not found")
            results.append({"cam_id": cam_id, "success": False, "message": "Combined detector script not found"})
            continue
        
        python_exe = sys.executable
        launched_processes = []
        
        # Write RTSP URL to temp file to avoid cmd.exe escaping issues
        # (long RTSP URLs with &, =, ? get corrupted on Windows command line)
        rtsp_dir = os.path.join(os.path.dirname(__file__) or '.', 'launch_scripts')
        os.makedirs(rtsp_dir, exist_ok=True)
        rtsp_file = os.path.join(rtsp_dir, f"rtsp_{cam_id}.txt")
        
        with open(rtsp_file, 'w', encoding='utf-8') as rf:
            rf.write(full_rtsp)
        
        cmd = [
            python_exe,
            combined_script,
            "--cam_id", cam_id,
            "--rtsp_file", rtsp_file,
            "--gpu_id", str(gpu_id)
        ]
        
        if venue:
            cmd += ["--venue", venue]
        if location_name:
            cmd += ["--venue_name", location_name]
        if date:
            cmd += ["--date", date]
        if batch_list:
            cmd += ["--batch_no"] + [str(b) for b in batch_list]
        if display:
            cmd.append("--display")

        try:
            if os.name == "nt":
                process = subprocess.Popen(
                    cmd,
                    creationflags=subprocess.CREATE_NEW_CONSOLE
                )
            else:
                process = subprocess.Popen(
                    ["gnome-terminal", "--"] + cmd
                )

            print(f"✅ Started Combined Face+BIB Detector for {cam_id}: PID {process.pid}")
            launched_processes.append(("Face+BIB Detector", process.pid))
            success = True
        except Exception as exc:
            print(f"❌ Failed to start Combined Detector for {cam_id}: {exc}")
            success = False

        if success and batch_list:
            config_file = os.path.join("batch_configs", f"{cam_id}_batch.json")
            os.makedirs("batch_configs", exist_ok=True)
            with open(config_file, 'w') as f:
                json.dump({"batch_no": batch_list}, f)

        # Create result message
        if launched_processes:
            process_info = ", ".join([f"{name} (PID: {pid})" for name, pid in launched_processes])
            message = f"Started: {process_info}"
        else:
            message = "Failed to start any processes"
        
        # Get region prefix for database name
        region_config = load_region_config()
        region_prefix = "Maharashtra" if region_config.get("mumbai_mode", False) else "Rajasthan"

        results.append({
            "cam_id": cam_id,
            "success": success,
            "message": message,
            "batches": batch_list,
            "database": f"{region_prefix}_{location_name or venue}_{date.replace('-', '_')}" if venue and date else "default",
            "processes": launched_processes,
            "engines": [name for name, _ in launched_processes] if launched_processes else []
        })

    return jsonify({"results": results})


@app.route('/update_batch', methods=['POST'])
def update_batch():
    data = request.json or {}
    cam_id = data.get('cam_id')
    batch_list = data.get('batch_no', [])

    if not cam_id:
        return jsonify({"success": False, "message": "Missing cam_id"})

    try:
        config_file = os.path.join("batch_configs", f"{cam_id}_batch.json")
        with open(config_file, 'w') as f:
            json.dump({"batch_no": batch_list}, f)
        print(f"✅ Updated batch for {cam_id}: {batch_list}")
        return jsonify({"success": True, "message": f"Batch updated for {cam_id}"})
    except Exception as e:
        print(f"❌ Failed to update batch for {cam_id}: {e}")
        return jsonify({"success": False, "message": "Update failed"})


@app.route("/fetch_sql_data/")
def fetch_sql_data():
    date = request.args.get("date")
    location = request.args.get("location")
    if not date or not location:
        return jsonify({"data": []})

    # Convert HTML date (YYYY-MM-DD) to DB format (DD-MM-YYYY)
    try:
        date = datetime.strptime(date, "%Y-%m-%d").strftime("%d-%m-%Y")
    except ValueError:
        pass  # Already in DD-MM-YYYY or other format, use as-is

    conn = get_mysql_connection()
    if not conn:
        return jsonify({"data": []})

    try:
        cursor = conn.cursor(pymysql.cursors.DictCursor)

        query = """
             SELECT
                r.runsession AS Batch_No,
                COALESCE(GROUP_CONCAT(DISTINCT r.gender), 'N') AS Gender,
                MIN(r.TimeStart) AS Start_Time,
                MAX(r.TimeFinish) AS End_Time,
                COUNT(DISTINCT r.RollNo) AS Total_Count
            FROM results r
            WHERE r.PETDate = %s
              AND r.PETLocation = %s
            GROUP BY r.runsession
            ORDER BY r.runsession
        """

        cursor.execute(query, (date, location))
        rows = cursor.fetchall()

        # Convert times if they are numeric (ms).
        # If already TIME fields, skip conversion.
        for row in rows:
            try:
                if isinstance(row["Start_Time"], (int, float)):
                    row["Start_Time"] = format_time(row["Start_Time"])
                if isinstance(row["End_Time"], (int, float)):
                    row["End_Time"] = format_time(row["End_Time"])
            except Exception:
                pass

        cursor.close()
        conn.close()

        return jsonify({"data": rows, "location": location, "date": date})

    except Exception as e:
        print(f"❌ Error fetching times: {e}")
        return jsonify({"data": []})


@app.route('/run_lapwise', methods=['POST'])
def run_lapwise():
    """Run lapwise processing to match detections with lap times"""
    data = request.json or {}
    location_id = data.get('location_id', '').strip()
    date = data.get('date', '').strip()
    batch_list = data.get('batches', [])

    if not location_id or not date:
        return jsonify({"success": False, "message": "Location and Date are required"}), 400

    if not batch_list:
        return jsonify({"success": False, "message": "At least one batch must be selected"}), 400

    # In new schema, location_id IS already the location name (PETLocation)
    location_short = str(location_id).strip() if location_id else "UNKNOWN"

    # Use Gujarat script name: missinglapwise.py
    script_path = "missinglapwise.py"
    if not os.path.exists(script_path):
        return jsonify({"success": False, "message": "missinglapwise.py not found"}), 404

    # Environment variables
    env = os.environ.copy()
    env["PET_LOCATION_ID"] = str(location_id)
    env["PET_LOCATION_SHORT"] = str(location_short)
    env["PET_DATE"] = str(date)
    env["SELECTED_BATCHES"] = ",".join(map(str, batch_list))

    # Command - Gujarat style (uses env vars, no command line args)
    cmd = [sys.executable, script_path]

    try:
        if os.name == "nt":  # Windows
            subprocess.Popen(
                ['start', 'cmd', '/k'] + cmd,
                env=env,
                shell=True
            )
        else:  # Linux/macOS
            subprocess.Popen(
                ["gnome-terminal", "--"] + cmd,
                env=env
            )

        return jsonify({
            "success": True,
            "message": f"Lapwise processing started: {location_short} | {date} | Batches: {', '.join(map(str, batch_list))}"
        })
    except Exception as e:
        print(f"Failed to open terminal: {e}")
        return jsonify({"success": False, "message": "Could not start lapwise processing"})
        
@app.route('/run_framecut', methods=['POST'])
def run_framecut():
    """Run framecut extraction - Extract frames at lap times"""
    data = request.json or {}

    location_id = data.get('location_id')
    date = data.get('date')
    batch_list = data.get('batches', [])
    rtsp_url = data.get('rtsp_url')

    if not location_id or not date:
        return jsonify({"success": False, "message": "Location and Date are required"})

    if not batch_list:
        return jsonify({"success": False, "message": "At least one batch must be selected"})

    if not rtsp_url:
        return jsonify({"success": False, "message": "RTSP URL is required"})

    # In new schema, location_id IS already the location name (PETLocation)
    location_short = str(location_id).strip() if location_id else "UNKNOWN"

    # Use optimized script
    script_path = "framecut_missing_laps_optimized.py"
    if not os.path.exists(script_path):
        return jsonify({"success": False, "message": f"{script_path} not found"})

    # Get dynamic database name
    working_mdb, _, _ = get_dynamic_database(location_id, date, location_short)
    db_name = working_mdb.name if working_mdb else "Unknown"

    try:
        if os.name == "nt":
            # Windows: Chain commands so they execute sequentially in a single terminal
            cmds = []
            for batch in batch_list:
                cmd_parts = [
                    sys.executable, script_path,
                    "--venue", str(location_id),
                    "--date", str(date),
                    "--batch_no", str(batch),
                    "--location_short", location_short,
                    "--rtsp", rtsp_url,
                    "--db_name", db_name
                ]
                cmd_str = " ".join([f'"{c}"' if " " in str(c) or "=" in str(c) else str(c) for c in cmd_parts])
                cmds.append(cmd_str)

            # Join all batched commands using && (runs them sequentially)
            full_command = " && ".join(cmds)
            subprocess.Popen(f'start "Multi-Batch Frame Extraction" cmd /k "{full_command}"', shell=True)
            
        else:
            # Linux / macOS
            for batch in batch_list:
                cmd = [
                    sys.executable, script_path,
                    "--venue", str(location_id),
                    "--date", str(date),
                    "--batch_no", str(batch),
                    "--location_short", location_short,
                    "--rtsp", rtsp_url,
                    "--db_name", db_name
                ]
                subprocess.Popen(["gnome-terminal", "--"] + cmd)

        return jsonify({
            "success": True,
            "message": f"Optimized multi-batch frame extraction started: {location_short} | {date} | Batches: {', '.join(map(str, batch_list))}"
        })

    except Exception as e:
        print("Failed to open terminal:", e)
        return jsonify({"success": False, "message": "Could not start framecut extraction"})


@app.route('/run_framecut_optimized', methods=['POST'])
def run_framecut_optimized():
    """Run optimized framecut extraction - single batch, dynamic DB, missing records only"""
    data = request.json or {}

    location_id = data.get('location_id')
    date = data.get('date')
    batch_no = data.get('batch_no')
    rtsp_url = data.get('rtsp_url')
    save_local = data.get('save_local', False)

    if not location_id or not date:
        return jsonify({"success": False, "message": "Location and Date are required"})

    if not batch_no:
        return jsonify({"success": False, "message": "Batch is required"})

    if not rtsp_url:
        return jsonify({"success": False, "message": "RTSP URL is required"})

    # Clear previous stats file
    stats_file = "framecut_stats.json"
    if os.path.exists(stats_file):
        os.remove(stats_file)

    # In new schema, location_id IS already the location name (PETLocation)
    location_short = str(location_id).strip() if location_id else "UNKNOWN"

    # Build dynamic database name
    working_mdb, working_face_col, working_fs = get_dynamic_database(location_id, date, location_short)
    db_name = working_mdb.name if working_mdb is not None else "Unknown"

    # Use optimized script
    script_path = "framecut_missing_laps_optimized.py"
    if not os.path.exists(script_path):
        return jsonify({"success": False, "message": "framecut_missing_laps_optimized.py not found"})

    # Command with arguments — single batch
    cmd = [
        sys.executable, script_path,
        "--venue", str(location_id),
        "--date", str(date),
        "--batch_no", str(batch_no),
        "--location_short", location_short,
        "--rtsp", rtsp_url,
        "--db_name", db_name
    ]
    
    # Add save_local flag if enabled
    if save_local:
        cmd.append("--save_local")

    try:
        if os.name == "nt":
            subprocess.Popen(['start', 'cmd', '/k'] + cmd, shell=True)
        else:
            subprocess.Popen(["gnome-terminal", "--"] + cmd)

        mode_msg = "Disk + GridFS" if save_local else "GridFS only"
        return jsonify({
            "success": True,
            "message": f"Framecut started: {location_short} | {date} | Batch: {batch_no} | DB: {db_name} | Mode: {mode_msg}"
        })

    except Exception as e:
        print("Failed to open terminal:", e)
        return jsonify({"success": False, "message": "Could not start framecut extraction"})


@app.route('/run_framecut_detection', methods=['POST'])
def run_framecut_detection():
    """Run Face+BIB detection on extracted framecut images"""
    data = request.json or {}

    location_id = data.get('location_id')
    date = data.get('date')
    database = data.get('database')  # Manual database selection
    batch_list = data.get('batches', [])

    if not location_id or not date:
        return jsonify({"success": False, "message": "Location and Date are required"})
    
    if not database:
        return jsonify({"success": False, "message": "Database selection is required"})

    if not batch_list:
        return jsonify({"success": False, "message": "At least one batch must be selected"})

    # In new schema, location_id IS already the location name (PETLocation)
    location_short = str(location_id).strip() if location_id else "UNKNOWN"

    print(f"[INFO] Starting framecut detection:")
    print(f"  Database: {database}")
    print(f"  Location: {location_short} (ID: {location_id})")
    print(f"  Date: {date}")
    print(f"  Batches: {batch_list}")

    # Build command for framecut_face_bib_detector_optimized.py
    script_path = "framecut_face_bib_detector_optimized.py"
    if not os.path.exists(script_path):
        return jsonify({"success": False, "message": "framecut_face_bib_detector_optimized.py not found"})

    # Set environment variable for database name
    env = os.environ.copy()
    env["DB_NAME"] = database
    env["MONGO_URI"] = config.mongo_uri

    # Command with arguments
    batches_str = ",".join(map(str, batch_list))
    cmd = [
        sys.executable, 
        script_path,
        "--venue", str(location_id),
        "--date", str(date),
        "--batches", batches_str,
        "--location_short", location_short,
        "--gpu", "0"
    ]

    try:
        if os.name == "nt":
            subprocess.Popen(['start', 'cmd', '/k'] + cmd, env=env, shell=True)
        else:
            subprocess.Popen(["gnome-terminal", "--"] + cmd, env=env)

        return jsonify({
            "success": True,
            "message": f"Framecut detection started: {database} | Batches: {', '.join(map(str, batch_list))}"
        })

    except Exception as e:
        print("Failed to open terminal:", e)
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "message": f"Could not start framecut detection: {str(e)}"})

@app.route('/get_framecut_stats', methods=['GET'])
def get_framecut_stats():
    """Get real-time framecut detection statistics"""
    import json
    stats_file = "framecut_stats.json"
    
    if not os.path.exists(stats_file):
        return jsonify({
            "running": False,
            "frames_processed": 0,
            "bibs_detected_mongo": 0,
            "laps_in_mysql": 0,
            "laps_missed": 0,
            "current_batch": "",
            "status": "Not started"
        })
    
    try:
        with open(stats_file, 'r') as f:
            stats = json.load(f)
        return jsonify(stats)
    except Exception as e:
        return jsonify({
            "running": False,
            "error": str(e)
        })
        
@app.route('/run_face_only', methods=['POST'])
def run_face_only():
    """Launch Face-Only Recognition (no BIB detection)"""
    data = request.json or {}

    location_id = data.get('location_id')
    date = data.get('date')
    batch_list = data.get('batches', [])
    rtsp_url = data.get('rtsp_url')

    if not location_id or not date:
        return jsonify({"success": False, "message": "Location and Date are required"})

    if not batch_list:
        return jsonify({"success": False, "message": "At least one batch must be selected"})
    
    if not rtsp_url:
        return jsonify({"success": False, "message": "RTSP URL is required"})

    # In new schema, location_id IS already the location name (PETLocation)
    location_short = str(location_id).strip() if location_id else "UNKNOWN"

    script_path = "realtime_video_processor.py"
    if not os.path.exists(script_path):
        return jsonify({"success": False, "message": "realtime_video_processor.py not found"})

    # Parse RTSP URL to get begin/end times
    try:
        if '?' in rtsp_url:
            from urllib.parse import parse_qs
            _, query = rtsp_url.split('?', 1)
            params = parse_qs(query)
            begin_time = params.get('beginTime', [None])[0]
            end_time = params.get('endTime', [None])[0]
            
            if not begin_time or not end_time:
                return jsonify({"success": False, "message": "RTSP URL missing beginTime/endTime"})
        else:
            return jsonify({"success": False, "message": "RTSP URL must include playback parameters"})
    except Exception as e:
        return jsonify({"success": False, "message": f"Invalid RTSP URL: {e}"})

    # Build command
    cmd = [
        sys.executable,
        script_path,
        "--cam_id", "cam1",
        "--rtsp", rtsp_url,
        "--venue", str(location_id),
        "--date", date,
        "--batch_no"
    ] + [str(b) for b in batch_list] + ["--display"]

    try:
        if os.name == "nt":
            # Windows - open in new terminal
            cmd_str = " ".join([f'"{c}"' if " " in str(c) else str(c) for c in cmd])
            command = f'start "Face Only Recognition" cmd /k {cmd_str}'
            subprocess.Popen(command, shell=True)
        else:
            # Linux/Mac
            subprocess.Popen(["gnome-terminal", "--"] + cmd)

        return jsonify({
            "success": True,
            "message": f"Face-Only Recognition started: {location_short} | {date} | Batches: {', '.join(map(str, batch_list))}"
        })

    except Exception as e:
        print("Failed to open terminal:", e)
        return jsonify({"success": False, "message": "Could not start Face-Only Recognition"})

REG_BASE = os.path.join(app.root_path, "static", "registrations")

def resolve_reg_image(location_id, date, batch_no, bib):
    """
    Finds registration image across multi-batch folders.
    Returns URL path or None.
    """
    base_dir = os.path.join(REG_BASE, str(location_id), date)

    if not os.path.isdir(base_dir):
        return None

    for folder in os.listdir(base_dir):
        # Normalize folder name: 4_5_6 or 6,5,4
        batches = folder.replace(",", "_").split("_")

        if str(batch_no) in batches:
            img_file = os.path.join(base_dir, folder, f"{bib}.jpg")
            if os.path.exists(img_file):
                return f"/static/registrations/{location_id}/{date}/{folder}/{bib}.jpg"

    return None
        
# ==============================
# GRIDFS IMAGE SERVING
# ==============================
@app.route("/gridfs_image/<image_id>")
def gridfs_image(image_id):
    """Serve images from GridFS with optional resizing"""
    from PIL import Image
    import io
    from flask import send_file
    
    width = request.args.get("w", type=int)
    location_id = request.args.get("location_id")
    date = request.args.get("date")
    database_name = request.args.get("database")
    
    print(f"[DEBUG] gridfs_image request: image_id={image_id}, location_id={location_id}, date={date}, database={database_name}")
    
    # Use static database name from config as default
    static_db_name = config.database_name
    working_db = db_manager.mongo_client[static_db_name]
    working_fs = GridFS(working_db, config.gridfs_bucket)
    
    if database_name:
        # Manual database selection (from viewer/detection pages)
        print(f"[DEBUG] Using manually selected database: {database_name}")
        working_db = db_manager.mongo_client[database_name]
        working_fs = GridFS(working_db, config.gridfs_bucket)
    else:
        print(f"[DEBUG] Using static database: {static_db_name}")
    
    try:
        file = working_fs.get(ObjectId(image_id))
        img_data = file.read()
        print(f"[DEBUG] Image loaded successfully: {len(img_data)} bytes")
        
        if width:
            img = Image.open(io.BytesIO(img_data))
            w_percent = width / float(img.size[0])
            h_size = int(img.size[1] * w_percent)
            img = img.resize((width, h_size), Image.LANCZOS)
            
            output = io.BytesIO()
            img.save(output, format="JPEG", quality=80)
            output.seek(0)
            
            return send_file(output, mimetype="image/jpeg")
        
        return send_file(io.BytesIO(img_data), mimetype="image/jpeg")
        
    except Exception as e:
        print(f"[ERROR] GridFS Error: {e}")
        import traceback
        traceback.print_exc()
        return "Image not found", 404

@app.route("/bib_review")
@app.route('/manual_tagging')
def manual_tagging():
    """Render the manual tagging (BIB review) interface with dynamic database support"""
    dropdown_data = get_dropdown_data()
    
    # Calculate a dynamic DB name based on the latest date (same as detection_gaps)
    current_db = config.database_name
    if dropdown_data.get('dates'):
        latest_date = dropdown_data['dates'][0]
        try:
            try:
                _d = datetime.strptime(latest_date, '%d-%m-%Y')
            except ValueError:
                _d = datetime.strptime(latest_date, '%Y-%m-%d')
            date_suffix = _d.strftime('%Y_%m_%d')
            current_db = f"{config.database_name}_{date_suffix}"
        except Exception:
            pass
    
    return render_template('manual_tagging.html', dropdown_data=dropdown_data, current_db=current_db)


@app.route("/api/get_database_info")
def get_database_info():
    """Get current database information"""
    location_id = request.args.get("location_id")
    date = request.args.get("date")
    
    if not location_id or not date:
        return jsonify({
            "database_name": config.database_name,
            "location_name": None,
            "location_id": None,
            "date": None
        })
    
    try:
        db, _, _ = get_database_for_location(location_id, date)
        return jsonify({
            "database_name": db.name if db else "Unknown",
            "location_id": location_id,
            "date": date
        })
    except Exception as e:
        return jsonify({
            "database_name": "Error",
            "error": str(e)
        })

@app.route("/api/list_databases")
def list_databases():
    """List all available MongoDB databases"""
    try:
        dbs = []
        for db_name in db_manager.mongo_client.list_database_names():
            if db_name in ['admin', 'config', 'local', 'Users']:
                continue
            
            # Get document count
            db = db_manager.mongo_client[db_name]
            col = db[config.face_recognition_tablename]
            count = col.estimated_document_count()
            
            dbs.append({
                "name": db_name,
                "count": count
            })
        
        # Sort by name
        dbs.sort(key=lambda x: x['name'])
        
        return jsonify({"databases": dbs})
    except Exception as e:
        return jsonify({"databases": [], "error": str(e)})
    
    if location_id and date:
        # In new schema, location_id IS already the location name (PETLocation)
        location_name = str(location_id).strip() if location_id else None
        
        db_name = keys.get("mongo_database_name", keys.get("database_name", "face_recognition"))
        
        # Check if database exists and get collection count
        try:
            test_db = mongo[db_name]
            collections = test_db.list_collection_names()
            face_col_count = test_db[keys.get("face_recognition_tablename", "face_recognition_results")].count_documents({})
            
            return jsonify({
                "database_name": db_name,
                "location_name": location_name,
                "location_id": location_id,
                "date": date,
                "collections": collections,
                "face_recognition_count": face_col_count,
                "exists": len(collections) > 0
            })
        except Exception as e:
            return jsonify({
                "database_name": db_name,
                "location_name": location_name,
                "location_id": location_id,
                "date": date,
                "error": str(e),
                "exists": False
            })
    else:
        return jsonify({
            "database_name": keys.get("database_name", "default_db"),
            "message": "Using default database - no location/date specified"
        })

@app.route("/api/get_batch_bibs")
def get_batch_bibs():
    """Get all bibs with unverified detections (output='FBN' or failed face/bib detection) with timing data"""
    batch_no = request.args.get("batch_no")
    date = request.args.get("date")
    location_id = request.args.get("location_id")
    database_name = request.args.get("database")  # Manual database selection
    
    if not batch_no:
        return jsonify({"bibs": [], "error": "batch_no required"})
    
    # Get dynamic database
    working_face_col = face_col
    if database_name:
        working_db = db_manager.mongo_client[database_name]
        working_face_col = working_db[config.face_recognition_tablename]
    elif location_id and date:
        _, working_face_col, _ = get_database_for_location(location_id, date)
    
    try:
        # Query documents where Face+BIB detection was NOT run (output_FB is null/doesn't exist)
        # These are frames that need manual tagging
        query = {
            "output_FB": {"$exists": False},  # output_FB field doesn't exist (not processed by Face+BIB detection)
            "output": "F",  # Framecut extracted frames
            "batch_no": int(batch_no)
        }
        
        if date:
            query["pet_date"] = date
        
        # Debug logging
        print(f"[DEBUG] get_batch_bibs query: {query}")
        print(f"[DEBUG] Database: {working_face_col.database.name if working_face_col is not None else 'None'}")
        print(f"[DEBUG] Collection: {working_face_col.name if working_face_col is not None else 'None'}")
        
        # Count matching documents
        match_count = working_face_col.count_documents(query)
        print(f"[DEBUG] Documents matching query: {match_count}")
        
        # Use aggregation to group by bib_number/rollno
        pipeline = [
            {"$match": query},
            {"$sort": {"timestamp": 1}},
            {
                "$group": {
                    "_id": {"$ifNull": ["$bib_number", "$rollno"]},
                    "bib_number": {"$first": {"$ifNull": ["$bib_number", "$rollno"]}},
                    "rollno": {"$first": "$rollno"},
                    "total_images": {"$sum": 1},
                    "location_id": {"$first": "$pet_location_id"},
                    "issues": {"$addToSet": {
                        "face_flag": "$face_recognized_flag",
                        "bib_flag": "$bib_detection_flag",
                        "output": "$output"
                    }},
                    "frames": {
                        "$push": {
                            "_id": {"$toString": "$_id"},
                            "lap": "$Lap",
                            "timestamp": "$timestamp",
                            "image_id": {"$toString": "$image"},
                            "output": "$output",
                            "camera_num": "$camera_num",
                            "face_flag": "$face_recognized_flag",
                            "bib_flag": "$bib_detection_flag"
                        }
                    }
                }
            },
            {"$sort": {"bib_number": 1}}
        ]
        
        bibs = list(working_face_col.aggregate(pipeline))
        
        # Sanitize bib numbers (remove .0)
        for bib in bibs:
            raw_bib = str(bib.get('bib_number', ''))
            try:
                if '.' in raw_bib:
                    bib['bib_number'] = str(int(float(raw_bib))).zfill(4)
                else:
                    bib['bib_number'] = raw_bib.zfill(4)
            except:
                pass
        
        
        # Get timing data from MySQL (new schema: results table) for each BIB
        conn = get_mysql_connection()
        if conn:
            for bib in bibs:
                rollno = bib.get('rollno')
                if rollno:
                    try:
                        cursor = conn.cursor()
                        cursor.execute("""
                            SELECT TimeStart, TimeFinish
                            FROM results
                            WHERE RollNo = %s AND runsession = %s AND PETDate = %s
                        """, (rollno, batch_no, date))
                        
                        expected_times = []
                        row = cursor.fetchone()
                        if row:
                            time_start = row[0]
                            time_finish = row[1]
                            for label, time_val in [("Start", time_start), ("Finish", time_finish)]:
                                if time_val:
                                    # Handle both numeric (ms) and TIME field types
                                    if isinstance(time_val, (int, float)):
                                        time_ms = time_val
                                        time_str = format_time(time_ms)
                                    else:
                                        time_str = str(time_val)
                                        # Try to convert TIME to ms for matching
                                        try:
                                            parts = str(time_val).split(':')
                                            time_ms = (int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])) * 1000
                                        except Exception:
                                            time_ms = 0
                                    
                                    expected_times.append({
                                        "lap": label,
                                        "time": time_str,
                                        "timestamp_ms": time_ms
                                    })
                        
                        bib['expected_times'] = expected_times
                        
                        # Match frames with expected times (±30 seconds tolerance)
                        for frame in bib['frames']:
                            frame_time = frame.get('timestamp')
                            if frame_time:
                                closest_match = None
                                min_diff = float('inf')
                                
                                for exp_time in expected_times:
                                    diff = abs(frame_time - exp_time['timestamp_ms'])
                                    if diff < min_diff:
                                        min_diff = diff
                                        closest_match = exp_time
                                
                                if closest_match and min_diff <= 30000:  # 30 seconds tolerance
                                    frame['time_match'] = {
                                        'expected_lap': closest_match['lap'],
                                        'expected_time': closest_match['time'],
                                        'time_diff_ms': frame_time - closest_match['timestamp_ms'],
                                        'time_diff_sec': (frame_time - closest_match['timestamp_ms']) / 1000,
                                        'is_close_match': min_diff <= 5000  # Within 5 seconds
                                    }
                        
                        cursor.close()
                    except Exception as e:
                        print(f"[WARN] Could not fetch timing for rollno {rollno}: {e}")
                        bib['expected_times'] = []
                else:
                    bib['expected_times'] = []
            
            conn.close()
        
        # Add location_id from request or config
        if not location_id:
            # Try to get from form or config
            location_id = request.args.get("location_id") or keys.get("pet_location_id", "")
        
        location_id_from_config = location_id
        for bib in bibs:
            if not bib.get("location_id"):
                bib["location_id"] = location_id_from_config
        
        db_name = working_face_col.database.name if working_face_col is not None else "default"
        print(f"[OK] Found {len(bibs)} bibs with unverified detections for batch {batch_no} in database: {db_name}")
        
        return jsonify({"bibs": bibs, "total": len(bibs), "database": db_name})
        
    except Exception as e:
        print(f"[ERROR] Error fetching batch bibs: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"bibs": [], "error": str(e)})

@app.route("/api/search_frames_by_time", methods=["GET"])
def search_frames_by_time():
    """Find frames near a specific time with tolerance"""
    rollno = request.args.get("rollno")
    bib_number = request.args.get("bib_number")
    target_time_ms = request.args.get("target_time_ms", type=int)
    tolerance_ms = request.args.get("tolerance_ms", type=int, default=30000)  # Default ±30s
    location_id = request.args.get("location_id")
    date = request.args.get("date")
    batch_no = request.args.get("batch_no")
    
    if not target_time_ms:
        return jsonify({"frames": [], "error": "target_time_ms required"})
    
    # Get dynamic database
    working_face_col = face_col
    if location_id and date:
        _, working_face_col, _ = get_database_for_location(location_id, date)
    
    try:
        # Build query
        query = {
            "timestamp": {
                "$gte": target_time_ms - tolerance_ms,
                "$lte": target_time_ms + tolerance_ms
            }
        }
        
        if rollno:
            query["rollno"] = rollno
        elif bib_number:
            query["bib_number"] = bib_number
        
        if batch_no:
            query["batch_no"] = int(batch_no)
        
        frames = list(working_face_col.find(query).sort("timestamp", 1))
        
        result = []
        for frame in frames:
            time_diff = frame['timestamp'] - target_time_ms
            result.append({
                "_id": str(frame['_id']),
                "timestamp": frame['timestamp'],
                "time_diff_ms": time_diff,
                "time_diff_sec": round(time_diff / 1000, 1),
                "image_id": str(frame['image']),
                "lap": frame.get('Lap'),
                "camera_id": frame.get('camera_id'),
                "bib_number": frame.get('bib_number'),
                "rollno": frame.get('rollno')
            })
        
        print(f"[OK] Found {len(result)} frames near time {target_time_ms}ms (±{tolerance_ms}ms)")
        return jsonify({"frames": result, "total": len(result)})
        
    except Exception as e:
        print(f"[ERROR] Error searching frames by time: {e}")
        return jsonify({"frames": [], "error": str(e)})


@app.route("/api/confirm_time_match", methods=["POST"])
def confirm_time_match():
    """User confirms frame matches expected time"""
    data = request.json or {}
    frame_id = data.get("frame_id")
    lap_name = data.get("lap_name")
    expected_time_ms = data.get("expected_time_ms")
    location_id = data.get("location_id")
    date = data.get("date")
    
    if not frame_id:
        return jsonify({"success": False, "error": "frame_id required"})
    
    # Get dynamic database
    working_face_col = face_col
    if location_id and date:
        _, working_face_col, _ = get_database_for_location(location_id, date)
    
    try:
        from bson import ObjectId
        from datetime import datetime
        
        # Get current frame to calculate time difference
        frame = working_face_col.find_one({"_id": ObjectId(frame_id)})
        if not frame:
            return jsonify({"success": False, "error": "Frame not found"})
        
        time_diff_ms = frame.get('timestamp', 0) - expected_time_ms if expected_time_ms else None
        
        result = working_face_col.update_one(
            {"_id": ObjectId(frame_id)},
            {"$set": {
                "output": "M",
                "lap_verified": True,
                "expected_lap": lap_name,
                "expected_time_ms": expected_time_ms,
                "time_diff_ms": time_diff_ms,
                "verified_at": datetime.utcnow(),
                "verification_method": "time_match"
            }}
        )
        
        print(f"[OK] Confirmed time match for frame {frame_id}, lap {lap_name}")
        return jsonify({"success": True, "modified": result.modified_count})
        
    except Exception as e:
        print(f"[ERROR] Error confirming time match: {e}")
        return jsonify({"success": False, "error": str(e)})


@app.route("/api/manual_time_entry", methods=["POST"])
def manual_time_entry():
    """User manually enters correct time"""
    data = request.json or {}
    rollno = data.get("rollno")
    bib_number = data.get("bib_number")
    lap_name = data.get("lap_name")
    manual_time = data.get("manual_time")  # HH:MM:SS
    manual_time_ms = data.get("manual_time_ms")
    location_id = data.get("location_id")
    date = data.get("date")
    batch_no = data.get("batch_no")
    
    # Get dynamic database
    working_face_col = face_col
    if location_id and date:
        _, working_face_col, _ = get_database_for_location(location_id, date)
    
    try:
        from datetime import datetime
        
        # Convert time to ms if needed
        if manual_time and not manual_time_ms:
            h, m, s = map(int, manual_time.split(':'))
            manual_time_ms = (h * 3600 + m * 60 + s) * 1000
        
        # Create or update document
        doc = {
            "rollno": rollno,
            "bib_number": bib_number,
            "Lap": lap_name,
            "timestamp": manual_time_ms,
            "output": "M",
            "lap_verified": True,
            "verification_method": "manual_entry",
            "manual_time_entry": True,
            "verified_at": datetime.utcnow()
        }
        
        if batch_no:
            doc["batch_no"] = int(batch_no)
        if date:
            doc["pet_date"] = date
        
        # Insert or update
        result = working_face_col.update_one(
            {"rollno": rollno, "Lap": lap_name, "batch_no": int(batch_no) if batch_no else None},
            {"$set": doc},
            upsert=True
        )
        
        print(f"[OK] Manual time entry for rollno {rollno}, lap {lap_name}: {manual_time}")
        return jsonify({"success": True, "modified": result.modified_count, "upserted": result.upserted_id is not None})
        
    except Exception as e:
        print(f"[ERROR] Error with manual time entry: {e}")
        return jsonify({"success": False, "error": str(e)})


@app.route("/api/update_frame_output", methods=["POST"])
def update_frame_output():
    """Update a single frame's output to 'M' (manual)"""
    data = request.json or {}
    frame_id = data.get("frame_id")
    location_id = data.get("location_id")
    date = data.get("date")
    database_name = data.get("database")
    
    if not frame_id:
        return jsonify({"success": False, "error": "frame_id required"})
    
    # Get dynamic database
    working_face_col = face_col  # default
    if database_name:
        working_db = db_manager.mongo_client[database_name]
        working_face_col = working_db[config.face_recognition_tablename]
    elif location_id and date:
        _, working_face_col, _ = get_database_for_location(location_id, date)
    
    try:
        from bson import ObjectId
        from datetime import datetime
        
        result = working_face_col.update_one(
            {"_id": ObjectId(frame_id)},
            {
                "$set": {
                    "output": "M",
                    "output_M": 1,  # Manual tagging flag
                    "manual_selected": True,
                    "manual_selected_at": datetime.utcnow()
                }
            }
        )
        
        if result.modified_count > 0:
            print(f"[OK] Updated frame {frame_id} to output='M' in database: {working_face_col.database.name}")
            return jsonify({"success": True, "modified": result.modified_count})
        else:
            print(f"[WARN] Frame {frame_id} not found or already updated in database: {working_face_col.database.name}")
            return jsonify({"success": False, "error": "No document modified"})
            
    except Exception as e:
        print(f"[ERROR] Error updating frame: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)})

@app.route("/api/get_registration_images", methods=["GET"])
def get_registration_images():
    """Get registration images for a bib number using file system search"""
    bib_number = request.args.get("bib_number")
    location_id = request.args.get("location_id")
    date = request.args.get("date")
    
    print(f"[DEBUG] Registration images request: bib={bib_number}, location={location_id}, date={date}")
    
    if not bib_number:
        return jsonify({"images": [], "error": "Missing bib_number"})
    
    try:
        # Build path to registration folder
        base_reg_folder = os.path.join(app.root_path, "static", "registrations")
        
        # Generate possible filenames to handle leading zeros
        possible_filenames = [f"{bib_number}.jpg"]
        try:
            possible_filenames.append(f"{int(bib_number)}.jpg")
            possible_filenames.append(f"{int(bib_number):04d}.jpg")
        except ValueError:
            pass
        possible_filenames = list(set(possible_filenames))
        
        # If location_id and date provided, search specific folder first
        if location_id and date:
            reg_folder = os.path.join(base_reg_folder, str(location_id), str(date))
            print(f"[DEBUG] Searching in folder: {reg_folder}")
            
            if os.path.exists(reg_folder):
                found_images = []
                for root, dirs, files in os.walk(reg_folder):
                    for target_filename in possible_filenames:
                        if target_filename in files:
                            img_full_path = os.path.join(root, target_filename)
                            rel_path = os.path.relpath(img_full_path, app.root_path)
                            web_path = "/" + rel_path.replace("\\", "/")
                            if web_path not in found_images:
                                found_images.append(web_path)
                            print(f"[OK] Found image: {web_path}")
                            break
                
                if found_images:
                    return jsonify({"images": found_images, "bib_number": bib_number})
        
        # If not found, try to resolve bib to roll_no using MySQL
        roll_no = None
        conn = get_mysql_connection()
        if conn:
            try:
                cursor = conn.cursor()
                # Clean bib for SQL lookup
                clean_bib_sql = str(int(float(str(bib_number)))) if bib_number else ""
                cursor.execute("SELECT roll_no FROM longrunresults WHERE bib = %s LIMIT 1", (clean_bib_sql,))
                row = cursor.fetchone()
                if row:
                    roll_no = str(row[0])
                    possible_filenames.append(f"{roll_no}.jpg")
                cursor.close()
                conn.close()
            except:
                pass

        # Search again with possibly added roll_no
        possible_filenames = list(set(possible_filenames))

        # Handle date format mismatch (YYYY-MM-DD vs DD-MM-YYYY)
        possible_dates = [date]
        try:
            parsed_date = datetime.strptime(date, "%Y-%m-%d")
            possible_dates.append(parsed_date.strftime("%d-%m-%Y"))
        except:
            try:
                parsed_date = datetime.strptime(date, "%d-%m-%Y")
                possible_dates.append(parsed_date.strftime("%Y-%m-%d"))
            except:
                pass
        possible_dates = list(set(possible_dates))

        if date:
            print(f"[DEBUG] Searching all locations for dates: {possible_dates}")
            for location_folder in os.listdir(base_reg_folder):
                location_path = os.path.join(base_reg_folder, location_folder)
                if not os.path.isdir(location_path):
                    continue
                
                for d_folder in possible_dates:
                    date_folder = os.path.join(location_path, d_folder)
                    if os.path.exists(date_folder):
                        for root, dirs, files in os.walk(date_folder):
                            for target_filename in possible_filenames:
                                if target_filename in files:
                                    img_full_path = os.path.join(root, target_filename)
                                    rel_path = os.path.relpath(img_full_path, app.root_path)
                                    web_path = "/" + rel_path.replace("\\", "/")
                                    print(f"[OK] Found image in location {location_folder}: {web_path}")
                                    return jsonify({"images": [web_path], "bib_number": bib_number})
        
        print(f"[WARN] No images found for bib {bib_number}")
        return jsonify({"images": [], "bib_number": bib_number})
        
    except Exception as e:
        print(f"[ERROR] Error searching registration images: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"images": [], "error": str(e)})
        
    except Exception as e:
        print(f"[ERROR] Error fetching registration images: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"images": [], "error": str(e)})


@app.route("/api/update_bib_output", methods=["POST"])
def update_bib_output():
    """Update frames for a bib to output='OK' — ONLY for laps that have a manually selected frame (output='M').
    Laps without any selection remain untouched."""
    data = request.json or {}
    bib_number = data.get("bib_number")
    batch_no = data.get("batch_no")
    location_id = data.get("location_id")
    date = data.get("date")
    database_name = data.get("database")
    
    print(f"[DEBUG] Update bib output request: bib={bib_number}, batch={batch_no}, database={database_name}")
    
    if not bib_number:
        return jsonify({"success": False, "error": "bib_number required"})
    
    # Get dynamic database if location and date provided
    working_face_col = face_col  # default
    
    if database_name:
        # Manual database selection
        print(f"[INFO] Using manually selected database: {database_name}")
        working_db = db_manager.mongo_client[database_name]
        working_face_col = working_db[config.face_recognition_tablename]
    elif location_id and date:
        _, working_face_col, _ = get_database_for_location(location_id, date)
    
    try:
        from datetime import datetime
        
        # Step 1: Find which laps already have a manually selected frame (output='M')
        selected_query = {"bib_number": bib_number, "output": "M"}
        if batch_no:
            selected_query["batch_no"] = int(batch_no)
        
        selected_frames = list(working_face_col.find(selected_query, {"Lap": 1}))
        selected_laps = list(set(f.get("Lap") for f in selected_frames if f.get("Lap")))
        
        if not selected_laps:
            # No laps have been manually tagged yet — don't update anything
            print(f"[WARN] No manually selected frames found for bib {bib_number}. Skipping update.")
            return jsonify({
                "success": False,
                "error": "No frames have been manually selected yet. Please select at least one frame first.",
                "modified_count": 0,
                "bib_number": bib_number,
                "selected_laps": []
            })
        
        # Step 2: Only update frames in laps where a selection exists
        query = {
            "bib_number": bib_number,
            "output": {"$in": ["F", "FBN", "N"]},
            "Lap": {"$in": selected_laps}
        }
        if batch_no:
            query["batch_no"] = int(batch_no)
        
        # Update matching frames to output='OK'
        result = working_face_col.update_many(
            query,
            {
                "$set": {
                    "output": "OK",
                    "bulk_updated": True,
                    "bulk_updated_at": datetime.utcnow()
                }
            }
        )
        
        # Step 3: Count remaining unprocessed frames (laps without selection)
        remaining_query = {"bib_number": bib_number, "output": {"$in": ["F", "FBN", "N"]}}
        if batch_no:
            remaining_query["batch_no"] = int(batch_no)
        remaining_count = working_face_col.count_documents(remaining_query)
        
        print(f"[OK] Updated {result.modified_count} frames for bib {bib_number} to output='OK' (laps: {selected_laps}). {remaining_count} frames remaining in other laps.")
        
        return jsonify({
            "success": True,
            "modified_count": result.modified_count,
            "bib_number": bib_number,
            "selected_laps": selected_laps,
            "remaining_count": remaining_count
        })
        
    except Exception as e:
        print(f"[ERROR] Error updating bib output: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)})


@app.route("/api/skip_bib_lap", methods=["POST"])
def skip_bib_lap():
    """Mark all frames for a bib+lap as output='NF' (Not Found) without deleting them."""
    data = request.json or {}
    bib_number = data.get("bib_number")
    lap = data.get("lap")
    batch_no = data.get("batch_no")
    location_id = data.get("location_id")
    date = data.get("date")
    database_name = data.get("database")
    
    print(f"[DEBUG] Skip bib lap request: bib={bib_number}, lap={lap}, database={database_name}")
    
    if not bib_number or not lap:
        return jsonify({"success": False, "error": "bib_number and lap required"})
    
    # Get dynamic database
    working_face_col = face_col  # default
    if database_name:
        working_db = db_manager.mongo_client[database_name]
        working_face_col = working_db[config.face_recognition_tablename]
    elif location_id and date:
        _, working_face_col, _ = get_database_for_location(location_id, date)
    
    try:
        from datetime import datetime
        
        query = {
            "bib_number": bib_number,
            "Lap": lap,
            "output": "F"
        }
        if batch_no:
            query["batch_no"] = int(batch_no)
        
        result = working_face_col.update_many(
            query,
            {"$set": {
                "output": "NF",
                "skipped": True,
                "skipped_at": datetime.utcnow()
            }}
        )
        
        print(f"[OK] Skipped {result.modified_count} frames for BIB {bib_number}, Lap: {lap} → output='NF'")
        
        return jsonify({
            "success": True,
            "modified_count": result.modified_count,
            "bib_number": bib_number,
            "lap": lap
        })
        
    except Exception as e:
        print(f"[ERROR] Error skipping bib lap: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)})


@app.route("/api/remove_unselected_frames", methods=["POST"])
def remove_unselected_frames():
    """
    Remove unselected frames (output='N') for a bib.
    If 'lap' is provided, ONLY remove for that lap.
    Otherwise, remove ALL unselected frames for the bib.
    """
    data = request.json or {}
    bib_number = data.get("bib_number")
    batch_no = data.get("batch_no")
    lap = data.get("lap")  # Optional: specific lap to clean up
    location_id = data.get("location_id")
    date = data.get("date")
    database_name = data.get("database")
    
    print(f"[DEBUG] Remove unselected frames request: bib={bib_number}, batch={batch_no}, lap={lap}, database={database_name}")
    
    if not bib_number:
        return jsonify({"success": False, "error": "bib_number required"})
    
    # Get dynamic database if location and date provided
    working_face_col = face_col  # default
    
    if database_name:
        # Manual database selection
        print(f"[INFO] Using manually selected database: {database_name}")
        working_db = db_manager.mongo_client[database_name]
        working_face_col = working_db[config.face_recognition_tablename]
    elif location_id and date:
        _, working_face_col, _ = get_database_for_location(location_id, date)
    
    try:
        # Build query to match unselected frames (output='FBN' or 'N' for legacy)
        query = {
            "bib_number": bib_number,
            "$or": [
                {"output": "F"},    # Framecut extracted frames
                {"output": "FBN"},  # Face+BIB detection failed
                {"output": "N"}     # Legacy format
            ]
        }
        if batch_no:
            query["batch_no"] = int(batch_no)
        
        # If lap is specified, only delete for that lap
        if lap:
            query["Lap"] = lap
            print(f"[INFO] Restricting deletion to Lap: {lap}")
        
        # Count how many will be updated
        count_to_update = working_face_col.count_documents(query)
        
        # Update matched frames instead of deleting
        result = working_face_col.update_many(query, {"$set": {"output": "no matched frame"}})
        
        print(f"[OK] Updated {result.modified_count} unselected frames to 'no matched frame' for bib {bib_number} (Lap: {lap if lap else 'ALL'})")
        
        # Check if there's a selected frame (output='M')
        # If lap was specified, check if THAT lap has a selection
        selected_query = {"bib_number": bib_number, "output": "M"}
        if batch_no:
            selected_query["batch_no"] = int(batch_no)
        if lap:
            selected_query["Lap"] = lap
        
        selected_count = working_face_col.count_documents(selected_query)
        
        return jsonify({
            "success": True,
            "deleted_count": result.modified_count,
            "selected_frame_exists": selected_count > 0,
            "bib_number": bib_number,
            "lap": lap
        })
        
    except Exception as e:
        print(f"[ERROR] Error removing unselected frames: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)})


@app.route('/ocr')
def ocr():
    """Render the OCR Timestamp Extraction page"""
    dropdown_data = get_dropdown_data()
    return render_template('ocr.html', dropdown_data=dropdown_data)


@app.route('/run_ocr', methods=['POST'])
def run_ocr():
    """Run OCR timestamp extraction"""
    data = request.json or {}
    location_id = data.get('location_id', '').strip()
    date = data.get('date', '').strip()
    batch_list = data.get('batches', [])

    if not location_id or not date:
        return jsonify({"success": False, "message": "Location and Date are required"}), 400

    if not batch_list:
        return jsonify({"success": False, "message": "At least one batch must be selected"}), 400

    # In new schema, location_id IS already the location name (PETLocation)
    location_short = str(location_id).strip() if location_id else "UNKNOWN"

    # Check if rtsp_ocr_stream.py exists
    script_path = "rtsp_ocr_stream.py"
    if not os.path.exists(script_path):
        return jsonify({"success": False, "message": "rtsp_ocr_stream.py not found"}), 404

    # Environment variables
    env = os.environ.copy()
    env["PET_LOCATION_ID"] = str(location_id)
    env["PET_LOCATION_SHORT"] = str(location_short)
    env["PET_DATE"] = str(date)
    env["SELECTED_BATCHES"] = ",".join(map(str, batch_list))

    # Updated command with location_short parameter
    cmd = [
        sys.executable, 
        script_path, 
        "--venue", str(location_id), 
        "--date", date, 
        "--batches", ",".join(map(str, batch_list)),
        "--location_short", location_short
    ]

    try:
        if os.name == "nt":  # Windows
            subprocess.Popen(
                ['start', 'cmd', '/k'] + cmd,
                env=env,
                shell=True
            )
        else:  # Linux/macOS
            subprocess.Popen(
                ["gnome-terminal", "--"] + cmd,
                env=env
            )

        return jsonify({
            "success": True,
            "message": f"OCR processing started: {location_short} | {date} | Batches: {', '.join(map(str, batch_list))}"
        })
    except Exception as e:
        print(f"Failed to open terminal: {e}")
        return jsonify({"success": False, "message": "Could not start OCR processing"})


@app.route('/lapwise_page')
def lapwise_page():
    """Render the Lapwise Processing page"""
    dropdown_data = get_dropdown_data()
    return render_template('lapwise.html', dropdown_data=dropdown_data)


@app.route('/framecut_page')
def framecut_page():
    """Render Framecut Extraction page"""
    dropdown_data = get_dropdown_data()
    return render_template('framecut.html', dropdown_data=dropdown_data)


@app.route('/framecut_detection_page')
def framecut_detection_page():
    """Render Framecut Detection page"""
    dropdown_data = get_dropdown_data()
    return render_template('framecut_detection.html', dropdown_data=dropdown_data)


@app.route('/framecut_viewer')
def framecut_viewer():
    """Render Framecut Viewer page - View extracted frames from MongoDB"""
    dropdown_data = get_dropdown_data()
    return render_template('framecut_viewer.html', dropdown_data=dropdown_data)


@app.route('/api/get_framecut_images', methods=['POST'])
def get_framecut_images():
    """Get framecut images from MongoDB for viewing"""
    data = request.json or {}
    location_id = data.get('location_id')
    date = data.get('date')
    batches = data.get('batches', [])
    view_mode = data.get('view_mode', 'F')  # 'F' = all framecuts, 'FB' = detected only
    
    if not location_id or not date or not batches:
        return jsonify({"success": False, "message": "Missing required parameters"}), 400
    
    try:
        # Resolve database dynamically based on location and date
        working_mdb, working_face_col, working_fs = get_database_for_location(location_id, date)
        
        if working_mdb is None:
            # Fallback to config if not found by location/date
            db_name = config.database_name
            working_mdb = db_manager.mongo_client[db_name]
            working_face_col = working_mdb[config.face_recognition_tablename]
            working_fs = GridFS(working_mdb, config.gridfs_bucket)
            print(f"[FRAMECUT_VIEWER] No matching DB found for {location_id} | {date}. Falling back to default: {db_name}")
        else:
            db_name = working_mdb.name
            print(f"[FRAMECUT_VIEWER] Using dynamic DB: {db_name}")
        
        # Handle both date formats: YYYY-MM-DD and DD-MM-YYYY
        date_variants = [date]  # Original date from UI (YYYY-MM-DD)
        try:
            # Convert YYYY-MM-DD to DD-MM-YYYY
            parsed = datetime.strptime(date, "%Y-%m-%d")
            date_variants.append(parsed.strftime("%d-%m-%Y"))
        except ValueError:
            try:
                # Convert DD-MM-YYYY to YYYY-MM-DD
                parsed = datetime.strptime(date, "%d-%m-%Y")
                date_variants.append(parsed.strftime("%Y-%m-%d"))
            except ValueError:
                pass
        
        print(f"[FRAMECUT_VIEWER] Date variants: {date_variants}")
        
        # Handle both string and integer batch numbers AND both field names
        batch_values = []
        for b in batches:
            batch_values.append(str(b))
            try:
                batch_values.append(int(b))
            except (ValueError, TypeError):
                pass
        
        print(f"[FRAMECUT_VIEWER] Batch values: {batch_values}")
        
        # Batch filter: check both batch_no and batch fields
        batch_filter = {"$or": [
            {"batch_no": {"$in": batch_values}},
            {"batch": {"$in": batch_values}}
        ]}
        
        # Build query based on view mode — use $in for date variants
        if view_mode == 'FB':
            query = {
                "output": "FB",
                "pet_date": {"$in": date_variants},
                **batch_filter
            }
        else:
            query = {
                "output": "F",
                "pet_date": {"$in": date_variants},
                **batch_filter
            }
        
        print(f"[FRAMECUT_VIEWER] Query: {query}")
        
        images = []
        for doc in working_face_col.find(query).sort("timestamp", 1).limit(500):
            images.append({
                "_id": str(doc["_id"]),
                "bib_number": doc.get("bib_number", "N/A"),
                "batch_no": doc.get("batch_no", "N/A"),
                "timestamp": doc.get("timestamp", 0),
                "camera_id": doc.get("camera_id", "N/A"),
                "image_id": str(doc.get("image", ""))
            })
        
        print(f"[FRAMECUT_VIEWER] Found {len(images)} images")
        
        return jsonify({
            "success": True,
            "images": images,
            "total": len(images),
            "database": db_name,
            "view_mode": view_mode
        })
        
    except Exception as e:
        print(f"Error getting framecut images: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "message": str(e)}), 500


@app.route('/bib_viewer')
def bib_viewer():
    """Render BIB Viewer page"""
    dropdown_data = get_dropdown_data()
    return render_template('bib_viewer.html', dropdown_data=dropdown_data)


@app.route('/reports_page')
def reports_page():
    """Render Reports (PDF + CSV) page"""
    dropdown_data = get_dropdown_data()
    return render_template('reports.html', dropdown_data=dropdown_data)


@app.route('/generate_pdf_report', methods=['POST'])
def generate_pdf_report():
    """Generate PDF report for a batch"""
    data = request.json or {}
    
    location_id = data.get('location_id')
    date = data.get('date')
    batch_no = data.get('batch_no')
    
    if not all([location_id, date, batch_no]):
        return jsonify({"success": False, "message": "Location, Date, and Batch are required"})
    
    # In new schema, location_id IS already the location name (PETLocation)
    location_short = str(location_id).strip() if location_id else "UNKNOWN"
    print(f"[DEBUG] location_short: '{location_short}'")
    
    # Use static database name from config
    db_name = config.database_name
    
    print(f"[DEBUG] Using static Database name: '{db_name}'")
    
    os.environ["MONGO_URI"] = config.mongo_uri
    os.environ["DB_NAME"] = db_name
    os.environ["LOCATION_NAME"] = location_short
    
    # Generate PDF
    try:
        import pdfreport
        
        # Sanitize location name for filename
        loc_safe = "".join(c if c.isalnum() or c in "_-" else "_" for c in location_short)
        filename = f"{loc_safe}_batch_{batch_no}_report.pdf"
        
        # Ensure output folder exists
        output_folder = "pdf_reports"
        os.makedirs(output_folder, exist_ok=True)
        
        save_path = os.path.join(output_folder, filename)
        
        print(f"[INFO] Generating PDF: {save_path}")
        print(f"[INFO] Database: {db_name}")
        print(f"[INFO] Location: {location_short}, Batch: {batch_no}")
        
        # Generate the PDF
        pdfreport.make_pdf(batch_no, save_path, location_name=location_short)
        
        # Get file size
        file_size = os.path.getsize(save_path)
        file_size_mb = round(file_size / (1024 * 1024), 2)
        
        # Count BIBs and frames from the data
        report_data = pdfreport.build_report_data(batch_no)
        total_bibs = len(report_data)
        total_frames = sum(len(bib['items']) for bib in report_data)
        
        print(f"[OK] PDF generated: {filename} ({file_size_mb} MB)")
        print(f"[OK] Total BIBs: {total_bibs}, Total Frames: {total_frames}")
        
        return jsonify({
            "success": True,
            "message": f"PDF generated successfully: {filename}",
            "filename": filename,
            "file_path": save_path,
            "file_size": f"{file_size_mb} MB",
            "total_bibs": total_bibs,
            "total_frames": total_frames
        })
        
    except Exception as e:
        print(f"[ERROR] PDF generation failed: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            "success": False,
            "message": f"Error generating PDF: {str(e)}"
        })


@app.route('/download_pdf/<filename>')
def download_pdf(filename):
    """Download generated PDF file"""
    try:
        output_folder = "pdf_reports"
        file_path = os.path.join(output_folder, filename)
        
        if not os.path.exists(file_path):
            return "File not found", 404
        
        return send_file(
            file_path,
            mimetype='application/pdf',
            as_attachment=True,
            download_name=filename
        )
    except Exception as e:
        print(f"[ERROR] PDF download failed: {e}")
        return f"Error downloading PDF: {str(e)}", 500


@app.route('/generate_csv_report', methods=['POST'])
def generate_csv_report():
    """Generate CSV report for a batch"""
    data = request.json or {}
    
    location_id = data.get('location_id')
    date = data.get('date')
    batch_no = data.get('batch_no')
    
    if not all([location_id, date, batch_no]):
        return jsonify({"success": False, "message": "Location, Date, and Batch are required"})
    
    location_short = str(location_id).strip() if location_id else "UNKNOWN"
    db_name = config.database_name
    
    os.environ["MONGO_URI"] = config.mongo_uri
    os.environ["DB_NAME"] = db_name
    os.environ["LOCATION_NAME"] = location_short
    
    try:
        import pdfreport
        
        loc_safe = "".join(c if c.isalnum() or c in "_-" else "_" for c in location_short)
        filename = f"{loc_safe}_batch_{batch_no}_report.csv"
        
        output_folder = "pdf_reports"
        os.makedirs(output_folder, exist_ok=True)
        
        save_path = os.path.join(output_folder, filename)
        
        print(f"[INFO] Generating CSV: {save_path}")
        
        # Generate the CSV
        total_bibs = pdfreport.make_csv(batch_no, save_path, location_name=location_short, date=date)
        
        file_size = os.path.getsize(save_path)
        file_size_kb = round(file_size / 1024, 2)
        
        print(f"[OK] CSV generated: {filename} ({file_size_kb} KB)")
        
        return jsonify({
            "success": True,
            "message": f"CSV generated successfully: {filename}",
            "filename": filename,
            "file_size": f"{file_size_kb} KB",
            "total_bibs": total_bibs
        })
        
    except Exception as e:
        print(f"[ERROR] CSV generation failed: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            "success": False,
            "message": f"Error generating CSV: {str(e)}"
        })


@app.route('/download_csv/<filename>')
def download_csv(filename):
    """Download generated CSV file"""
    try:
        output_folder = "pdf_reports"
        file_path = os.path.join(output_folder, filename)
        
        if not os.path.exists(file_path):
            return "File not found", 404
        
        return send_file(
            file_path,
            mimetype='text/csv',
            as_attachment=True,
            download_name=filename
        )
    except Exception as e:
        print(f"[ERROR] CSV download failed: {e}")
        return f"Error downloading CSV: {str(e)}", 500


@app.route('/api/bib/<bib>')
def get_bib_images(bib):
    """Get images for a specific BIB number"""
    location_id = request.args.get("location_id")
    date = request.args.get("date")
    lapwise = request.args.get("lapwise", "false").lower() == "true"
    batch_no = request.args.get("batch_no", "").strip()
    
    if not location_id or not date:
        return jsonify([])
    
    try:
        # In new schema, location_id IS already the location name (PETLocation)
        location_name = str(location_id).strip() if location_id else None
        
        # Use dynamic database
        _, dynamic_face_col, _ = get_dynamic_database(location_id, date, location_name)
        
        # Build BIB variants
        bib_variants = []
        bib = str(bib).strip()
        if bib.isdigit():
            n = int(bib)
            bib_variants.extend([str(n), f"{n:03d}", f"{n:04d}", n])
        else:
            bib_variants.append(bib)
        
        # Build query filter
        query_filter = {"bib_number": {"$in": bib_variants}}
        
        # Add batch filter if provided (check both batch_no and batch fields, string + int)
        if batch_no:
            batch_variants = [batch_no]
            if batch_no.isdigit():
                batch_variants.append(int(batch_no))
            query_filter["$or"] = [
                {"batch_no": {"$in": batch_variants}},
                {"batch": {"$in": batch_variants}}
            ]
        
        # Add lapwise filter if requested
        if lapwise:
            query_filter["output"] = {"$in": ["S", "FB", "M"]}
        
        # Find all documents with this BIB number
        docs = dynamic_face_col.find(
            query_filter,
            {"image": 1, "timestamp": 1, "cctv_time": 1, "_id": 0}
        ).sort("timestamp", 1)
        
        images = []
        for d in docs:
            if "image" in d:
                ts_ms = d.get("timestamp") or d.get("cctv_time")
                images.append({
                    "image_id": str(d["image"]),
                    "timestamp_ms": ts_ms,
                    "timestamp_hms": format_time(ts_ms) if ts_ms else None
                })
        
        return jsonify(images)
    
    except Exception as e:
        print(f"❌ Error fetching BIB images: {e}")
        return jsonify([]), 500


@app.route('/api/batch_images')
def get_batch_images():
    """Get all images for a specific batch number (worst case check)"""
    location_id = request.args.get("location_id")
    date = request.args.get("date")
    batch_no = request.args.get("batch_no", "").strip()

    if not location_id or not date or not batch_no:
        return jsonify([])

    try:
        # In new schema, location_id IS already the location name (PETLocation)
        location_name = str(location_id).strip() if location_id else None

        _, dynamic_face_col, _ = get_dynamic_database(location_id, date, location_name)

        # Build batch variants (string + int) and check both field names
        batch_variants = [batch_no]
        if batch_no.isdigit():
            batch_variants.append(int(batch_no))
        
        docs = dynamic_face_col.find(
            {"$or": [
                {"batch_no": {"$in": batch_variants}},
                {"batch": {"$in": batch_variants}}
            ]},
            {"image": 1, "timestamp": 1, "cctv_time": 1, "bib_number": 1, "_id": 0}
        ).sort("timestamp", 1)

        images = []
        for d in docs:
            if "image" in d:
                ts_ms = d.get("timestamp") or d.get("cctv_time")
                images.append({
                    "image_id": str(d["image"]),
                    "timestamp_ms": ts_ms,
                    "timestamp_hms": format_time(ts_ms) if ts_ms else None,
                    "bib_number": d.get("bib_number", "-")
                })

        return jsonify(images)

    except Exception as e:
        print(f"❌ Error fetching batch images: {e}")
        return jsonify([]), 500


@app.route('/api/bib/<bib>/pdf')
def get_bib_pdf(bib):
    """Generate and return a PDF containing all images for a specific BIB number"""
    location_id = request.args.get("location_id")
    date = request.args.get("date")
    lapwise = request.args.get("lapwise", "false").lower() == "true"
    
    if not location_id or not date:
        return "Location and date required", 400
        
    try:
        from PIL import Image
        import io
        from flask import send_file
        
        # In new schema, location_id IS already the location name (PETLocation)
        location_name = location_id
                
        # Get dynamic database
        _, dynamic_face_col, working_fs = get_dynamic_database(location_id, date, location_name)
        
        bib_variants = []
        bib = str(bib).strip()
        if bib.isdigit():
            n = int(bib)
            bib_variants.extend([str(n), f"{n:03d}", f"{n:04d}", n])
        else:
            bib_variants.append(bib)
            
        query_filter = {"bib_number": {"$in": bib_variants}}
        if lapwise:
            query_filter["output"] = {"$in": ["S", "FB", "M"]}
            
        docs = dynamic_face_col.find(
            query_filter, 
            {"image": 1, "timestamp": 1, "cctv_time": 1, "Lap": 1, "_id": 0}
        ).sort("timestamp", 1)
        
        pil_images = []
        
        for d in docs:
            if "image" in d:
                try:
                    file_data = working_fs.get(ObjectId(str(d["image"]))).read()
                    img = Image.open(io.BytesIO(file_data))
                    
                    # Convert to RGB (required for PDF saving)
                    if img.mode != 'RGB':
                        img = img.convert('RGB')
                        
                    pil_images.append(img)
                except Exception as img_e:
                    print(f"Error loading image {d['image']}: {img_e}")
                    
        if not pil_images:
            return "No images found for this BIB", 404
            
        pdf_bytes = io.BytesIO()
        pil_images[0].save(
            pdf_bytes, 'PDF', resolution=100.0, save_all=True, append_images=pil_images[1:]
        )
        pdf_bytes.seek(0)
        
        return send_file(
            pdf_bytes,
            mimetype='application/pdf',
            as_attachment=True,
            download_name=f"BIB_{bib}_{date}.pdf"
        )
        
    except Exception as e:
        print(f"❌ Error generating PDF: {e}")
        return "Internal Server Error", 500



@app.route('/api/image/<location_id>/<date>/<image_id>')
def get_bib_image(location_id, date, image_id):
    """Serve image from GridFS"""
    try:
        from gridfs import GridFS
        from bson import ObjectId
        
        # 1. Try if location_id starts with a known likely prefix or is exactly a database
        # This handles cases where the full DB name was passed as location_id
        db_names = db_manager.mongo_client.list_database_names()
        
        working_db = None
        if location_id in db_names:
            working_db = db_manager.mongo_client[location_id]
        else:
            # 2. Use smart scanner if direct match failed
            working_db, _, _ = get_database_for_location(location_id, date)
            
        if working_db is None:
            return "Database not found", 404
            
        working_fs = GridFS(working_db, config.gridfs_bucket)
        file = working_fs.get(ObjectId(image_id))
        img_data = file.read()
        
        from flask import send_file
        import io
        return send_file(io.BytesIO(img_data), mimetype="image/jpeg")
    except Exception as e:
        print(f"❌ Error serving image: {e}")
        return f"Image not found: {e}", 404


# ==================== DATABASE LISTING ROUTE ====================
@app.route('/api/get_databases', methods=['GET'])
def get_databases():
    """Get list of available MongoDB databases for a specific date"""
    date = request.args.get('date')
    
    if not date:
        return jsonify({"success": False, "message": "Date parameter required"})
    
    try:
        # Format date for database name matching
        date_formatted = date.replace('-', '_')
        
        # Get all databases
        all_dbs = db_manager.mongo_client.list_database_names()
        
        # Filter databases that match the date
        matching_dbs = []
        for db_name in all_dbs:
            # Skip system databases
            if db_name in ['admin', 'config', 'local', 'Users']:
                continue
            
            # Check if database name contains the date
            if date_formatted in db_name:
                # Get document count
                try:
                    test_db = db_manager.mongo_client[db_name]
                    count = test_db[config.face_recognition_tablename].count_documents({})
                    matching_dbs.append({
                        "name": db_name,
                        "count": count
                    })
                except:
                    matching_dbs.append({
                        "name": db_name,
                        "count": 0
                    })
        
        # Sort by name
        matching_dbs.sort(key=lambda x: x['name'])
        
        return jsonify({
            "success": True,
            "databases": matching_dbs
        })
        
    except Exception as e:
        print(f"❌ Error getting databases: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            "success": False,
            "message": f"Error: {str(e)}"
        })


# ==================== TIMESTAMP CONFIGURATION ROUTES ====================
@app.route('/api/get_timestamp_config', methods=['GET'])
def get_timestamp_config():
    """Get current timestamp configuration"""
    try:
        config_data = load_timestamp_config()
        return jsonify({
            "success": True,
            "config": config_data
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "message": str(e)
        }), 500


@app.route('/api/set_timestamp_config', methods=['POST'])
def set_timestamp_config():
    """Set timestamp configuration"""
    try:
        data = request.json or {}
        use_ocr = data.get('use_ocr_timestamp', True)
        start_time = data.get('video_start_time', '10:00:00')
        
        # Validate start_time format (HH:MM:SS)
        try:
            datetime.strptime(start_time, '%H:%M:%S')
        except ValueError:
            return jsonify({
                "success": False,
                "message": "Invalid time format. Use HH:MM:SS (e.g., 10:00:00)"
            }), 400
        
        config_data = save_timestamp_config(use_ocr, start_time)
        
        return jsonify({
            "success": True,
            "message": "Timestamp configuration saved successfully",
            "config": config_data
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "message": str(e)
        }), 500


# ==================== REGION CONFIGURATION ROUTES (MUMBAI MODE) ====================
@app.route('/api/get_region_config', methods=['GET'])
def get_region_config():
    """Get current region configuration"""
    try:
        config_data = load_region_config()
        return jsonify({
            "success": True,
            "config": config_data
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "message": str(e)
        }), 500


@app.route('/api/set_region_config', methods=['POST'])
def set_region_config():
    """Set region configuration (Mumbai Mode)"""
    try:
        data = request.json or {}
        mumbai_mode = data.get('mumbai_mode', False)
        
        config_data = save_region_config(mumbai_mode)
        
        region_name = "Maharashtra" if mumbai_mode else "Rajasthan"
        
        return jsonify({
            "success": True,
            "message": f"Region switched to {region_name}",
            "config": config_data,
            "reload_required": True  # Signal frontend to reload
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "message": str(e)
        }), 500


@app.route('/api/mumbai_download_status', methods=['GET'])
def mumbai_download_status():
    """Get Mumbai Mode download status"""
    try:
        from face_bib_detector import load_download_tracker, load_region_config
        
        region_config = load_region_config()
        if not region_config.get("mumbai_mode", False):
            return jsonify({
                "success": True,
                "active": False,
                "message": "Mumbai Mode is not active"
            })
        
        # Get petdate from request or use default
        petdate = request.args.get('petdate', datetime.now().strftime('%Y-%m-%d'))
        tracker = load_download_tracker(petdate)
        
        return jsonify({
            "success": True,
            "active": True,
            "tracker": tracker
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "message": str(e)
        }), 500


@app.route('/api/mumbai_download_now', methods=['POST'])
def mumbai_download_now():
    """Manually trigger Mumbai Mode download"""
    try:
        from face_bib_detector import download_next_batch_mumbai, load_region_config
        
        region_config = load_region_config()
        if not region_config.get("mumbai_mode", False):
            return jsonify({
                "success": False,
                "message": "Mumbai Mode is not active"
            }), 400
        
        data = request.json or {}
        venue = data.get('venue', 1)
        date = data.get('date', datetime.now().strftime('%Y-%m-%d'))
        batch_size = data.get('batch_size', 50)
        batch_list = data.get('batch_list', None)  # Optional batch filter
        
        # Create save directory
        save_dir = os.path.join("static", "registrations", date)
        
        # Download next batch with optional batch filter
        downloaded = download_next_batch_mumbai(venue, date, save_dir, batch_list, batch_size)
        
        return jsonify({
            "success": True,
            "message": f"Downloaded {downloaded} new images",
            "downloaded": downloaded
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "message": str(e)
        }), 500


# ==================== AUTOMATED PIPELINE ROUTES ====================
@app.route('/automated_pipeline')
def automated_pipeline_page():
    """Render Automated Pipeline page"""
    dropdown_data = get_dropdown_data()
    return render_template('automated_pipeline.html', dropdown_data=dropdown_data)


@app.route('/run_automated_pipeline', methods=['POST'])
def run_automated_pipeline():
    """Start the automated pipeline"""
    data = request.json or {}
    
    location_id = data.get('location_id')
    date = data.get('date')
    rtsp_url = data.get('rtsp_url')
    batch_list = data.get('batches', [])
    
    if not all([location_id, date, rtsp_url, batch_list]):
        return jsonify({
            "success": False, 
            "message": "Location, Date, RTSP URL, and Batches are required"
        }), 400
    
    try:
        # In new schema, location_id IS already the location name (PETLocation)
        location_name = str(location_id).strip() if location_id else None
        
        # Build command for automated pipeline
        script_path = "automated_pipeline.py"
        if not os.path.exists(script_path):
            return jsonify({
                "success": False, 
                "message": "automated_pipeline.py not found"
            }), 404
        
        batches_str = ",".join(map(str, batch_list))
        cmd = [
            sys.executable,
            script_path,
            "--location_id", str(location_id),
            "--date", date,
            "--rtsp", rtsp_url,
            "--batches", batches_str
        ]
        
        if location_name:
            cmd.extend(["--location_name", location_name])
        
        # Start the automated pipeline
        if os.name == "nt":
            process = subprocess.Popen(['start', 'cmd', '/k'] + cmd, shell=True)
        else:
            process = subprocess.Popen(["gnome-terminal", "--"] + cmd)
        
        return jsonify({
            "success": True,
            "message": f"Automated pipeline started: {location_name or location_id} | {date} | Batches: {batches_str}",
            "process_id": process.pid if hasattr(process, 'pid') else None
        })
        
    except Exception as e:
        print(f"Failed to start automated pipeline: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            "success": False, 
            "message": f"Could not start automated pipeline: {str(e)}"
        }), 500


@app.route('/api/pipeline_status/<location_id>/<date>')
def get_pipeline_status(location_id, date):
    """Get pipeline status from JSON file"""
    try:
        status_file = f"pipeline_status_{location_id}_{date.replace('-', '_')}.json"
        
        if not os.path.exists(status_file):
            return jsonify({
                "success": False,
                "message": "Pipeline status not found"
            }), 404
        
        with open(status_file, 'r') as f:
            status_data = json.load(f)
        
        return jsonify({
            "success": True,
            "status": status_data
        })
        
    except Exception as e:
        return jsonify({
            "success": False,
            "message": str(e)
        }), 500


@app.route('/start_streams_with_auto_queue', methods=['POST'])
def start_streams_with_auto_queue():
    """Launch Face + BIB Detector streams"""
    try:
        data = request.json or {}
        streams = data.get('streams', [])
        results = []

        for i, stream_cfg in enumerate(streams, 1):
            cam_id = f"cam{stream_cfg.get('id', i)}"
            base_rtsp = (stream_cfg.get('base_rtsp_url') or '').strip()
            begin_time = stream_cfg.get('begin_time')
            end_time = stream_cfg.get('end_time')
            venue = (stream_cfg.get('venue') or '').strip()
            venue_name = (stream_cfg.get('venue_name') or '').strip()
            date = (stream_cfg.get('date') or '').strip()
            batch_list = stream_cfg.get("batch_no", [])
            display = stream_cfg.get('display', False)
            gpu_id = stream_cfg.get('gpu_id', 0)

            if not (base_rtsp and begin_time and end_time):
                results.append({"cam_id": cam_id, "success": False, "message": "Missing required fields (RTSP URL, Begin/End time)"})
                continue

            if not batch_list:
                results.append({"cam_id": cam_id, "success": False, "message": "No batches selected"})
                continue

            # Use venue_name from UI, fallback to venue (PETLocation is already the name)
            location_name = venue_name
            if not location_name and venue:
                location_name = venue  # In new schema, venue IS the location name (PETLocation)

            if venue and date:
                try:
                    get_dynamic_database(venue, date, location_name)
                except Exception as db_err:
                    print(f"[WARN] Dynamic database error (non-fatal): {db_err}")

            # Safe parsing of datetime-local input
            begin_str = datetime.strptime(begin_time[:16], "%Y-%m-%dT%H:%M").strftime("%Y%m%dT%H%M%S")
            end_str   = datetime.strptime(end_time[:16],   "%Y-%m-%dT%H:%M").strftime("%Y%m%dT%H%M%S")

            if "?" in base_rtsp:
                full_rtsp = f"{base_rtsp}&beginTime={begin_str}&endTime={end_str}"
            else:
                full_rtsp = f"{base_rtsp}?playBackMode=1&beginTime={begin_str}&endTime={end_str}"

            combined_script = "face_bib_detector.py"
            if not os.path.exists(combined_script):
                results.append({"cam_id": cam_id, "success": False, "message": "Combined detector script not found"})
                continue

            python_exe = sys.executable
            launched_processes = []

            for batch_no in batch_list:
                cmd = [
                    python_exe, combined_script,
                    "--cam_id", f"{cam_id}_batch_{batch_no}",
                    "--rtsp", full_rtsp,
                    "--gpu_id", str(gpu_id),
                    "--batch_no", str(batch_no)
                ]
                if venue:         cmd += ["--venue",      venue]
                if location_name: cmd += ["--venue_name", location_name]
                if date:          cmd += ["--date",       date]
                if display:       cmd.append("--display")

                try:
                    if os.name == "nt":
                        # Write RTSP URL to temp file to avoid command-line escaping issues
                        bat_dir = os.path.join(os.path.dirname(__file__) or '.', 'launch_scripts')
                        os.makedirs(bat_dir, exist_ok=True)
                        bat_file = os.path.join(bat_dir, f"run_{cam_id}_batch_{batch_no}.bat")
                        rtsp_file = os.path.join(bat_dir, f"rtsp_{cam_id}_batch_{batch_no}.txt")
                        
                        # Write RTSP URL to temp file (raw, no encoding)
                        with open(rtsp_file, 'w', encoding='utf-8') as f:
                            f.write(full_rtsp)
                        
                        # Build command using temp file instead of direct URL
                        cmd_file = [
                            python_exe, combined_script,
                            "--cam_id", f"{cam_id}_batch_{batch_no}",
                            "--rtsp_file", rtsp_file,
                            "--gpu_id", str(gpu_id),
                            "--batch_no", str(batch_no)
                        ]
                        if venue:         cmd_file += ["--venue",      venue]
                        if location_name: cmd_file += ["--venue_name", location_name]
                        if date:          cmd_file += ["--date",       date]
                        if display:       cmd_file.append("--display")
                        
                        # Quote arguments with spaces or special chars
                        def quote_for_bat(arg):
                            if ' ' in arg or '&' in arg or '|' in arg or '<' in arg or '>' in arg:
                                return f'"{arg}"'
                            return arg
                        
                        cmd_quoted = [quote_for_bat(a) for a in cmd_file]
                        
                        # Create .bat with cd to project dir first
                        project_dir = os.path.dirname(__file__) or '.'
                        with open(bat_file, 'w') as bf:
                            bf.write('@echo off\n')
                            bf.write(f'cd /d "{os.path.abspath(project_dir)}"\n')
                            bf.write(' '.join(cmd_quoted) + '\n')
                            bf.write('echo.\necho Process exited with code %errorlevel%\n')
                            bf.write('pause\n')
                        
                        process = subprocess.Popen(
                            bat_file,
                            creationflags=subprocess.CREATE_NEW_CONSOLE
                        )
                    else:
                        process = subprocess.Popen(["gnome-terminal", "--"] + cmd)

                    print(f"✅ Started Live Detection for Batch {batch_no}: PID {process.pid}")
                    launched_processes.append((f"Live Detection Batch {batch_no}", process.pid))

                except Exception as exc:
                    print(f"❌ Failed to start Live Detection for Batch {batch_no}: {exc}")

            success = len(launched_processes) > 0
            message = (
                ", ".join([f"{name} (PID: {pid})" for name, pid in launched_processes])
                if launched_processes else "Failed to start any processes"
            )

            results.append({
                "cam_id": cam_id,
                "success": success,
                "message": message,
                "batches": batch_list,
                "processes": launched_processes,
                "engines": [name for name, _ in launched_processes] if launched_processes else []
            })

        return jsonify({"results": results})

    except Exception as e:
        print(f"❌ start_streams_with_auto_queue error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"results": [{"cam_id": "unknown", "success": False, "message": f"Server error: {str(e)}"}]}), 500


# ============================================================
# DATABASE CONFIGURATION PAGE ROUTES
# ============================================================

@app.route('/db-config', methods=['GET', 'POST'])
def db_config_page():
    """Database configuration page - allows editing mongodb_config.properties"""
    from datetime import datetime
    import re
    
    # Use absolute path so save always targets the correct file
    # regardless of Flask's working directory
    config_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mongodb_config.properties")
    message = None
    message_type = None
    
    # Load current config values
    current_config = {}
    if os.path.exists(config_file):
        with open(config_file, encoding="utf-8", errors="ignore") as f:
            for line in f:
                if "=" in line and not line.strip().startswith("#"):
                    name, value = line.split("=", 1)
                    current_config[name.strip()] = value.strip()
    
    # Get base DB name (remove date suffix)
    base_db_name = current_config.get("mongo_database_name", "face_recognition")
    base_db_name = re.sub(r'_\d{4}_\d{2}_\d{2}$', '', base_db_name)
    
    # Get current effective date
    from config import get_effective_date
    effective_date = get_effective_date()
    auto_date = not os.environ.get('PET_DATE')
    
    if request.method == 'POST':
        try:
            # Read the new values from form
            form_data = request.form
            
            # Build new config content
            new_config_lines = ["# MongoDB Configuration"]
            
            # MongoDB settings
            mongo_uri = form_data.get('mongo_uri', current_config.get('mongo_uri', 'mongodb://localhost:27017/'))
            new_config_lines.append(f"mongo_uri={mongo_uri}")
            
            # Handle database name - use base name, config.py will add date
            mongo_db_base = form_data.get('mongo_database_name', base_db_name)
            new_config_lines.append(f"mongo_database_name={mongo_db_base}")
            
            face_table = form_data.get('face_recognition_tablename', current_config.get('face_recognition_tablename', 'face_recognition_results'))
            new_config_lines.append(f"face_recognition_tablename={face_table}")
            
            face_not_detected = current_config.get('face_not_detected_tablename', 'face_not_detected')
            new_config_lines.append(f"face_not_detected_tablename={face_not_detected}")
            
            # MySQL settings
            new_config_lines.append("")
            new_config_lines.append("# MySQL Configuration")
            
            mysql_host = form_data.get('mysql_host', current_config.get('mysql_host', '10.10.10.20'))
            new_config_lines.append(f"mysql_host={mysql_host}")
            
            mysql_user = form_data.get('mysql_user', current_config.get('mysql_user', ''))
            new_config_lines.append(f"mysql_user={mysql_user}")
            
            mysql_pass = form_data.get('mysql_password', current_config.get('mysql_password', ''))
            new_config_lines.append(f"mysql_password={mysql_pass}")
            
            mysql_db = form_data.get('mysql_db', current_config.get('mysql_db', ''))
            new_config_lines.append(f"mysql_db={mysql_db}")
            
            mysql_port = form_data.get('mysql_port', current_config.get('mysql_port', '3306'))
            new_config_lines.append(f"mysql_port={mysql_port}")
            
            # Event settings
            new_config_lines.append("")
            new_config_lines.append("# Event Configuration (Optional)")
            
            pet_location = form_data.get('pet_location_id', current_config.get('pet_location_id', '1'))
            new_config_lines.append(f"pet_location_id={pet_location}")
            
            petdates = form_data.get('petdates', current_config.get('petdates', effective_date))
            new_config_lines.append(f"petdates={petdates}")
            
            # Write to file
            with open(config_file, 'w', encoding="utf-8") as f:
                f.write('\n'.join(new_config_lines) + '\n')
            
            # Handle auto date checkbox and custom date
            auto_date_checked = form_data.get('auto_date') == 'on'
            custom_date = form_data.get('custom_date', effective_date)
            
            if auto_date_checked:
                # Remove PET_DATE environment variable to use auto date
                if 'PET_DATE' in os.environ:
                    del os.environ['PET_DATE']
            else:
                # Set custom date
                os.environ['PET_DATE'] = custom_date
            
            message = "Configuration saved successfully! The new settings will take effect immediately."
            message_type = "success"
            
            # Reload config to get updated values
            config.reload()
            
            # Update values for display
            effective_date = get_effective_date()
            auto_date = not os.environ.get('PET_DATE')
            
        except Exception as e:
            message = f"Error saving configuration: {str(e)}"
            message_type = "error"
    
    # Prepare template data
    today = datetime.now().strftime('%Y-%m-%d')
    
    # Calculate preview database name
    date_obj = datetime.strptime(effective_date, '%Y-%m-%d')
    formatted_date = date_obj.strftime('%Y_%m_%d')
    preview_db_name = f"{base_db_name}_{formatted_date}"
    
    template_config = {
        'mongo_uri': current_config.get('mongo_uri', 'mongodb://localhost:27017/'),
        'base_db_name': base_db_name,
        'face_recognition_tablename': current_config.get('face_recognition_tablename', 'face_recognition_results'),
        'mysql_host': current_config.get('mysql_host', ''),
        'mysql_port': current_config.get('mysql_port', '3306'),
        'mysql_user': current_config.get('mysql_user', ''),
        'mysql_password': current_config.get('mysql_password', ''),
        'mysql_db': current_config.get('mysql_db', ''),
        'pet_location_id': current_config.get('pet_location_id', '1'),
        'petdates': current_config.get('petdates', effective_date),
    }
    
    return render_template('db_config.html',
        message=message,
        message_type=message_type,
        config=template_config,
        current_db=config.database_name,
        current_date=effective_date,
        date_mode="AUTO" if auto_date else "CUSTOM",
        auto_date=auto_date,
        custom_date=os.environ.get('PET_DATE', effective_date),
        today=today,
        preview_db_name=preview_db_name
    )


# ============================================================

if __name__ == "__main__":
    print("🚀 Starting Flask Application...")
    print(f"📍 Using config file: {os.path.abspath(config_file)}")
    print("🔧 Mode: Production (debug disabled to prevent socket errors)")
    print("🌐 Access at: http://127.0.0.1:9005")
    print("=" * 60)
    
    try:
        # Disable all Flask development features that can cause socket issues
        app.run(
            host="127.0.0.1", 
            port=9005, 
            debug=False,  # Disable debug mode completely
            use_reloader=False,  # Disable auto-reloader
            threaded=True  # Use threaded mode for better stability
        )
    except KeyboardInterrupt:
        print("\n⚠️  Application stopped by user (Ctrl+C)")
    except Exception as e:
        print(f"❌ Flask startup error: {e}")
        print("💡 Try running with: python app.py")
        import traceback
        traceback.print_exc()
    finally:
        print("\n" + "=" * 60)
        print("Application has stopped.")
        print("Press any key to close this window...")
        try:
            input()
        except:
            import time
            time.sleep(5)