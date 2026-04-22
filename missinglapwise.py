import pymysql, time, os, pymongo
from datetime import datetime
from multiprocessing import Pool, cpu_count
import logging
from config import config, get_effective_date, format_database_name

# Configure minimal logging
logging.basicConfig(level=logging.INFO, format='%(message)s')

# ------------------ Config ------------------
# Use config.py which properly handles date suffixes on database names
keys = config.keys  # For backward compatibility with existing code

effective_date = get_effective_date()  # YYYY-MM-DD format

lapnames_list = ['Timestart', 'Lap_1', 'Lap_2', 'Lap_3', 'Lap_4','Lap_5', 'Lap_6', 'Lap_7', 'Lap_8','Lap_9', 'Lap_10', 'Lap_11', 'Lap_12','Lap_13', 'Lap_14', 'Lap_15']

# Environment variables sent from app.py
PET_LOCATION_ID = os.getenv('PET_LOCATION_ID')
PET_DATE = os.getenv('PET_DATE')
SELECTED_BATCHES = os.getenv('SELECTED_BATCHES', '')

# Parse selected batches
selected_batches_list = [b.strip() for b in SELECTED_BATCHES.split(',') if b.strip()]
if selected_batches_list:
    print(f"✅ Filtering for batches: {selected_batches_list}")
else:
    print(f"⚠️ No batch filter applied - will process ALL batches")

# Counters for statistics
stats = {
    "total_processed": 0,
    "matched": 0,
    "no_match": 0,
    "missing_data": 0,
    "db_errors": 0
}

# Global MySQL connection for worker process
worker_mysql_conn = None

# Worker initializer - creates persistent MySQL connection per process
def worker_init():
    global worker_mysql_conn
    try:
        worker_mysql_conn = pymysql.connect(
            host=config.mysql_host,
            port=config.mysql_port,
            user=config.mysql_user,
            password=config.mysql_password,
            database=config.mysql_db,
            connect_timeout=30,
            read_timeout=30,
            write_timeout=30,
            autocommit=True
        )
    except Exception as e:
        logging.error(f"Worker init failed: {e}")
        worker_mysql_conn = None

# Worker cleanup - closes MySQL connection
def worker_cleanup():
    global worker_mysql_conn
    if worker_mysql_conn:
        try:
            worker_mysql_conn.close()
        except:
            pass
        worker_mysql_conn = None

# ------------------ MySQL Fetch ------------------
def fetching(bib_number, petdate, pet_location_short, batch_no=None):
    """Fetch lap times from MySQL using persistent worker connection"""
    global worker_mysql_conn
    try:
        # Reconnect if connection is lost
        if worker_mysql_conn is None:
            worker_init()

        with worker_mysql_conn.cursor() as cursor:
            # Bihar DB: results table uses lowercase column names
            # petdate stored as DD-MM-YYYY, petshift stores Group A/B/C/D
            query = """
                SELECT
                    rollno,
                    petshift,
                    TimeStart,
                    Time1, Time2, Time3, Time4, Time5, Time6, Time7,
                    Time8, Time9, Time10, Time11, Time12, Time13, Time14,
                    Time15, Time16, Time17, Time18,
                    petdate,
                    petlocation
                FROM results
                WHERE petdate = %s
                AND bib = %s
                AND petlocation = %s
            """

            params = []
            # Convert YYYY-MM-DD → DD-MM-YYYY (Bihar DB format)
            try:
                formatted_date = datetime.strptime(petdate, "%Y-%m-%d").strftime("%d-%m-%Y")
            except:
                formatted_date = petdate
            params.extend([formatted_date, bib_number, pet_location_short])

            # Batch filter: System rigorously now binds batch_no to runsession (integer) to mirror UI Analytics perfectly
            if batch_no is not None:
                query += " AND runsession = %s"
                params.append(batch_no)

            cursor.execute(query, params)
            data = cursor.fetchall()
        return data
    except Exception as e:
        logging.error(f'MySQL error: {e}')
        # Try to reconnect on error
        try:
            worker_mysql_conn.close()
        except:
            pass
        worker_mysql_conn = None
        return []

def process_record(record):
    """Process a single record - optimized for speed with minimal logging"""
    local_stats = {"matched": 0, "no_match": 0, "missing_data": 0, "db_errors": 0}
    try:
        bib_number = record.get('bib_number')
        cctv_time_raw = record.get('ocr_timestamp_ms') or record.get('timestamp')

        # Missing data check
        if not cctv_time_raw or not bib_number:
            local_stats["missing_data"] += 1
            return {"_id": record['_id'], "fetch_flag": 1, "local_stats": local_stats}

        timestamp = int(cctv_time_raw)
        pet_date_raw = record.get('pet_date', PET_DATE)
        batch_no = record.get('batch_no')

        # Date format normalization
        if '-' in pet_date_raw and len(pet_date_raw.split('-')[0]) == 4:
            petdate = pet_date_raw
        else:
            try:
                petdate = datetime.strptime(pet_date_raw, '%d-%m-%Y').strftime('%Y-%m-%d')
            except:
                petdate = pet_date_raw

        # Fetch from MySQL using persistent connection
        data = fetching(bib_number, petdate, PET_LOCATION_ID, batch_no)

        if not data:
            local_stats["no_match"] += 1
            return {"_id": record['_id'], "fetch_flag": 1, "local_stats": local_stats}

        # Extract lap times (columns 2 to 20 based on SELECT)
        lap_times = []
        for idx, x in enumerate(data[0][2:21]):  # TimeStart through Time18
            if x is not None:
                try:
                    lap_times.append(int(x))
                except (ValueError, TypeError):
                    pass

        if not lap_times:
            local_stats["no_match"] += 1
            return {"_id": record['_id'], "fetch_flag": 1, "local_stats": local_stats}

        # Find matching lap using optimized search
        lap_index = next((i for i, lap_time in enumerate(lap_times) if abs(timestamp - lap_time) <= 3000), None)

        if lap_index is not None and lap_index < len(lapnames_list):
            matched_lap = lapnames_list[lap_index]
            local_stats["matched"] += 1

            return {
                "_id": record['_id'],
                "Lap": matched_lap,
                "bib_detection_flag": 1,
                "output": 'FB' if (record.get('face_recognized_flag') == 1 and record.get('bib_detection_flag') == 1) else ('M' if record.get('face_recognized_flag') == 1 else 'S'),
                "final_verified_bib": bib_number,
                "rollno": data[0][0],
                "batch_no": int(batch_no) if str(batch_no).isdigit() else batch_no,
                "fetch_flag": 1,
                "operator_timestamp": timestamp,
                "manual_bib_fetch_flag": 1,
                "local_stats": local_stats
            }
        else:
            local_stats["no_match"] += 1
            return {"_id": record['_id'], "fetch_flag": 1, "local_stats": local_stats}

    except Exception as e:
        logging.error(f"Error processing record: {e}")
        local_stats["db_errors"] += 1
        return {"_id": record['_id'], "fetch_flag": 1, "local_stats": local_stats}

# ------------------ Main Loop ------------------
def main():
    """
    OPTIMIZATION RECOMMENDATIONS FOR MONGODB:
    ==========================================
    Create these indexes on your MongoDB collection for optimal performance:

    db.face_recognition_results.createIndex({"fetch_flag": 1, "output": 1, "camera_id": 1, "batch_no": 1})
    db.face_recognition_results.createIndex({"batch_no": 1, "fetch_flag": 1})
    db.face_recognition_results.createIndex({"bib_number": 1, "pet_date": 1})

    For MySQL results table:
    CREATE INDEX idx_bib_date_loc ON results(bib, petdate, petlocation);
    CREATE INDEX idx_runsession ON results(runsession);
    """

    if not PET_LOCATION_ID or not PET_DATE:
        logging.error("PET_LOCATION_ID and PET_DATE must be set by environment vars!")
        import sys
        sys.exit(1)

    # Get database name with date suffix first
    db_name = config.database_name  # This includes the date suffix (e.g., Bihar_begusrai_2026_04_20)
    mongo_uri = config.mongo_uri
    myclient = pymongo.MongoClient(mongo_uri)

    logging.info("="*60)
    logging.info("LAPWISE PROCESSOR STARTING (OPTIMIZED)")
    logging.info("="*60)
    logging.info(f"Database: {db_name}")
    logging.info(f"Location ID: {PET_LOCATION_ID}")
    logging.info(f"Date: {PET_DATE}")
    logging.info(f"Selected Batches: {selected_batches_list if selected_batches_list else 'ALL'}")
    logging.info("="*60)
    
    mydb = myclient[db_name]
    mycol = mydb[config.face_recognition_tablename]

    # Connection details (hidden for clean output)

    # Get initial count of records to process
    initial_query = {
        "$and": [
            {"$or": [
                {"fetch_flag": None},
                {"fetch_flag": {"$exists": False}}
            ]},
            {"$or": [
                {"output": {"$nin": ["F", "FB", "S", "M"]}},
                {"output": {"$exists": False}}
            ]}
        ],
        "camera_id": {"$ne": "framecut"},
        "pet_date": effective_date  # YYYY-MM-DD format (2026-04-20)
    }

    if selected_batches_list:
        batch_numbers = []
        for b in selected_batches_list:
            try:
                batch_numbers.append(int(b))
                batch_numbers.append(str(b))
            except ValueError:
                if b not in batch_numbers:
                    batch_numbers.append(b)
        initial_query["batch_no"] = {"$in": batch_numbers}
    
    # Check total docs in collection
    total_docs = mycol.count_documents({})
    logging.info(f"Total documents in collection: {total_docs}")
    
    # Check docs with matching batch only
    if selected_batches_list:
        batch_only_count = mycol.count_documents({"batch_no": {"$in": batch_numbers}})
        logging.info(f"Documents with matching batch_no: {batch_only_count}")
    
    # Check docs with matching date
    date_count = mycol.count_documents({"pet_date": effective_date})
    logging.info(f"Documents with pet_date={effective_date}: {date_count}")
    
    total_pending = mycol.count_documents(initial_query)
    logging.info(f"Total pending records: {total_pending}")

    # Optimized batch size and worker count
    BATCH_SIZE = 2000  # Increased from 500 for better throughput
    NUM_WORKERS = min(cpu_count(), 16)  # Use up to 16 workers
    logging.info(f"Using {NUM_WORKERS} workers, batch size: {BATCH_SIZE}")

    while True:
        query_filter = {
            "$and": [
                {"$or": [
                    {"fetch_flag": None},
                    {"fetch_flag": {"$exists": False}}
                ]},
                {"$or": [
                    {"output": {"$nin": ["F", "FB", "S", "M"]}},
                    {"output": {"$exists": False}}
                ]}
            ],
            "camera_id": {"$ne": "framecut"},
            "pet_date": effective_date  # YYYY-MM-DD format (2026-04-20)
        }

        if selected_batches_list:
            batch_numbers = []
            for b in selected_batches_list:
                try:
                    batch_numbers.append(int(b))
                    batch_numbers.append(str(b))
                except ValueError:
                    if b not in batch_numbers:
                        batch_numbers.append(b)
            query_filter["batch_no"] = {"$in": batch_numbers}

        records = list(mycol.find(
            query_filter,
            {'_id': 1, 'bib_number': 1, 'timestamp': 1, 'ocr_timestamp_ms': 1, 'Lap': 1,
             'bib_detection_flag': 1, 'output': 1, 'final_verified_bib': 1, 'fetch_flag': 1,
             'pet_date': 1, 'batch_no': 1}
        ).limit(BATCH_SIZE))

        count = len(records)

        if count == 0:
            logging.info("="*60)
            logging.info("PROCESSING COMPLETE")
            logging.info("="*60)
            logging.info(f"Matched: {stats['matched']}")
            logging.info(f"No match: {stats['no_match']}")
            logging.info(f"Missing data: {stats['missing_data']}")
            logging.info(f"DB errors: {stats['db_errors']}")
            logging.info(f"Total processed: {stats['total_processed']}")
            logging.info("="*60)
            logging.info("No more records. Exiting...")
            break

        logging.info(f"Processing {count} records with {NUM_WORKERS} workers...")

        # Use imap_unordered for faster processing (no ordering overhead)
        with Pool(processes=NUM_WORKERS, initializer=worker_init) as pool:
            results = list(pool.imap_unordered(process_record, records))

        # Aggregate results and build bulk operations
        bulk_ops = []
        for res in results:
            _id = res.pop('_id')
            local_stats = res.pop('local_stats', {"matched": 0, "no_match": 0, "missing_data": 0, "db_errors": 0})
            bulk_ops.append(pymongo.UpdateOne({"_id": _id}, {"$set": res}))
            stats["total_processed"] += 1
            stats["matched"] += local_stats["matched"]
            stats["no_match"] += local_stats["no_match"]
            stats["missing_data"] += local_stats["missing_data"]
            stats["db_errors"] += local_stats["db_errors"]

        if bulk_ops:
            # Use unordered bulk writes for faster performance
            result = mycol.bulk_write(bulk_ops, ordered=False)
            logging.info(f"Updated {result.modified_count} records")

            # Periodic progress logging (every batch)
            logging.info(f"Stats - Matched: {stats['matched']}, No match: {stats['no_match']}, "
                        f"Processed: {stats['total_processed']}")
            if total_pending > 0:
                remaining = total_pending - stats['total_processed']
                if remaining > 0:
                    progress = (stats['total_processed'] / total_pending) * 100
                    logging.info(f"Progress: {progress:.1f}% ({remaining} remaining)")

        time.sleep(2)  # Brief pause between batches

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logging.info("\nProcess interrupted by user!")
        logging.info(f"FINAL STATISTICS:")
        logging.info(f"Matched: {stats['matched']}")
        logging.info(f"No match: {stats['no_match']}")
        logging.info(f"Missing data: {stats['missing_data']}")
        logging.info(f"DB errors: {stats['db_errors']}")
        logging.info(f"Total processed: {stats['total_processed']}")
        logging.info("Shutting down...")