"""
Output F Records Management Module
Handles counting and deleting records with output='F' from MongoDB
"""

from flask import Blueprint, render_template, request, jsonify
from pymongo import MongoClient
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import config
from db_manager import db_manager

# Create Blueprint
output_f_bp = Blueprint('output_f', __name__)


def get_dropdown_data():
    """Get dropdowns for dates and batches from MySQL"""
    import pymysql
    from db_manager import db_manager

    conn = db_manager.get_mysql_connection()
    if not conn:
        return {"dates": [], "batches": []}

    try:
        cursor = conn.cursor()

        # Dates
        cursor.execute("""
            SELECT DISTINCT PETDate
            FROM results
            WHERE PETDate IS NOT NULL 
              AND TRIM(PETDate) != ''
            ORDER BY STR_TO_DATE(PETDate, '%d-%m-%Y') DESC
        """)
        dates = [str(row[0]) for row in cursor.fetchall()]

        # Batches (runsession)
        cursor.execute("""
            SELECT DISTINCT runsession
            FROM results
            WHERE runsession IS NOT NULL AND runsession != ''
            ORDER BY runsession
        """)
        batches = [str(row[0]) for row in cursor.fetchall()]

        cursor.close()
        conn.close()

        return {"dates": dates, "batches": batches}
    except Exception as e:
        print(f"[GET_DROPDOWN_DATA ERROR] {e}")
        if conn:
            conn.close()
        return {"dates": [], "batches": []}


@output_f_bp.route('/output_F')
def output_f_page():
    """Render the Delete F Records page with database list"""
    try:
        # Get list of databases
        databases = []
        for db_name in db_manager.mongo_client.list_database_names():
            if db_name not in ['admin', 'config', 'local', 'Users']:
                databases.append(db_name)
        databases.sort()

        # Get dropdown data for dates and batches
        dropdown_data = get_dropdown_data()

        return render_template('output_F.html',
                             databases=databases,
                             dates=dropdown_data.get('dates', []),
                             batches=dropdown_data.get('batches', []))
    except Exception as e:
        print(f"[OUTPUT_F PAGE ERROR] {e}")
        return render_template('output_F.html', databases=[], dates=[], batches=[])


@output_f_bp.route('/api/count_f_records', methods=['POST'])
def api_count_f_records():
    """Count records with output='F' in specified database and date"""
    try:
        data = request.json or {}
        db_name = data.get('db_name', '').strip()
        pet_date = data.get('pet_date', '').strip()
        batch = data.get('batch', '').strip()

        if not db_name or not pet_date:
            return jsonify({"success": False, "message": "Database and PET date are required"}), 400

        # Get the database and collection
        db = db_manager.mongo_client[db_name]
        face_col = db[config.face_recognition_tablename]

        # Build query
        query = {"output": "F", "pet_date": pet_date}
        if batch:
            # Handle cases like '3.0' -> convert to float first, then int
            query["batch_no"] = int(float(batch))

        # Count records
        count = face_col.count_documents(query)

        return jsonify({
            "success": True,
            "count": count,
            "db_name": db_name,
            "pet_date": pet_date,
            "batch": batch
        })

    except Exception as e:
        print(f"[COUNT F RECORDS ERROR] {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "message": f"Error: {str(e)}"}), 500


@output_f_bp.route('/api/delete_f_records', methods=['POST'])
def api_delete_f_records():
    """Delete records with output='F' from specified database and date"""
    try:
        data = request.json or {}
        db_name = data.get('db_name', '').strip()
        pet_date = data.get('pet_date', '').strip()
        batch = data.get('batch', '').strip()

        if not db_name or not pet_date:
            return jsonify({"success": False, "message": "Database and PET date are required"}), 400

        # Get the database and collection
        db = db_manager.mongo_client[db_name]
        face_col = db[config.face_recognition_tablename]

        # Build query
        query = {"output": "F", "pet_date": pet_date}
        if batch:
            # Handle cases like '3.0' -> convert to float first, then int
            query["batch_no"] = int(float(batch))

        # Execute delete
        result = face_col.delete_many(query)

        message = f"Deleted {result.deleted_count} records with output='F'"
        if batch:
            # Display batch as integer
            batch_int = int(float(batch))
            message += f" for batch {batch_int}"
        message += f" from database {db_name} (PET date: {pet_date})"

        print(f"[DELETE F RECORDS API] {message}")

        return jsonify({
            "success": True,
            "deleted_count": result.deleted_count,
            "message": message
        })

    except Exception as e:
        print(f"[DELETE F RECORDS API ERROR] {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "message": f"Error: {str(e)}"}), 500
