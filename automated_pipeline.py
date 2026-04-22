#!/usr/bin/env python3
"""
Automated Race Detection Pipeline
=================================

This script automates the complete workflow:
1. Live detection (80% accuracy)
2. Missing lapwise processing (identify missing 20%)
3. Framecut extraction for missing records
4. Face+BIB detection on extracted frames

Usage:
    python automated_pipeline.py --location_id 1 --date 2026-01-15 --rtsp "rtsp://..." --batches 150,151,152
"""

import os
import sys
import time
import json
import subprocess
import argparse
from datetime import datetime
import pymysql
from pymongo import MongoClient

# Import existing modules
from config import config
from db_manager import db_manager

class AutomatedPipeline:
    def __init__(self, location_id, date, rtsp_url, batches, location_name=None):
        self.location_id = location_id
        self.date = date
        self.rtsp_url = rtsp_url
        self.batches = batches
        self.location_name = location_name
        self.pipeline_status = {
            "live_detection": {"status": "pending", "start_time": None, "end_time": None},
            "missing_lapwise": {"status": "pending", "start_time": None, "end_time": None},
            "framecut_extraction": {"status": "pending", "start_time": None, "end_time": None},
            "framecut_detection": {"status": "pending", "start_time": None, "end_time": None}
        }
        
    def log(self, message):
        """Log with timestamp"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{timestamp}] {message}")
        
    def get_location_name(self):
        """Get location name from MySQL"""
        if self.location_name:
            return self.location_name
            
        conn = db_manager.get_mysql_connection()
        if not conn:
            return f"LOC_{self.location_id}"
            
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT pet_location_short FROM petlocation WHERE pet_location_id = %s", (self.location_id,))
            result = cursor.fetchone()
            cursor.close()
            db_manager.return_mysql_connection(conn)
            return result[0].strip() if result else f"LOC_{self.location_id}"
        except:
            if conn:
                db_manager.return_mysql_connection(conn)
            return f"LOC_{self.location_id}"
    
    def wait_for_process_completion(self, process_name, max_wait_minutes=30):
        """Wait for a process to complete by checking if it's still running"""
        self.log(f"Waiting for {process_name} to complete (max {max_wait_minutes} minutes)...")
        
        start_time = time.time()
        max_wait_seconds = max_wait_minutes * 60
        
        while time.time() - start_time < max_wait_seconds:
            # Check if any Python processes are running the script
            try:
                if os.name == "nt":  # Windows
                    result = subprocess.run(['tasklist', '/FI', f'IMAGENAME eq python.exe'], 
                                          capture_output=True, text=True)
                    if process_name not in result.stdout:
                        self.log(f"{process_name} completed!")
                        return True
                else:  # Linux/Mac
                    result = subprocess.run(['pgrep', '-f', process_name], 
                                          capture_output=True, text=True)
                    if not result.stdout.strip():
                        self.log(f"{process_name} completed!")
                        return True
            except:
                pass
                
            time.sleep(30)  # Check every 30 seconds
            
        self.log(f"⚠️ {process_name} timeout after {max_wait_minutes} minutes")
        return False
    
    def check_detection_completeness(self):
        """Check how many records are missing after live detection"""
        try:
            # Get dynamic database
            from app import get_dynamic_database
            working_mdb, working_face_col, _ = get_dynamic_database(self.location_id, self.date, self.get_location_name())
            
            total_expected = 0
            total_detected = 0
            
            # Count expected vs detected for each batch
            conn = db_manager.get_mysql_connection()
            if conn:
                cursor = conn.cursor()
                for batch in self.batches:
                    # Count expected from MySQL
                    cursor.execute("""
                        SELECT COUNT(*) FROM longrunresults lr
                        JOIN candidate cd ON lr.roll_no = cd.roll_no
                        JOIN petdates pd ON cd.pet_date = pd.pet_date_id
                        WHERE lr.batch = %s AND pd.pet_date = %s
                    """, (batch, self.date))
                    expected = cursor.fetchone()[0]
                    total_expected += expected
                    
                    # Count detected from MongoDB
                    detected = working_face_col.count_documents({
                        "batch_no": int(batch),
                        "pet_date": self.date,
                        "output": {"$in": ["S", "M", "OK"]}  # Successfully processed
                    })
                    total_detected += detected
                    
                    self.log(f"Batch {batch}: Expected={expected}, Detected={detected}, Missing={expected-detected}")
                
                cursor.close()
                db_manager.return_mysql_connection(conn)
            
            detection_rate = (total_detected / total_expected * 100) if total_expected > 0 else 0
            missing_count = total_expected - total_detected
            
            self.log(f"Overall Detection: {total_detected}/{total_expected} ({detection_rate:.1f}%)")
            self.log(f"Missing Records: {missing_count}")
            
            return missing_count > 0, missing_count, detection_rate
            
        except Exception as e:
            self.log(f"❌ Error checking detection completeness: {e}")
            return True, 0, 0  # Assume missing records to continue pipeline
    
    def step1_live_detection(self):
        """Step 1: Run live face+bib detection"""
        self.log("🚀 STEP 1: Starting Live Face+BIB Detection...")
        self.pipeline_status["live_detection"]["status"] = "running"
        self.pipeline_status["live_detection"]["start_time"] = datetime.now().isoformat()
        
        try:
            script_path = "face_bib_detector.py"
            if not os.path.exists(script_path):
                raise FileNotFoundError(f"{script_path} not found")
            
            location_name = self.get_location_name()
            
            cmd = [
                sys.executable,
                script_path,
                "--cam_id", "cam1",
                "--rtsp", self.rtsp_url,
                "--venue", str(self.location_id),
                "--venue_name", location_name,
                "--date", self.date,
                "--batch_no"
            ] + [str(b) for b in self.batches] + ["--display"]
            
            self.log(f"Command: {' '.join(cmd)}")
            
            if os.name == "nt":
                process = subprocess.Popen(cmd, creationflags=subprocess.CREATE_NEW_CONSOLE)
            else:
                process = subprocess.Popen(["gnome-terminal", "--"] + cmd)
            
            self.log(f"✅ Live detection started (PID: {process.pid})")
            
            # Wait for completion
            if self.wait_for_process_completion("face_bib_detector.py", max_wait_minutes=60):
                self.pipeline_status["live_detection"]["status"] = "completed"
                self.pipeline_status["live_detection"]["end_time"] = datetime.now().isoformat()
                return True
            else:
                self.pipeline_status["live_detection"]["status"] = "timeout"
                return False
                
        except Exception as e:
            self.log(f"❌ Step 1 failed: {e}")
            self.pipeline_status["live_detection"]["status"] = "failed"
            return False
    
    def step2_missing_lapwise(self):
        """Step 2: Run missing lapwise processing"""
        self.log("🔍 STEP 2: Starting Missing Lapwise Processing...")
        self.pipeline_status["missing_lapwise"]["status"] = "running"
        self.pipeline_status["missing_lapwise"]["start_time"] = datetime.now().isoformat()
        
        try:
            script_path = "missinglapwise.py"
            if not os.path.exists(script_path):
                raise FileNotFoundError(f"{script_path} not found")
            
            location_name = self.get_location_name()
            
            # Environment variables
            env = os.environ.copy()
            env["PET_LOCATION_ID"] = str(self.location_id)
            env["PET_LOCATION_SHORT"] = location_name
            env["PET_DATE"] = str(self.date)
            env["SELECTED_BATCHES"] = ",".join(map(str, self.batches))
            
            cmd = [sys.executable, script_path]
            
            if os.name == "nt":
                process = subprocess.Popen(['start', 'cmd', '/k'] + cmd, env=env, shell=True)
            else:
                process = subprocess.Popen(["gnome-terminal", "--"] + cmd, env=env)
            
            self.log(f"✅ Missing lapwise started")
            
            # Wait for completion
            if self.wait_for_process_completion("missinglapwise.py", max_wait_minutes=20):
                self.pipeline_status["missing_lapwise"]["status"] = "completed"
                self.pipeline_status["missing_lapwise"]["end_time"] = datetime.now().isoformat()
                return True
            else:
                self.pipeline_status["missing_lapwise"]["status"] = "timeout"
                return False
                
        except Exception as e:
            self.log(f"❌ Step 2 failed: {e}")
            self.pipeline_status["missing_lapwise"]["status"] = "failed"
            return False
    
    def step3_framecut_extraction(self):
        """Step 3: Run framecut extraction for missing records"""
        self.log("📸 STEP 3: Starting Framecut Extraction...")
        self.pipeline_status["framecut_extraction"]["status"] = "running"
        self.pipeline_status["framecut_extraction"]["start_time"] = datetime.now().isoformat()
        
        try:
            script_path = "framecut_missing_laps_optimized.py"
            if not os.path.exists(script_path):
                raise FileNotFoundError(f"{script_path} not found")
            
            location_name = self.get_location_name()
            
            # Process each batch separately for better control
            for batch in self.batches:
                self.log(f"Processing framecut for batch {batch}...")
                
                cmd = [
                    sys.executable, script_path,
                    "--venue", str(self.location_id),
                    "--date", str(self.date),
                    "--batch_no", str(batch),
                    "--location_short", location_name,
                    "--rtsp", self.rtsp_url,
                    "--save_local"  # Save both to disk and GridFS
                ]
                
                if os.name == "nt":
                    process = subprocess.Popen(['start', 'cmd', '/k'] + cmd, shell=True)
                else:
                    process = subprocess.Popen(["gnome-terminal", "--"] + cmd)
                
                # Wait for this batch to complete before starting next
                if not self.wait_for_process_completion("framecut_missing_laps_optimized.py", max_wait_minutes=30):
                    self.log(f"⚠️ Batch {batch} framecut timeout")
                
                time.sleep(5)  # Brief pause between batches
            
            self.pipeline_status["framecut_extraction"]["status"] = "completed"
            self.pipeline_status["framecut_extraction"]["end_time"] = datetime.now().isoformat()
            return True
            
        except Exception as e:
            self.log(f"❌ Step 3 failed: {e}")
            self.pipeline_status["framecut_extraction"]["status"] = "failed"
            return False
    
    def step4_framecut_detection(self):
        """Step 4: Run Face+BIB detection on extracted frames"""
        self.log("🎯 STEP 4: Starting Framecut Face+BIB Detection...")
        self.pipeline_status["framecut_detection"]["status"] = "running"
        self.pipeline_status["framecut_detection"]["start_time"] = datetime.now().isoformat()
        
        try:
            script_path = "framecut_face_bib_detector.py"
            if not os.path.exists(script_path):
                raise FileNotFoundError(f"{script_path} not found")
            
            location_name = self.get_location_name()
            
            # Get dynamic database name
            from app import get_dynamic_database
            working_mdb, _, _ = get_dynamic_database(self.location_id, self.date, location_name)
            db_name = working_mdb.name if working_mdb else "Unknown"
            
            # Set environment variables
            env = os.environ.copy()
            env["DB_NAME"] = db_name
            env["MONGO_URI"] = config.mongo_uri
            
            batches_str = ",".join(map(str, self.batches))
            cmd = [
                sys.executable, 
                script_path,
                "--venue", str(self.location_id),
                "--date", str(self.date),
                "--batches", batches_str,
                "--location_short", location_name,
                "--gpu", "0"
            ]
            
            if os.name == "nt":
                process = subprocess.Popen(['start', 'cmd', '/k'] + cmd, env=env, shell=True)
            else:
                process = subprocess.Popen(["gnome-terminal", "--"] + cmd, env=env)
            
            self.log(f"✅ Framecut detection started")
            
            # Wait for completion
            if self.wait_for_process_completion("framecut_face_bib_detector.py", max_wait_minutes=45):
                self.pipeline_status["framecut_detection"]["status"] = "completed"
                self.pipeline_status["framecut_detection"]["end_time"] = datetime.now().isoformat()
                return True
            else:
                self.pipeline_status["framecut_detection"]["status"] = "timeout"
                return False
                
        except Exception as e:
            self.log(f"❌ Step 4 failed: {e}")
            self.pipeline_status["framecut_detection"]["status"] = "failed"
            return False
    
    def save_pipeline_status(self):
        """Save pipeline status to JSON file"""
        status_file = f"pipeline_status_{self.location_id}_{self.date.replace('-', '_')}.json"
        with open(status_file, 'w') as f:
            json.dump({
                "location_id": self.location_id,
                "date": self.date,
                "batches": self.batches,
                "rtsp_url": self.rtsp_url,
                "pipeline_status": self.pipeline_status,
                "completed_at": datetime.now().isoformat()
            }, f, indent=2)
        self.log(f"📄 Pipeline status saved to: {status_file}")
    
    def run_complete_pipeline(self):
        """Run the complete automated pipeline"""
        self.log("🎬 STARTING AUTOMATED RACE DETECTION PIPELINE")
        self.log(f"Location: {self.location_id} ({self.get_location_name()})")
        self.log(f"Date: {self.date}")
        self.log(f"Batches: {', '.join(map(str, self.batches))}")
        self.log("=" * 60)
        
        pipeline_start = time.time()
        
        try:
            # Step 1: Live Detection
            if not self.step1_live_detection():
                self.log("❌ Pipeline stopped: Live detection failed")
                return False
            
            # Check detection completeness
            has_missing, missing_count, detection_rate = self.check_detection_completeness()
            
            if not has_missing:
                self.log(f"🎉 Pipeline completed early: {detection_rate:.1f}% detection rate, no missing records!")
                return True
            
            self.log(f"📊 Detection Rate: {detection_rate:.1f}%, Missing: {missing_count} records")
            self.log("Continuing with missing record processing...")
            
            # Step 2: Missing Lapwise
            if not self.step2_missing_lapwise():
                self.log("❌ Pipeline stopped: Missing lapwise failed")
                return False
            
            # Step 3: Framecut Extraction
            if not self.step3_framecut_extraction():
                self.log("❌ Pipeline stopped: Framecut extraction failed")
                return False
            
            # Step 4: Framecut Detection
            if not self.step4_framecut_detection():
                self.log("❌ Pipeline stopped: Framecut detection failed")
                return False
            
            # Final completeness check
            _, final_missing, final_rate = self.check_detection_completeness()
            
            pipeline_duration = (time.time() - pipeline_start) / 60  # minutes
            
            self.log("=" * 60)
            self.log("🎉 PIPELINE COMPLETED SUCCESSFULLY!")
            self.log(f"📊 Final Detection Rate: {final_rate:.1f}%")
            self.log(f"⏱️ Total Duration: {pipeline_duration:.1f} minutes")
            self.log("=" * 60)
            
            return True
            
        except Exception as e:
            self.log(f"❌ Pipeline failed with error: {e}")
            return False
        finally:
            self.save_pipeline_status()

def main():
    parser = argparse.ArgumentParser(description='Automated Race Detection Pipeline')
    parser.add_argument('--location_id', required=True, help='Pet location ID')
    parser.add_argument('--date', required=True, help='Date (YYYY-MM-DD)')
    parser.add_argument('--rtsp', required=True, help='RTSP URL with playback parameters')
    parser.add_argument('--batches', required=True, help='Comma-separated batch numbers (e.g., 150,151,152)')
    parser.add_argument('--location_name', help='Location name (optional, will lookup from MySQL if not provided)')
    
    args = parser.parse_args()
    
    # Parse batches
    try:
        batches = [int(b.strip()) for b in args.batches.split(',')]
    except ValueError:
        print("❌ Error: Invalid batch numbers. Use comma-separated integers (e.g., 150,151,152)")
        return 1
    
    # Validate date format
    try:
        datetime.strptime(args.date, '%Y-%m-%d')
    except ValueError:
        print("❌ Error: Invalid date format. Use YYYY-MM-DD")
        return 1
    
    # Create and run pipeline
    pipeline = AutomatedPipeline(
        location_id=args.location_id,
        date=args.date,
        rtsp_url=args.rtsp,
        batches=batches,
        location_name=args.location_name
    )
    
    success = pipeline.run_complete_pipeline()
    return 0 if success else 1

if __name__ == "__main__":
    sys.exit(main())