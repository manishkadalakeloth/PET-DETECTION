import pymongo
from bson import json_util
import json

client = pymongo.MongoClient("mongodb://localhost:27017/")
db = client["Bihar_begusrai_2026_04_13"]
col = db["face_recognition_results"]

print("=== ACTUAL RAW DATABASE RECORD (Straight from the Camera) ===")
before = col.find_one({
    "fetch_flag": None, 
    "camera_id": {"$ne": "framecut"},
    "output": {"$nin": ["F", "FB", "S", "M"]},
})
print(json.dumps(json.loads(json_util.dumps(before)), indent=4))

print("\n=== ACTUAL VERIFIED DATABASE RECORD (After Lapwise Completion) ===")
after = col.find_one({"output": "S"})
print(json.dumps(json.loads(json_util.dumps(after)), indent=4))
