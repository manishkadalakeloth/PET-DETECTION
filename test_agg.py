import pymongo
import itertools
import traceback
import sys

# Connect directly to test
client = pymongo.MongoClient("mongodb://localhost:27017/")
db_name = "Bihar_begusrai_2026_04_13"
col_name = "face_recognition_results"
db = client[db_name]
working_face_col = db[col_name]

pipeline = [
    {
        "$match": {
            "bib_number": { "$ne": None }
        }
    },
    {
        "$addFields": {
            "normalized_bib": { "$toInt": "$bib_number" }
        }
    },
    {
        "$group": {
            "_id": {
                "batch_no": "$batch_no",
                "bib": "$normalized_bib"
            },
            "detected_laps": {
                "$addToSet": {
                    "$cond": [
                        {
                            "$and": [
                                {
                                    "$in": [
                                        "$Lap",
                                        ["Timestart", "Lap_1", "Lap_2", "Lap_3", "Lap_4", "Lap_5", "Lap_6", "Lap_7", "Lap_8"]
                                    ]
                                },
                                {
                                    "$or": [
                                        { "$eq": ["$output", "S"] },
                                        { "$eq": ["$output", "M"] },
                                        { "$eq": ["$output", "FB"] }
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
            "$expr": { "$gt": [{ "$size": "$detected_laps" }, 0] }
        }
    },
    {
        "$group": {
            "_id": "$_id.batch_no",
            "total_detected_laps": { "$sum": { "$size": "$detected_laps" } }
        }
    }
]

try:
    print("Running pipeline...")
    agg_results = list(working_face_col.aggregate(pipeline))
    print(f"Found {len(agg_results)} batches in aggregation")
    for res in agg_results:
        print(res)
except Exception as e:
    print(f"MongoDB Aggregation error: {e}")
    traceback.print_exc()
