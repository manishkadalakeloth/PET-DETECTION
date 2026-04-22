import pymongo
from config import Config

def main():
    config = Config()
    client = pymongo.MongoClient(config.mongo_uri)
    db = client[config.database_name]
    col = db[config.face_recognition_tablename]
    
    count = 0
    print(f"Normalizing batch_no from string to int in {config.database_name}.{config.face_recognition_tablename}...")
    
    for doc in col.find({"batch_no": {"$type": "string"}}):
        batch_no_str = doc.get("batch_no")
        try:
            if "_" not in batch_no_str:  # Only convert if it's a single batch (e.g., "1" not "1_2")
                b_int = int(batch_no_str)
                col.update_one({"_id": doc["_id"]}, {"$set": {"batch_no": b_int}})
                count += 1
        except Exception as e:
            print(f"Skipping _id {doc['_id']} due to error: {e}")
            
    print(f"✅ Done! Normalized {count} records successfully.")

if __name__ == "__main__":
    main()
