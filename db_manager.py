"""
Database Manager with Connection Pooling
"""
import pymysql
import pymongo
from gridfs import GridFS
from collections import deque
import threading
from config import config


class MySQLConnectionPool:
    """MySQL connection pool"""
    def __init__(self, pool_size=5):
        self.pool_size = pool_size
        self.connections = deque()
        self.lock = threading.Lock()
        self._initialize_pool()
    
    def _initialize_pool(self):
        """Create initial connections"""
        print(f"[SYNC] Initializing MySQL connection pool (size: {self.pool_size})...")
        for i in range(self.pool_size):
            conn = self._create_connection()
            if conn:
                self.connections.append(conn)
                print(f"   [OK] Connection {i+1}/{self.pool_size} created")
            else:
                print(f"   [FAIL] Connection {i+1}/{self.pool_size} failed")
        
        if len(self.connections) > 0:
            print(f"[OK] MySQL pool initialized with {len(self.connections)} connections")
        else:
            print(f"[FAIL] MySQL pool initialization failed - no connections available")
    
    def _create_connection(self):
        """Create a new MySQL connection"""
        try:
            conn = pymysql.connect(
                host=config.mysql_host,
                user=config.mysql_user,
                passwd=config.mysql_password,
                port=3306,
                db=config.mysql_db,
                charset='utf8mb4',
                connect_timeout=10,
                read_timeout=120,  # Increased to 120 seconds for large image queries
                write_timeout=30
            )
            return conn
        except Exception as e:
            print(f"[FAIL] MySQL connection failed: {e}")
            print(f"   Host: {config.mysql_host}:{config.mysql_port}")
            print(f"   User: {config.mysql_user}")
            print(f"   DB: {config.mysql_db}")
            return None
    
    def get_connection(self):
        """Get a connection from pool"""
        with self.lock:
            if self.connections:
                conn = self.connections.popleft()
                # Test if connection is still alive
                try:
                    conn.ping(reconnect=True)
                    return conn
                except:
                    # Connection dead, create new one
                    return self._create_connection()
            else:
                # Pool empty, create new connection
                return self._create_connection()
    
    def return_connection(self, conn):
        """Return connection to pool"""
        if conn is None:
            return
        
        with self.lock:
            if len(self.connections) < self.pool_size:
                try:
                    # Test connection before returning to pool
                    conn.ping(reconnect=True)
                    self.connections.append(conn)
                except:
                    # Connection dead, don't return to pool
                    try:
                        conn.close()
                    except:
                        pass
            else:
                # Pool full, close connection
                try:
                    conn.close()
                except:
                    pass
    
    def reinitialize_pool(self):
        """Close all existing connections and reinitialize pool with new config"""
        print(f"[SYNC] Reinitializing MySQL connection pool...")
        
        with self.lock:
            # Close all existing connections
            while self.connections:
                conn = self.connections.popleft()
                try:
                    conn.close()
                    print(f"   [OK] Closed old connection")
                except:
                    pass
            
            # Create new connections with updated config
            self._initialize_pool()

    def reinitialize_pool(self):
        """Close all existing connections and reinitialize pool with new config"""
        print(f"[SYNC] Reinitializing MySQL connection pool...")

        with self.lock:
            # Close all existing connections
            while self.connections:
                conn = self.connections.popleft()
                try:
                    conn.close()
                    print(f"   [OK] Closed old connection")
                except:
                    pass

            # Create new connections with updated config
            self._initialize_pool()



class DatabaseManager:
    """Centralized database manager"""
    def __init__(self):
        print("\n" + "="*60)
        print("[INIT] Initializing Database Manager")
        print("="*60)
        
        # MySQL Pool
        self.mysql_pool = MySQLConnectionPool(pool_size=5)
        
        # MongoDB
        print(f"\n[CONNECT] Connecting to MongoDB...")
        print(f"   URI: {config.mongo_uri}")
        try:
            self.mongo_client = pymongo.MongoClient(config.mongo_uri, serverSelectionTimeoutMS=5000)
            # Test connection
            self.mongo_client.server_info()
            print(f"[OK] MongoDB connected successfully")
            
            self.db = self.mongo_client[config.database_name]
            self.collection = self.db[config.face_recognition_tablename]
            self.fs = GridFS(self.db, config.gridfs_bucket)
            print(f"   Database: {config.database_name}")
            print(f"   Collection: {config.face_recognition_tablename}")
        except Exception as e:
            print(f"[FAIL] MongoDB connection failed: {e}")
            self.mongo_client = None
            self.db = None
            self.collection = None
            self.fs = None
        
        print("="*60 + "\n")
    
    def get_mysql_connection(self):
        """Get MySQL connection from pool"""
        return self.mysql_pool.get_connection()
    
    def return_mysql_connection(self, conn):
        """Return MySQL connection to pool"""
        self.mysql_pool.return_connection(conn)
    
    def get_image(self, image_id):
        """Get image from GridFS"""
        try:
            if self.fs:
                return self.fs.get(image_id).read()
            return None
        except Exception as e:
            print(f"[FAIL] Error getting image: {e}")
            return None
    
    def get_image_from_db(self, db_name, image_id):
        """Get image from a specific database's GridFS"""
        try:
            if self.mongo_client:
                db = self.mongo_client[db_name]
                fs = GridFS(db, config.gridfs_bucket)
                return fs.get(image_id).read()
            return None
        except Exception as e:
            print(f"[FAIL] Error getting image from {db_name}: {e}")
            return None
    
    def get_dynamic_database(self, location_id, date, location_name=None):
        """Create/get MongoDB database based on location and date"""
        if not self.mongo_client:
            print("[FAIL] MongoDB client not available")
            return None, None, None
        
        # 1. Format date for database suffix (YYYY_MM_DD)
        date_str = ""
        if date:
            try:
                from datetime import datetime
                try:
                    _d = datetime.strptime(date, '%Y-%m-%d')
                except ValueError:
                    _d = datetime.strptime(date, '%d-%m-%Y')
                date_str = _d.strftime('%Y_%m_%d')
            except:
                date_str = str(date).replace('-', '_')

        # 2. Derive base name
        import re
        base_name = config.get("mongo_database_name") or config.get("database_name", "face_recognition")
        base_without_date = re.sub(r'_\d{4}_\d{2}_\d{2}$', '', base_name)
        
        # 3. Construct DB Name
        if date_str:
            db_name = f"{base_without_date}_{date_str}"
        else:
            db_name = config.database_name # Fallback to current config
        
        print(f"[INFO] Using dynamic database: {db_name} (derived from location={location_id}, date={date})")
        
        # 4. Return handles
        try:
            dynamic_db = self.mongo_client[db_name]
            dynamic_face_col = dynamic_db[config.face_recognition_tablename]
            dynamic_fs = GridFS(dynamic_db, config.gridfs_bucket)
            return dynamic_db, dynamic_face_col, dynamic_fs
        except Exception as e:
            print(f"[FAIL] Error accessing dynamic database {db_name}: {e}")
            return None, None, None
    
    def shutdown(self):
        """Cleanup resources"""
        if self.mongo_client:
            self.mongo_client.close()


# Global database manager
db_manager = DatabaseManager()
