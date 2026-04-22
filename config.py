"""
Configuration Manager
Loads settings from mongodb_config.properties or mongodb_config_maha.properties
"""
import os
import json
from datetime import datetime


def get_active_config_file():
    """Get the active config file based on region_config.json"""
    region_config_file = "region_config.json"
    
    if os.path.exists(region_config_file):
        try:
            with open(region_config_file, 'r') as f:
                region_config = json.load(f)
                return region_config.get("config_file", "mongodb_config.properties")
        except:
            pass
    
    return "mongodb_config.properties"  # Default to Rajasthan


def get_effective_date():
    """Get effective date from environment variable or today's date"""
    custom_date = os.environ.get('PET_DATE')
    if custom_date:
        # Try DD-MM-YYYY format first (common input format)
        try:
            parsed = datetime.strptime(custom_date, '%d-%m-%Y')
            return parsed.strftime('%Y-%m-%d')  # Convert to YYYY-MM-DD
        except ValueError:
            pass
        
        # Try YYYY-MM-DD format
        try:
            datetime.strptime(custom_date, '%Y-%m-%d')
            return custom_date
        except ValueError:
            print(f"[WARN] Invalid PET_DATE format: {custom_date}. Expected DD-MM-YYYY or YYYY-MM-DD")
    return datetime.now().strftime('%Y-%m-%d')


def format_database_name(base_name, date_str):
    """Format database name with date, replacing existing date if present"""
    date_obj = datetime.strptime(date_str, '%Y-%m-%d')
    formatted_date = date_obj.strftime('%Y_%m_%d')
    
    # Remove existing date pattern from base name (e.g., "Bihar_begusrai_2026_04_18" -> "Bihar_begusrai")
    import re
    base_without_date = re.sub(r'_\d{4}_\d{2}_\d{2}$', '', base_name)
    
    return f"{base_without_date}_{formatted_date}"


class Config:
    def __init__(self, config_file=None):
        self.keys = {}
        self.current_config_file = config_file or get_active_config_file()
        self._load_config(self.current_config_file)
    
    def reload(self, config_file=None):
        """Reload configuration from file"""
        self.keys = {}
        self.current_config_file = config_file or get_active_config_file()
        self._load_config(self.current_config_file)
    
    def _load_config(self, config_file):
        """Load config from properties file"""
        if not os.path.exists(config_file):
            print(f"⚠️  Config file not found: {config_file}")
            print(f"   Using default values")
            return
        
        with open(config_file, encoding="utf-8", errors="ignore") as f:
            for line in f:
                if "=" in line and not line.strip().startswith("#"):
                    name, value = line.split("=", 1)
                    self.keys[name.strip()] = value.strip()
        
        region = "Maharashtra" if "maha" in config_file.lower() else "Rajasthan"
        print(f"[OK] Config loaded from: {config_file} ({region})")
    
    def get(self, key, default=None):
        """Get config value"""
        return self.keys.get(key, default)
    
    # MongoDB Config
    @property
    def mongo_uri(self):
        return self.get("mongo_uri", "mongodb://localhost:27017/")
    
    @property
    def database_name(self):
        # Get base name from config file
        name = self.get("mongo_database_name")
        if not name:
            name = self.get("database_name", "face_recognition")
        
        # Apply effective date (auto or custom)
        effective_date = get_effective_date()
        return format_database_name(name, effective_date)
    
    @property
    def pet_date(self):
        """Get the effective date being used (YYYY-MM-DD)"""
        return get_effective_date()
    
    @property
    def face_recognition_tablename(self):
        return self.get("face_recognition_tablename", "face_recognition_results")
    
    @property
    def bib_detections_tablename(self):
        return self.get("bib_detections_tablename", "bib_detections")
    
    @property
    def gridfs_bucket(self):
        return self.get("gridfs_bucket", "images")
    
    # MySQL Config
    @property
    def mysql_host(self):
        return self.get("mysql_host", "pet-gujarat-rds.cm0bksyl0mvc.ap-south-1.rds.amazonaws.com")
    
    @property
    def mysql_user(self):
        return self.get("mysql_user", "ai_support")
    
    @property
    def mysql_password(self):
        return self.get("mysql_password", "JhScX5e9jWHz3g2yvs")
    
    @property
    def mysql_db(self):
        return self.get("mysql_db", "gujarat_new_pet_2026")
    
    @property
    def mysql_port(self):
        return int(self.get("mysql_port", "3338"))


# Global config instance
config = Config()

