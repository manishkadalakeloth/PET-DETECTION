"""
Smart Launcher - Auto-date with custom override option
Run this instead of app.py to see and confirm configuration before starting
"""
import os
import sys
import subprocess
from datetime import datetime

def show_banner():
    print("=" * 70)
    print("     FACE RECOGNITION SYSTEM - CONFIGURATION CHECK")
    print("=" * 70)

def get_current_config():
    """Get current configuration display"""
    from config import config
    from config import get_effective_date
    
    date_source = "AUTO (today)" if not os.environ.get('PET_DATE') else f"CUSTOM ({os.environ.get('PET_DATE')})"
    
    return {
        "effective_date": config.pet_date,
        "date_source": date_source,
        "database_name": config.database_name,
        "mongo_uri": config.mongo_uri,
        "mysql_host": config.mysql_host,
        "mysql_db": config.mysql_db,
    }

def display_config(cfg):
    print(f"\n📅  Date:        {cfg['effective_date']} ({cfg['date_source']})")
    print(f"🗄️   MongoDB DB:  {cfg['database_name']}")
    print(f"🔗  Mongo URI:   {cfg['mongo_uri']}")
    print(f"💾  MySQL Host:  {cfg['mysql_host']}")
    print(f"📊  MySQL DB:    {cfg['mysql_db']}")
    print()

def ask_user_choice():
    print("-" * 70)
    print("Options:")
    print("  [1] START with current configuration")
    print("  [2] Use CUSTOM date (YYYY-MM-DD)")
    print("  [3] CANCEL")
    print("-" * 70)
    
    while True:
        choice = input("Enter choice [1-3]: ").strip()
        if choice in ['1', '2', '3']:
            return choice
        print("Invalid choice. Please enter 1, 2, or 3.")

def get_custom_date():
    while True:
        custom_date = input("Enter custom date (YYYY-MM-DD): ").strip()
        try:
            datetime.strptime(custom_date, '%Y-%m-%d')
            return custom_date
        except ValueError:
            print("❌ Invalid date format. Please use YYYY-MM-DD format.")

def confirm_and_launch():
    show_banner()
    
    cfg = get_current_config()
    display_config(cfg)
    
    choice = ask_user_choice()
    
    if choice == '1':
        # Start with current config
        print(f"\n✅ Starting with auto date: {cfg['effective_date']}")
        print("=" * 70)
        return True
    
    elif choice == '2':
        # Get custom date
        custom_date = get_custom_date()
        os.environ['PET_DATE'] = custom_date
        
        # Reload config with new date
        cfg = get_current_config()
        
        print("\n" + "=" * 70)
        print("Updated configuration:")
        display_config(cfg)
        
        confirm = input(f"Start with custom date {custom_date}? [Y/n]: ").strip().lower()
        if confirm in ['', 'y', 'yes']:
            print(f"\n✅ Starting with custom date: {custom_date}")
            print("=" * 70)
            return True
        else:
            print("\n❌ Cancelled.")
            return False
    
    else:  # choice == '3'
        print("\n❌ Cancelled.")
        return False

def main():
    if confirm_and_launch():
        # Launch the actual application using subprocess
        # This ensures app.py's if __name__ == "__main__" block executes properly
        print("\n🚀 Launching application...\n")
        print("=" * 70)
        
        # Run app.py as subprocess so it gets a fresh interpreter
        subprocess.run([sys.executable, "app.py"])
    else:
        sys.exit(0)

if __name__ == "__main__":
    main()
