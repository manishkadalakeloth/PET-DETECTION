"""Minimal RTSP test - just tries to open the stream"""
import cv2
import sys
import os

# Read URL from file if provided
rtsp_url = None
if len(sys.argv) > 1:
    rtsp_file = sys.argv[1]
    print(f"Reading RTSP URL from: {rtsp_file}")
    if os.path.exists(rtsp_file):
        with open(rtsp_file, 'r') as f:
            rtsp_url = f.read().strip()
        print(f"URL read successfully: {rtsp_url[:80]}...")
        print(f"Length: {len(rtsp_url)} chars")
    else:
        print(f"File not found!")
        sys.exit(1)
else:
    # Hardcoded test URL - replace with actual URL for testing
    rtsp_url = "rtsp://192.168.0.205:554/sms/HCPEurl/..."

print(f"\nAttempting to open stream...")
print(f"URL: {rtsp_url[:100]}...")

cap = cv2.VideoCapture(rtsp_url)
if not cap.isOpened():
    print("❌ FAILED to open stream")
    sys.exit(1)

print("✅ Stream opened successfully!")

# Try to read one frame
ret, frame = cap.read()
if ret:
    print(f"✅ Read frame: {frame.shape}")
else:
    print("❌ Failed to read frame")

cap.release()
print("\nPress Enter to exit...")
input()
