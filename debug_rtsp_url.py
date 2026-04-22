"""
Debug script to trace RTSP URL handling in face_bib_detector
"""
import cv2
import sys
import os
from datetime import datetime, timedelta
from urllib.parse import parse_qs, unquote

def parse_rtsp_url(full_rtsp):
    """Same as face_bib_detector.py"""
    if '?' not in full_rtsp:
        raise ValueError("No query parameters in RTSP URL")
    base_url, query = full_rtsp.split('?', 1)
    params = parse_qs(query)
    begin_time = params.get('beginTime', [None])[0]
    end_time = params.get('endTime', [None])[0]
    if not begin_time or not end_time:
        raise ValueError("Missing beginTime/endTime")
    begin_dt = datetime.strptime(begin_time, "%Y%m%dT%H%M%S")
    end_dt = datetime.strptime(end_time, "%Y%m%dT%H%M%S")
    return base_url, begin_dt, end_dt

def test_url_handling(rtsp_url):
    """Trace how URL is processed"""
    print("=" * 70)
    print("RTSP URL DEBUG TRACE")
    print("=" * 70)
    
    # Step 1: Raw URL from file
    print(f"\n1. RAW URL (from file):")
    print(f"   {rtsp_url[:80]}...")
    print(f"   Length: {len(rtsp_url)} chars")
    print(f"   Contains %2B: {'%2B' in rtsp_url}")
    print(f"   Contains %2F: {'%2F' in rtsp_url}")
    print(f"   Contains %3D: {'%3D' in rtsp_url}")
    
    # Step 2: After unquote
    url_decoded = unquote(rtsp_url)
    print(f"\n2. AFTER unquote():")
    print(f"   {url_decoded[:80]}...")
    print(f"   Length: {len(url_decoded)} chars")
    print(f"   Contains '+': {'+' in url_decoded}")
    print(f"   Contains '/': {'/' in url_decoded}")
    print(f"   Contains '=': {'=' in url_decoded}")
    print(f"   Contains '%': {'%' in url_decoded} (should be False)")
    
    # Step 3: Parse URL
    try:
        base_rtsp, begin_dt, end_dt = parse_rtsp_url(url_decoded)
        print(f"\n3. AFTER parse_rtsp_url():")
        print(f"   base_rtsp: {base_rtsp[:60]}...")
        print(f"   begin_dt: {begin_dt}")
        print(f"   end_dt: {end_dt}")
    except Exception as e:
        print(f"\n3. PARSE ERROR: {e}")
        return
    
    # Step 4: Reconstruct URL (like playback_stream does)
    full_rtsp_url = f"{base_rtsp}?playBackMode=1&beginTime={begin_dt.strftime('%Y%m%dT%H%M%S')}&endTime={end_dt.strftime('%Y%m%dT%H%M%S')}"
    print(f"\n4. RECONSTRUCTED URL:")
    print(f"   {full_rtsp_url[:80]}...")
    print(f"   Length: {len(full_rtsp_url)} chars")
    
    # Step 5: Try to open stream
    print(f"\n5. OPENING STREAM...")
    cap = cv2.VideoCapture(full_rtsp_url)
    
    if not cap.isOpened():
        print("   ❌ FAILED")
        return False
    
    print("   ✅ SUCCESS!")
    
    # Read one frame
    ret, frame = cap.read()
    if ret:
        print(f"   Frame shape: {frame.shape}")
    else:
        print("   ⚠️  Could not read frame")
    
    cap.release()
    return True

if __name__ == "__main__":
    # Read from file or use hardcoded URL
    rtsp_file = sys.argv[1] if len(sys.argv) > 1 else None
    
    if rtsp_file and os.path.exists(rtsp_file):
        with open(rtsp_file, 'r', encoding='utf-8') as f:
            url = f.read().strip()
    else:
        # Hardcoded test URL
        url = "rtsp://192.168.0.205:554/sms/HCPEurl/commonvideobiz_OgXUELRPVj09aVFo47tqFlLfwZ5Od2oV%2BTbh%2BRYqoTTyAMN2OkAcCHAvCxg8t0qxudluKSsqW6CT4qzfFQ8JbQitF9q6lWCvUUpm9eraHespaNo08Y3uiacsI%2BpEp5ttjLb3VH%2F2znclgc2GNLgy4slMjfWX4v32K5LpxTTPmT0mbgj%2FL5AgOIcemkBrFW7qoPojXoJWCg9MNWw%2FgkX6OvwCrHghNdAaGAIyzO0u9BMJTKXcvRA3xQ1visZHvGQAYjJkNl2CJTiYUvpshfRFcQ%3D%3D?playBackMode=1&beginTime=20260404T063900&endTime=20260404T082300"
    
    test_url_handling(url)
    
    print("\n" + "=" * 70)
    print("Press Enter to exit...")
    input()
