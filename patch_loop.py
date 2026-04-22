import re

file_path = "d:/RAJASTHAN_NEW_FACE_BIB_RECOGNITION_KK - old_code_begusarai/face_bib_detector.py"
with open(file_path, "r", encoding="utf-8") as f:
    code = f.read()

# We want to replace the block from "full_rtsp_url = f...playBackMode=1"
# all the way down to "consecutive_failures = 0  # Reset failure counter"

start_marker = "# Use the FULL RTSP URL directly (not segmented) - this works with Hikvision NVR"
end_marker = "consecutive_failures = 0  # Reset failure counter on successful read"

new_code_block = """# ==================== CHUNKED RTSP TIMELINE LOOP ====================
    current_begin = begin_dt
    frame_count = 0
    processed_count = 0
    display_count = 0
    MIN_ADVANCE_SEC = 30  # Minimum time to advance forward (prevents backward loops)
    
    # Get this camera's frame buffer reference
    cam_buffer = frame_buffers.get(cam_id)
    
    # Track health for keepalive logging
    last_health_log = time.time()
    HEALTH_LOG_INTERVAL = 60  # Log every 60 seconds
    
    while current_begin < end_dt:
        full_rtsp_url = f"{base_rtsp}?playBackMode=1&beginTime={current_begin.strftime('%Y%m%dT%H%M%S')}&endTime={end_dt.strftime('%Y%m%dT%H%M%S')}"
        print(f"[{cam_id}] 🎥 Opening stream chunk: {current_begin.strftime('%H:%M:%S')} → {end_dt.strftime('%H:%M:%S')}")
        print(f"[{cam_id}] RTSP URL: {full_rtsp_url[:120]}...")

        cap = cv2.VideoCapture(full_rtsp_url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 3)
        cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 30000)
        cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 15000)
        
        if not cap.isOpened():
            print(f"[{cam_id}] ❌ Failed to open stream with FFMPEG, trying default backend...")
            cap = cv2.VideoCapture(full_rtsp_url)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 3)
            if not cap.isOpened():
                print(f"[{cam_id}] ❌ Failed to open stream segment — advancing {MIN_ADVANCE_SEC}s and retrying...")
                current_begin += timedelta(seconds=MIN_ADVANCE_SEC)
                import time
                time.sleep(3)
                continue
        
        print(f"[{cam_id}] ✅ Stream opened successfully")
        
        # --- DYNAMIC FPS DETECTION AND SKIP LOGIC ---
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0:
            fps = 30.0  # Fallback to 30 FPS
            
        print(f"[{cam_id}] 📡 Stream original FPS: {fps:.1f}")
        
        if fps > 45:
            frames_to_process = max(1.0, fps - 15.0)
            print(f"[{cam_id}] ⚙️ High FPS detected. Skipping 15 frames/sec (Processing {frames_to_process:.1f} fps).")
        else:
            frames_to_process = max(1.0, fps - 10.0)
            print(f"[{cam_id}] ⚙️ Standard FPS detected. Skipping 10 frames/sec (Processing {frames_to_process:.1f} fps).")
            
        process_ratio = frames_to_process / fps
        process_accumulator = 0.0
        
        print(f"[{cam_id}] 📊 Starting chunk processing loop...")

        last_pts_ms = 0
        last_valid_video_dt = current_begin
        segment_start_time = current_begin
        segment_frame_count = 0
        consecutive_failures = 0
        
        while True:
          try:  # Master try-except
            ret, frame = cap.read()
            if not ret:
                break

            segment_frame_count += 1"""

# We need to find the cap.release() at the very end of the playback_stream loop
# and add the time chunk advancement block there.
            
end_replace_marker = "cap.release()\n    print(f\"[{cam_id}] ✅ Stream ended normally\")"

end_replacement_code = """cap.release()
        
        # CRITICAL FIX: Always advance forward, never backward!
        # Calculate time elapsed in this segment
        time_advanced = (last_valid_video_dt - current_begin).total_seconds()
        
        if segment_frame_count == 0:
            # No frames received - likely a gap in NVR footage
            print(f"[{cam_id}] 🔴 GAP DETECTED: No frames received, skipping forward {MIN_ADVANCE_SEC}s")
            current_begin += timedelta(seconds=MIN_ADVANCE_SEC)
        elif time_advanced < MIN_ADVANCE_SEC:
            # Got some frames but less than minimum - ensure minimum advancement
            print(f"[{cam_id}] ⚠️ Short segment ({time_advanced:.1f}s), advancing to minimum {MIN_ADVANCE_SEC}s")
            current_begin += timedelta(seconds=MIN_ADVANCE_SEC)
        else:
            # Normal advancement - move to last processed time + small buffer
            current_begin = last_valid_video_dt + timedelta(seconds=1)
            print(f"[{cam_id}] ✅ Segment processed {time_advanced:.1f}s, continuing from {current_begin.strftime('%H:%M:%S')}")
        
        # Safety check: ensure we never go backward
        if current_begin <= segment_start_time:
            print(f"[{cam_id}] 🛡️ SAFETY: Time would go backward, forcing +{MIN_ADVANCE_SEC}s advance")
            current_begin = segment_start_time + timedelta(seconds=MIN_ADVANCE_SEC)
            
    print(f"[{cam_id}] ✅ Chunked Playback Loop completed for stream")"""

import sys
start_idx = code.find(start_marker)
end_idx = code.find(end_marker)

if start_idx == -1 or end_idx == -1:
    print("Could not find start or end markers for first patch block!")
    sys.exit(1)

# Apply first chunk
new_code = code[:start_idx] + new_code_block + code[end_idx + len(end_marker):]

# Now apply second chunk
end_start_idx = new_code.find("cap.release()\\n    print(f\\\"[{cam_id}] ✅ Stream ended normally\\\")")
end_start_idx = new_code.find("cap.release()") # Wait let's just find the exact last cap.release
cap_releases = [m.start() for m in re.finditer(r'cap\.release\(\)', new_code)]
# The last cap.release() before the final print block is the one at the while loop exit.
# Oh actually, in the user's code it was:
# cap.release()
# print(f"[{cam_id}] ✅ Stream ended normally")
target_end_block = '    cap.release()\n    print(f"[{cam_id}] ✅ Stream ended normally")'
if target_end_block in new_code:
    new_code = new_code.replace(target_end_block, end_replacement_code)
else:
    print("Could not find target_end_block!")

with open(file_path, "w", encoding="utf-8") as f:
    f.write(new_code)

print("Patch applied successfully.")
