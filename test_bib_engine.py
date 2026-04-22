import cv2
import numpy as np
import sys
import os

from face_bib_detector import BibDetectionEngine

print("Starting test...")
try:
    engine = BibDetectionEngine()
    print("Engine initialized")

    # Create a 720x1280 image (gray background, white region for person, text on it)
    frame = np.ones((720, 1280, 3), dtype=np.uint8) * 128
    
    # Draw a "person" (YOLO might not detect a simple rectangle as person but we can try, or we just pass the frame to OCR directly to test paddleocr NumPy compatibility)
    
    # Test 1: Test YOLO directly
    print("\n--- TEST 1: YOLO ON NUMPY ARRAY ---")
    try:
        results = engine.yolo_model(frame, verbose=False)[0]
        print(f"YOLO success, found {len(results.boxes)} boxes")
    except Exception as e:
        print(f"YOLO numpy error: {e}")
        import traceback
        traceback.print_exc()

    # Test 2: Test YOLO with tensor workaround
    print("\n--- TEST 2: YOLO ON TENSOR ---")
    try:
        import torch
        frame_det = cv2.resize(frame, (640, 640))
        frame_rgb = cv2.cvtColor(frame_det, cv2.COLOR_BGR2RGB)
        frame_tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        results = engine.yolo_model(frame_tensor, verbose=False)[0]
        boxes = results.boxes.xyxy.cpu().numpy()
        print(f"YOLO tensor success, extracted {len(boxes)} boxes via cpu().numpy()")
    except Exception as e:
        print(f"YOLO tensor error: {e}")
        import traceback
        traceback.print_exc()
        
    # Test 3: Test PaddleOCR directly
    print("\n--- TEST 3: PADDLEOCR ---")
    try:
        # Create an image with text
        text_img = np.zeros((100, 300, 3), dtype=np.uint8)
        cv2.putText(text_img, "2048", (50, 70), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
        gray = cv2.cvtColor(text_img, cv2.COLOR_BGR2GRAY)
        res = engine.ocr_engine.ocr(gray, cls=False)
        print(f"PaddleOCR success: {res}")
    except Exception as e:
        print(f"PaddleOCR error: {e}")
        import traceback
        traceback.print_exc()

except Exception as e:
    print(f"Fatal error: {e}")
    import traceback
    traceback.print_exc()

print("Test complete.")
