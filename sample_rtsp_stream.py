"""
Sample OpenCV RTSP Streaming Code
Simple, robust RTSP stream opener with error handling
"""
import cv2
import sys

# RTSP URL (replace with your actual URL)
# Format: rtsp://username:password@ip:port/path?params
RTSP_URL = "rtsp://192.168.0.205:554/sms/HCPEurl/commonvideobiz_OgXUELRPVj09aVFo47tqFlLfwZ5Od2oV%2BTbh%2BRYqoTTyAMN2OkAcCHAvCxg8t0qxudluKSsqW6CT4qzfFQ8JbQitF9q6lWCvUUpm9eraHespaNo08Y3uiacsI%2BpEp5ttjLb3VH%2F2znclgc2GNLgy4slMjfWX4v32K5LpxTTPmT0mbgj%2FL5AgOIcemkBrFW7qoPojXoJWCg9MNWw%2FgkX6OvwCrHghNdAaGAIyzO0u9BMJTKXcvRA3xQ1visZHvGQAYjJkNl2CJTiYUvpshfRFcQ%3D%3D?playBackMode=1&beginTime=20260404T063900&endTime=20260404T082300"

def stream_rtsp(rtsp_url):
    """Open and display RTSP stream using OpenCV"""
    print(f"Opening stream: {rtsp_url[:60]}...")
    
    # Open the stream
    cap = cv2.VideoCapture(rtsp_url)
    
    if not cap.isOpened():
        print("❌ Failed to open stream")
        return False
    
    print("✅ Stream opened successfully!")
    print("Press 'q' to quit\n")
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("⚠️  End of stream or read error")
            break
        
        frame_count += 1
        
        # Display frame
        cv2.imshow('RTSP Stream', frame)
        
        # Print progress every 30 frames
        if frame_count % 30 == 0:
            print(f"Frames read: {frame_count}")
        
        # Exit on 'q' key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\n🛑 Stopped by user")
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print(f"\nTotal frames: {frame_count}")
    return True


if __name__ == "__main__":
    # Get URL from command line or use default
    url = sys.argv[1] if len(sys.argv) > 1 else RTSP_URL
    stream_rtsp(url)
