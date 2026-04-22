"""Test script to verify RTSP URL handling"""
import sys
import os

# Test 1: Read from command line arg
print("=" * 60)
print("TEST 1: Reading RTSP URL from command line")
print("=" * 60)
if len(sys.argv) > 1:
    url_from_cmd = sys.argv[1]
    print(f"URL from command line: {url_from_cmd[:100]}...")
    print(f"Contains %2B (encoded +): {'%2B' in url_from_cmd}")
    print(f"Contains %2F (encoded /): {'%2F' in url_from_cmd}")
    print(f"Contains %3D (encoded =): {'%3D' in url_from_cmd}")
else:
    print("No URL provided on command line")

# Test 2: Read from file
print("\n" + "=" * 60)
print("TEST 2: Reading RTSP URL from file")
print("=" * 60)
rtsp_file = sys.argv[2] if len(sys.argv) > 2 else None
if rtsp_file and os.path.exists(rtsp_file):
    with open(rtsp_file, 'r') as f:
        url_from_file = f.read().strip()
    print(f"URL from file: {url_from_file[:100]}...")
    print(f"Contains %2B (encoded +): {'%2B' in url_from_file}")
    print(f"Contains %2F (encoded /): {'%2F' in url_from_file}")
    print(f"Contains %3D (encoded =): {'%3D' in url_from_file}")
    print(f"Contains literal +: {'+' in url_from_file}")
    print(f"Contains literal /: {'/' in url_from_file}")
    print(f"Contains literal =: {'=' in url_from_file}")
else:
    print(f"File not found: {rtsp_file}")

print("\n" + "=" * 60)
print("Press Enter to exit...")
input()
