@echo off
cd /d "D:\RAJASTHAN_NEW_FACE_BIB_RECOGNITION_KK - old_code_begusarai - JB"
C:\Users\hp\anaconda3\envs\paddle\python.exe face_bib_detector.py --cam_id cam2_batch_5 --rtsp_file "D:\RAJASTHAN_NEW_FACE_BIB_RECOGNITION_KK - old_code_begusarai - JB\launch_scripts\rtsp_cam2_batch_5.txt" --gpu_id 1 --batch_no 5 --venue "B.S.A.P-19, Near- Barauni Refinery Township, Begusarai, Pin Code - 851117" --venue_name "B.S.A.P-19, Near- Barauni Refinery Township, Begusarai, Pin Code - 851117" --date 2026-04-17 --display
echo.
echo Process exited with code %errorlevel%
pause
