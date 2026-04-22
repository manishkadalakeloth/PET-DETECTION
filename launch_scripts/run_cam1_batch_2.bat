@echo off
cd /d "E:\RAJASTHAN_NEW_FACE_BIB_RECOGNITION_KK - old_code_begusarai - JB"
C:\Users\hp\anaconda3\envs\paddle\python.exe face_bib_detector.py --cam_id cam1_batch_2 --rtsp_file "E:\RAJASTHAN_NEW_FACE_BIB_RECOGNITION_KK - old_code_begusarai - JB\launch_scripts\rtsp_cam1_batch_2.txt" --gpu_id 0 --batch_no 2 --venue "B.S.A.P-19, Near- Barauni Refinery Township, Begusarai, Pin Code - 851117" --venue_name "B.S.A.P-19, Near- Barauni Refinery Township, Begusarai, Pin Code - 851117" --date 2026-04-20 --display
echo.
echo Process exited with code %errorlevel%
pause
