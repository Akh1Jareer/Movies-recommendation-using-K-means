@echo off
title Movie Recommendation System
echo.
echo Installing required packages...
pip install -r requirements.txt
echo.
echo Starting Movie Recommendation System...
echo.
echo Open this in your browser:
echo http://127.0.0.1:5000
echo.
echo Press Ctrl+C to stop the server.
python app.py
pause
