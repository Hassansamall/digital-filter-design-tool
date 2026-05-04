@echo off
echo Starting FIR / IIR Filter Designer...
python filter_designer.py
if %errorlevel% neq 0 pause
