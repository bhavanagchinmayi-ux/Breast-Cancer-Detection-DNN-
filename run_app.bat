@echo off
setlocal
cd /d "%~dp0"

if exist "D:\bc_dnn_venv\Scripts\streamlit.exe" (
    echo Using virtual environment at D:\bc_dnn_venv
    "D:\bc_dnn_venv\Scripts\streamlit.exe" run app.py
) else (
    echo Using system Streamlit installation
    streamlit run app.py
)
