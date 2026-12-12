@echo off
setlocal

cd /d D:\workspace-python\chananalyzer

if not exist logs mkdir logs
set LOG_FILE=logs\daily_1830_task.log

echo ================================================== >> "%LOG_FILE%"
echo [%date% %time%] Start daily update and BSP scan >> "%LOG_FILE%"

python .\scripts\update_data.py --all --kl-types DAY 30M 15M --data-source tdx --with-breadth --with-rps >> "%LOG_FILE%" 2>&1
if errorlevel 1 (
    echo [%date% %time%] update_data.py failed, exit code %errorlevel% >> "%LOG_FILE%"
    exit /b %errorlevel%
)

python .\Debug\scan_bsp_probability.py --universe equity --target-group all --min-prob 0.6 --all >> "%LOG_FILE%" 2>&1
if errorlevel 1 (
    echo [%date% %time%] equity scan_bsp_probability.py failed, exit code %errorlevel% >> "%LOG_FILE%"
    exit /b %errorlevel%
)

python .\Debug\scan_bsp_probability.py --universe tracked_index --target-group all --min-prob 0.6 --all >> "%LOG_FILE%" 2>&1
if errorlevel 1 (
    echo [%date% %time%] tracked_index scan_bsp_probability.py failed, exit code %errorlevel% >> "%LOG_FILE%"
    exit /b %errorlevel%
)

python .\scripts\run_paper_trading_step.py --step >> "%LOG_FILE%" 2>&1
if errorlevel 1 (
    echo [%date% %time%] run_paper_trading_step.py failed, exit code %errorlevel% >> "%LOG_FILE%"
    exit /b %errorlevel%
)

echo [%date% %time%] Finished successfully >> "%LOG_FILE%"
exit /b 0
