@echo off
chcp 65001 >nul
cd /d "%~dp0"
title MLflow - 神经进化计算

rem 清理可能残留的临时日志（被占用时忽略）
del /f /q "_t.err" "_t.log" "_ui_test.err" "_ui_test.log" >nul 2>&1

if not exist ".venv\Scripts\mlflow.exe" (
  echo [错误] 没有找到 MLflow 运行环境。
  echo 请先双击 "安装MLflow.cmd" 完成安装。
  pause
  exit /b 1
)

if not exist "mlflow.db" (
  echo [提示] 还没有导入实验结果，正在首次导入……
  ".venv\Scripts\python.exe" import_results.py
  echo.
)

set "MLFLOW_TRACKING_URI=sqlite:///W:/研二/神经进化计算/项目记录/mlflow/mlflow.db"
set "MLFLOW_SERVER_DISABLE_TELEMETRY=1"

echo ============================================================
echo  MLflow 正在启动，地址： http://127.0.0.1:5000
echo  浏览器会在几秒后自动打开；关闭本窗口即停止服务。
echo ============================================================
echo.

start "" cmd /c "timeout /t 8 >nul & start "" http://127.0.0.1:5000"

".venv\Scripts\mlflow.exe" ui --backend-store-uri "%MLFLOW_TRACKING_URI%" --host 127.0.0.1 --port 5000

echo.
echo MLflow 已停止。
pause
