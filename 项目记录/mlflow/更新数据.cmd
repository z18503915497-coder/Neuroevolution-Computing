@echo off
chcp 65001 >nul
cd /d "%~dp0"
title 更新 MLflow 数据

if not exist ".venv\Scripts\python.exe" (
  echo [错误] 没有找到 MLflow 运行环境，请先双击 "安装MLflow.cmd"。
  pause
  exit /b 1
)

echo 正在把 实验结果\ 下新增的 RUN 导入 MLflow（只读，不会改动实验结果）……
echo.
".venv\Scripts\python.exe" import_results.py
echo.
echo 如果 MLflow 服务正在运行，刷新浏览器页面即可看到新数据。
pause
