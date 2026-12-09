@echo off
chcp 65001 >nul
cd /d "%~dp0"
title 安装 MLflow 运行环境

echo 这一步会：
echo   1) 在本文件夹创建项目专用虚拟环境 .venv（不影响系统全局 Python）
echo   2) 从网络下载并安装 MLflow 及其依赖（约 650 MB，需要几分钟）
echo.
echo 只在第一次使用、或把项目换到新电脑时需要执行。
echo.

if not exist ".venv\Scripts\python.exe" (
  echo [1/3] 创建虚拟环境……
  if exist "D:\biancheng\python\python.exe" (
    "D:\biancheng\python\python.exe" -m venv ".venv"
  ) else (
    python -m venv ".venv"
  )
)

echo [2/3] 安装 MLflow……
".venv\Scripts\python.exe" -m pip install --only-binary :all: --progress-bar off mlflow

echo [3/3] 检查安装……
".venv\Scripts\python.exe" -c "import mlflow; print('MLflow', mlflow.__version__, '安装成功')"

echo.
echo 安装结束。以后直接双击 "启动MLflow.cmd" 即可。
pause
