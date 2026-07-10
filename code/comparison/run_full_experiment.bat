@echo off
chcp 65001 >nul
echo ============================================================
echo   完整实验：50步DDIM × 50图 × 3种攻击
echo   Tree-Ring vs Gaussian Shading
echo   预计耗时：45-60分钟 (RTX 5070 Ti)
echo ============================================================
echo.

:: 激活 conda 环境
call conda activate py311 2>nul
if %errorlevel% neq 0 (
    echo [WARN] conda activate py311 失败，尝试直接使用...
    set PYTHON=D:\Anaconda\envs\py311\python.exe
) else (
    set PYTHON=python
)

cd /d "%~dp0"

echo [1/3] 运行实验 (50步 × 50图, Clean+JPEG+Blur)...
echo.
%PYTHON% run_cpu.py --num 50 --steps 50 --output ./results/
if %errorlevel% neq 0 (
    echo [ERROR] 实验失败！请检查上方错误信息。
    pause
    exit /b 1
)

echo.
echo [2/3] 生成图表...
%PYTHON% generate_figures.py
if %errorlevel% neq 0 (
    echo [WARN] 图表生成失败，但实验结果已保存。
)

echo.
echo [3/3] 打印汇总...
%PYTHON% print_summary.py
if %errorlevel% neq 0 (
    echo [INFO] 汇总打印跳过，可手动查看 results/comparison_summary.json
)

echo.
echo ============================================================
echo   [DONE] 实验结果已保存至 results/
echo   图表已保存至 ..\report\figures\
echo   查看汇总：type results\comparison_summary.json
echo ============================================================
pause
