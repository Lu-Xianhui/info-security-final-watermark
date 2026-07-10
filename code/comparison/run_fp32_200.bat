@echo off
chcp 65001 >nul
echo ============================================================
echo   完整实验：fp32精度 × 200张图 × 50步DDIM × 3种攻击
echo   Tree-Ring vs Gaussian Shading
echo   预计耗时：4-6小时 (RTX 5070 Ti, fp32)
echo ============================================================
echo.

call conda activate py311 2>nul

cd /d "%~dp0"

echo [1/3] 运行实验 (200张图, fp32, 50步)...
echo.
D:\Anaconda\envs\py311\python.exe run_cpu.py --num 200 --steps 50 --output ./results/
if %errorlevel% neq 0 (
    echo [ERROR] 实验失败！
    pause
    exit /b 1
)

echo.
echo [2/3] 生成图表...
D:\Anaconda\envs\py311\python.exe generate_figures.py

echo.
echo [3/3] 打印汇总...
D:\Anaconda\envs\py311\python.exe print_summary.py

echo.
echo ============================================================
echo   [DONE] 实验结果已保存至 results/
echo ============================================================
pause
