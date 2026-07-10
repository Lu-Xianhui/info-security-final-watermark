@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

echo ============================================================
echo   信息安全技术期末考查 — 环境配置脚本
echo   Tree-Ring vs Gaussian Shading 对比实验
echo ============================================================
echo.

:: ============================================================
:: 1. 检测 Python
:: ============================================================
echo [1/6] 检测 Python 环境...

where python >nul 2>&1
if %errorlevel% neq 0 (
    echo   [ERROR] 未找到 Python。请先安装 Anaconda 或 Python 3.11。
    echo   下载地址: https://www.anaconda.com/download
    pause
    exit /b 1
)

python --version
echo   [OK] Python 已安装

:: ============================================================
:: 2. 检测 conda（可选）
:: ============================================================
echo.
echo [2/6] 检测 conda...

where conda >nul 2>&1
if %errorlevel% equ 0 (
    echo   [OK] conda 已安装
    :: 尝试激活 py311 环境
    call conda activate py311 2>nul
    if %errorlevel% equ 0 (
        echo   [OK] 已激活 py311 环境
    ) else (
        echo   [INFO] py311 环境不存在，将使用当前 Python
    )
) else (
    echo   [INFO] 未安装 conda，将使用系统 Python
)

:: ============================================================
:: 3. 安装依赖
:: ============================================================
echo.
echo [3/6] 安装 Python 依赖包...

:: 优先使用 pip 镜像（国内加速）
set PIP_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple

echo   安装核心依赖...
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu -q
pip install diffusers transformers accelerate -q
pip install datasets scikit-learn scipy tqdm pillow matplotlib -q
pip install pycryptodome -q
pip install scikit-image -q

echo   [OK] 依赖安装完成

:: ============================================================
:: 4. 验证关键包
:: ============================================================
echo.
echo [4/6] 验证关键包导入...

python -c "import torch; print(f'  PyTorch {torch.__version__}'); print(f'  CUDA available: {torch.cuda.is_available()}')" 2>nul
if %errorlevel% neq 0 (
    echo   [WARN] PyTorch 导入失败，请检查安装
)
python -c "import diffusers; print('  diffusers OK')" 2>nul || echo   [WARN] diffusers 导入失败
python -c "import transformers; print('  transformers OK')" 2>nul || echo   [WARN] transformers 导入失败
python -c "from Crypto.Cipher import ChaCha20; print('  pycryptodome OK')" 2>nul || echo   [WARN] pycryptodome 导入失败
python -c "import sklearn; print('  scikit-learn OK')" 2>nul || echo   [WARN] scikit-learn 导入失败
python -c "from skimage.metrics import peak_signal_noise_ratio; print('  scikit-image OK')" 2>nul || echo   [WARN] scikit-image 导入失败

:: ============================================================
:: 5. 检查模型缓存
:: ============================================================
echo.
echo [5/6] 检查 Stable Diffusion 模型缓存...

set CACHE_DIR=%USERPROFILE%\.cache\huggingface\hub\models--runwayml--stable-diffusion-v1-5

if exist "%CACHE_DIR%" (
    echo   [OK] 模型缓存已找到: %CACHE_DIR%
    :: 检查关键组件
    for %%d in ("%CACHE_DIR%\snapshots") do (
        if exist %%d (
            echo   [OK] 模型文件存在
        ) else (
            echo   [WARN] snapshots 目录不存在，模型可能不完整
        )
    )
) else (
    echo   [WARN] 模型缓存未找到
    echo   请从组长处获取模型权重压缩包，解压到:
    echo   %CACHE_DIR%
    echo.
    echo   或者运行以下命令自动下载（需要联网，约5GB）:
    echo   python -c "from diffusers import StableDiffusionPipeline; pipe = StableDiffusionPipeline.from_pretrained('runwayml/stable-diffusion-v1-5')"
)

:: ============================================================
:: 6. 运行 smoke test
:: ============================================================
echo.
echo [6/6] 运行 smoke test 验证完整环境...

cd /d "%~dp0"
python smoke_test.py
if %errorlevel% equ 0 (
    echo.
    echo ============================================================
    echo   [SUCCESS] 环境配置完成！所有检查通过。
    echo.
    echo   下一步:
    echo     1. 运行实验: python run_cpu.py --num 50 --steps 20
    echo     2. 快速测试: python run_cpu.py --num 5 --steps 10
    echo ============================================================
) else (
    echo.
    echo ============================================================
    echo   [WARN] 部分检查未通过，请查看上方错误信息。
    echo   常见问题：
    echo     - 缺少 pycryptodome: pip install pycryptodome
    echo     - 缺少 scikit-image: pip install scikit-image
    echo     - 模型未下载: 联系组长获取权重
    echo ============================================================
)

pause
