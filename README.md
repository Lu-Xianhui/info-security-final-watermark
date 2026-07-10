# 信息安全技术期末考查 — Tree-Ring vs Gaussian Shading 数字水印对比

> **GitHub：** https://github.com/Lu-Xianhui/info-security-final-watermark
> **课程：** 2025年《信息安全技术》期末考查
> **选题：** 扩散模型数字水印方案对比（选项2：对比两篇CCF-A论文）
> **论文：**
> - Tree-Ring Watermarks (NeurIPS 2023) — 傅里叶频域环形水印
> - Gaussian Shading (CVPR 2024) — 分布保持采样水印

---

## 🖥️ 运行环境

| 组件 | 版本 |
|------|------|
| Python | 3.11 (conda: `py311`) |
| PyTorch | 2.10.0+cu130 |
| CUDA | 13.1 |
| GPU | NVIDIA GeForce RTX 5070 Ti (12GB) |
| diffusers | 0.39.0 |
| transformers | 4.53.2 |

**激活环境：** `conda activate py311` 或直接使用 `D:\Anaconda\envs\py311\python.exe`

---

## 📁 项目结构

```
Final/
├── README.md                        # 本文件
├── comparison/                      # 对比实验代码
│   ├── run_cpu.py                   # ★ 主入口：一键运行对比实验（推荐）
│   ├── run_comparison.py            # 完整参数版对比脚本
│   ├── download_and_test.py         # 环境验证 + 模型下载测试
│   ├── test_env.py                  # 最简环境测试
│   └── test_env2.py                 # 新版 diffusers API 环境测试
├── report/                          # LaTeX 课程报告
│   ├── main.tex                     # ★ 报告主文件
│   ├── SYSUReport.cls               # 中山大学报告模板
│   └── figures/
│       └── sysu.jpg                 # 校徽
├── Tree-ring/                       # Tree-Ring 论文源码
│   ├── 2305.20030v3.pdf            # 论文PDF
│   └── tree-ring-watermark-main/    # 源代码
└── Gaussian_shading/                # Gaussian Shading 论文源码
    ├── 2404.04956v3.pdf            # 论文PDF
    └── Gaussian-Shading-master/     # 源代码
```

---

## 🔧 环境配置

### 系统要求

- Python 3.11 (conda 环境 `py311` 已配置完毕)
- 操作系统：Windows 11
- GPU：NVIDIA GeForce RTX 5070 Ti (12GB, CUDA 13.1)
- 磁盘空间：~10GB（模型下载约4GB）

### 激活已有 conda 环境

```bash
# 环境已安装所有依赖，直接激活即可
conda activate py311

# 或直接使用完整路径
D:\Anaconda\envs\py311\python.exe your_script.py
```

### 依赖清单（已安装）

| 包名 | 版本 | 用途 |
|------|------|------|
| torch | 2.10.0+cu130 | 深度学习框架 (CUDA) |
| diffusers | 0.39.0 | Stable Diffusion 管线 |
| transformers | 4.53.2 | HuggingFace 模型库 |
| accelerate | 1.14.0 | 分布式推理加速 |
| datasets | 4.4.1 | 数据集加载 |
| scikit-learn | 1.8.0 | ROC/AUC 计算 |
| scipy | 1.17.1 | 统计分布 |
| pycryptodome | 3.23.0 | ChaCha20 流密码 |
| numpy | 2.4.3 | 数值计算 |

### (可选) 编译 LaTeX 报告需要 TeX Live / MiKTeX

---

## 🚀 运行实验

### 快速开始

```bash
cd comparison/

# 快速测试（10张图，10步，CPU约5分钟）
python run_cpu.py --num 10 --steps 10

# 完整实验（50张图，20步）
python run_cpu.py --num 50 --steps 20
```

### 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--num` | 50 | 测试图像数量 |
| `--steps` | 20 | DDIM 推理步数（CPU 推荐 10-20） |
| `--image_size` | 512 | 生成图像尺寸 |
| `--model` | `runwayml/stable-diffusion-v1-5` | SD 模型 ID |
| `--output` | `./results/` | 结果输出目录 |
| `--seed` | 42 | 随机种子 |
| `--attack_only` | `None` | 仅运行指定攻击 (`clean` 或 `jpeg`) |

### 使用完整参数版

```bash
# 更多参数控制
python run_comparison.py --num 50 --num_inference_steps 20 \
    --output ./results/ --method both

# 指定 JPEG 压缩攻击
python run_comparison.py --num 50 --num_inference_steps 20 \
    --jpeg_ratio 50 --output ./results/ --method both

# 仅运行 Tree-Ring
python run_comparison.py --method tree_ring --num 50

# 仅运行 Gaussian Shading  
python run_comparison.py --method gaussian_shading --num 50
```

### 首次使用：下载模型（仅需一次，~5GB）

**本实验最终使用 `runwayml/stable-diffusion-v1-5`。原论文使用 Stable Diffusion 2.1，但由于该模型访问受限（需授权），因此实验统一采用 Stable Diffusion 1.5，其潜变量空间结构一致，因此实验结果具有可比性。首次运行需要下载模型并缓存：**

```bash
# 1. 浏览器打开
https://huggingface.co/runwayml/stable-diffusion-v1-5

# 2. 注册/登录 HuggingFace
#    （如果模型页面需要授权，则点击 Accept/Agree）

# 3. 获取 Token（Read 权限）
https://huggingface.co/settings/tokens

conda activate py311
huggingface-cli login
# 粘贴 Token

# 4. 下载并缓存模型（仅第一次运行）
cd Final\comparison

python -c "import sys; sys.path.insert(0,'../Tree-ring/tree-ring-watermark-main'); sys.path.insert(0,'../Gaussian_shading/Gaussian-Shading-master'); from inverse_stable_diffusion import InversableStableDiffusionPipeline; pipe=InversableStableDiffusionPipeline.from_pretrained('runwayml/stable-diffusion-v1-5', torch_dtype='auto', safety_checker=None); print('OK: model cached')"
```

模型缓存于 `C:\Users\Harekaze\.cache\huggingface\hub\`，后续运行不再下载。

### 环境验证

```bash
# 测试基础环境
python test_env.py

# 验证模型加载 + DDIM 反演
python download_and_test.py
```

---

## 📊 输出结果

运行后 `results/` 目录下：

```
results/
├── comparison_clean.json        # 无攻击实验结果
├── comparison_jpeg50.json       # JPEG Q=50 攻击结果
├── comparison_blur4.json        # 高斯模糊（r=4）攻击结果
├── comparison_summary.json      # 汇总（包含所有攻击类型）
└── sample_images/               # 水印图像样本
    ├── no_watermark_000.png     # 无水印
    ├── tree_ring_000.png        # Tree-Ring 水印
    └── gaussian_shading_000.png # Gaussian Shading 水印
```

### 结果文件格式

```json
{
  "clean": {
    "tree_ring": {
      "auc": 0.9876,
      "tpr_at_1pct_fpr": 0.9234
    },
    "gaussian_shading": {
      "tpr_detection": 0.9800,
      "tpr_traceability": 0.9400,
      "mean_bit_accuracy": 0.9856
    }
  }
}
```

---

## 📝 编译报告

实验结果已整理至 `report/main.tex`，可直接使用 XeLaTeX 编译生成最终报告：

```bash
cd report/

# 使用 xelatex 编译（推荐）
xelatex main.tex
xelatex main.tex   # 运行两次以生成目录

# 或使用 latexmk 自动编译
latexmk -xelatex main.tex
```

编译输出：`report/main.pdf`

---

## 🔬 实验设计说明

### 对比方案

| 维度 | Tree-Ring | Gaussian Shading |
|------|-----------|-----------------|
| 嵌入域 | 傅里叶频域（FFT） | 空间域 |
| 嵌入方式 | 替换环形掩码FFT系数 | 截断高斯分布采样 |
| 性能保证 | 经验验证 | 可证明分布保持 |
| 信息容量 | 1-bit | 多-bit（用户追踪） |
| 安全机制 | 无密钥 | ChaCha20流密码 |

### 攻击条件

1. 无攻击（Clean）：直接DDIM反演检测
2. JPEG压缩（Q=50）：模拟社交媒体有损压缩
3. 高斯模糊（Gaussian Blur，r=4）：模拟图像后处理及失焦场景，用于测试空间域攻击下的鲁棒性。

### 评价指标

- **Tree-Ring：** AUC, TPR@1%FPR
- **Gaussian Shading：** TPR Detection, TPR Traceability, Mean Bit Accuracy

---

## ⚠️ 注意事项

### CPU 运行时间预估

| 图像数 | 推理步数 | 方法数 | 攻击数 | 预计耗时（CPU） |
|--------|----------|--------|--------|----------------|
| 10 | 10 | 2 | 3 | ~30 分钟 |
| 50 | 20 | 2 | 3 | ~4-6 小时 |
| 100 | 20 | 2 | 3 | ~8-12 小时 |

### 加快运行速度的建议

1. **减少推理步数：** `--model runwayml/stable-diffusion-v1-5`（SD 1.5 比 SD 2.1 更快）
2. **减少推理步数：** `--steps 10`（步数越少越快，但质量略降）
3. **仅测试一种攻击：** `--attack_only clean`
4. **仅测试一种方法：** 使用 `run_comparison.py --method tree_ring`

### 已知限制

- CPU 上 512×512 图像生成较慢（每张 ~30-60秒），建议首次运行使用 `--num 10 --steps 10` 测试
- 需要稳定的网络连接下载 Stable Diffusion 模型（~4GB）和 HuggingFace 数据集
- 如果 HuggingFace 数据集下载失败，代码会自动使用内置的 50 条提示词

---

## 📚 参考文献

1. Wen Y, Kirchenbauer J, Geiping J, et al. **Tree-Ring Watermarks: Fingerprints for Diffusion Images that are Invisible and Robust.** NeurIPS 2023.
2. Yang Z, Zeng K, Chen K, et al. **Gaussian Shading: Provable Performance-Lossless Image Watermarking for Diffusion Models.** CVPR 2024.
3. Rombach R, Blattmann A, Lorenz D, et al. **High-Resolution Image Synthesis with Latent Diffusion Models.** CVPR 2022.
4. Song J, Meng C, Ermon S. **Denoising Diffusion Implicit Models.** ICLR 2021.

---

## 👥 贡献者

本项目由三位组员共同完成，包括文献调研、实验代码编写、模型调试、数据分析、报告撰写与润色等工作。

---

**提交截止：2026年7月13日 23:59**
