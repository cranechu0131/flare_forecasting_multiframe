# 一键启动脚本

## setup.sh (Linux/Mac)

将以下内容保存为 `setup.sh`，然后运行 `bash setup.sh`

```bash
#!/bin/bash

echo "=========================================="
echo "NetCDF太阳耀斑预测项目 - 自动化安装"
echo "=========================================="
echo ""

# 1. 创建项目目录结构
echo "📁 创建项目目录结构..."
mkdir -p solar_flare_netcdf
cd solar_flare_netcdf

# 创建所有必需的文件夹
mkdir -p data/{nc_files/{train,val,test},processed}
mkdir -p models
mkdir -p scripts
mkdir -p config
mkdir -p utils
mkdir -p results/{logs,checkpoints,predictions}

echo "✓ 目录结构创建完成"
echo ""

# 2. 创建配置文件
echo "⚙️ 创建配置文件..."

# config.yaml
cat > config/config.yaml << 'EOF'
# ============ 训练配置 ============
training:
  num_epochs: 100
  batch_size: 4              # 多卡: 16-32
  learning_rate: 1e-4
  weight_decay: 1e-5
  warmup_epochs: 5
  gradient_accumulation: 1
  
# ============ 模型配置 ============
model:
  in_channels: 13
  pretrained: true
  freeze_backbone: false
  dropout_rate: 0.3
  
# ============ 数据配置 ============
data:
  data_dir: "./data/nc_files"
  processed_dir: "./data/processed"
  num_workers: 4
  pin_memory: true
  
# ============ 优化器配置 ============
optimizer:
  name: "adam"
  betas: [0.9, 0.999]
  
# ============ 学习率调度 ============
scheduler:
  name: "cosine"
  T_max: 100
  eta_min: 1e-6
  
# ============ 其他配置 ============
misc:
  seed: 42
  mixed_precision: true
  device: "cuda"
  log_interval: 10
EOF

# data_config.yaml
cat > config/data_config.yaml << 'EOF'
netcdf:
  variables:
    - "BX"
    - "BY"
    - "BZ"
    - "B"
    - "ABSFLUX"
    - "LL"
    - "NN"
    - "AREA"
    - "XRFLUX"
    - "MFLUX"
    - "MESGC"
    - "MESGD"
    - "MESGF"
  
  label_var: "flare_class"
  
  normalization:
    method: "zscore"
    per_variable: true
EOF

echo "✓ 配置文件创建完成"
echo ""

# 3. 创建requirements.txt
echo "📦 创建依赖文件..."
cat > requirements.txt << 'EOF'
torch==2.0.1
torchvision==0.15.2
numpy==1.24.3
pandas==2.0.2
scikit-learn==1.2.2
xarray==2023.4.2
netCDF4==1.6.2
pyyaml==6.0
tensorboard==2.12.1
tqdm==4.65.0
Pillow==9.5.0
matplotlib==3.7.1
seaborn==0.12.2
wandb==0.14.0
EOF

echo "✓ 依赖文件创建完成"
echo ""



echo "✓ 虚拟环境激活"
conda activate youcheng

# 5. 安装依赖
echo "📥 安装依赖包..."
pip install --upgrade pip
pip install -r requirements.txt

echo "✓ 依赖安装完成"
echo ""

# 6. 验证安装
echo "✅ 验证安装..."
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import xarray; print(f'xarray: {xarray.__version__}')"
python -c "import torch.cuda; print(f'GPU数: {torch.cuda.device_count()}')"

echo ""
echo "=========================================="
echo "✨ 安装完成！"
echo "=========================================="
echo ""
echo "下一步:"
echo "1. 将NetCDF文件放入:"
echo "   - data/nc_files/train/"
echo "   - data/nc_files/val/"
echo "   - data/nc_files/test/"
echo ""
echo "2. 运行训练 (4卡GPU):"
echo "   python -m torch.distributed.launch --nproc_per_node=4 scripts/train_ddp.py"
echo ""
echo "3. 激活虚拟环境:"
echo "   source venv/bin/activate"
echo ""
```

---

## setup.bat (Windows)

将以下内容保存为 `setup.bat`，然后双击运行

```batch
@echo off
echo ==========================================
echo NetCDF太阳耀斑预测项目 - 自动化安装
echo ==========================================
echo.

echo 创建项目目录结构...
mkdir solar_flare_netcdf
cd solar_flare_netcdf

mkdir data\nc_files\train
mkdir data\nc_files\val
mkdir data\nc_files\test
mkdir data\processed
mkdir models
mkdir scripts
mkdir config
mkdir utils
mkdir results\logs
mkdir results\checkpoints
mkdir results\predictions

echo 创建虚拟环境...
python -m venv venv
call venv\Scripts\activate.bat

echo 创建requirements.txt...
(
echo torch==2.0.1
echo torchvision==0.15.2
echo numpy==1.24.3
echo pandas==2.0.2
echo scikit-learn==1.2.2
echo xarray==2023.4.2
echo netCDF4==1.6.2
echo pyyaml==6.0
echo tensorboard==2.12.1
echo tqdm==4.65.0
echo Pillow==9.5.0
echo matplotlib==3.7.1
echo seaborn==0.12.2
echo wandb==0.14.0
) > requirements.txt

echo 安装依赖...
pip install --upgrade pip
pip install -r requirements.txt

echo.
echo ✨ 安装完成！
echo.
echo 下一步:
echo 1. 虚拟环境已激活（venv\Scripts\activate.bat）
echo 2. 将NetCDF文件放入 data\nc_files\train, val, test
echo 3. 编辑 config/config.yaml 和 config/data_config.yaml
echo 4. 运行训练: python scripts/train_single.py
echo.
pause
```

---

## Python 快速启动脚本

保存为 `quick_start.py` 并运行 `python quick_start.py`

```python
#!/usr/bin/env python
"""
快速启动脚本 - 一次运行创建所有项目文件和目录
"""

import os
import sys
from pathlib import Path
import yaml

def create_directories():
    """创建项目目录"""
    dirs = [
        "data/nc_files/train",
        "data/nc_files/val",
        "data/nc_files/test",
        "data/processed",
        "models",
        "scripts",
        "config",
        "utils",
        "results/logs",
        "results/checkpoints",
        "results/predictions"
    ]
    
    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
    
    print("✓ 目录结构创建完成")


def create_config_files():
    """创建配置文件"""
    config = {
        'training': {
            'num_epochs': 100,
            'batch_size': 4,
            'learning_rate': 1e-4,
            'weight_decay': 1e-5,
            'warmup_epochs': 5,
            'gradient_accumulation': 1
        },
        'model': {
            'in_channels': 13,
            'pretrained': True,
            'freeze_backbone': False,
            'dropout_rate': 0.3
        },
        'data': {
            'data_dir': './data/nc_files',
            'processed_dir': './data/processed',
            'num_workers': 4,
            'pin_memory': True
        },
        'optimizer': {
            'name': 'adam',
            'betas': [0.9, 0.999]
        },
        'scheduler': {
            'name': 'cosine',
            'T_max': 100,
            'eta_min': 1e-6
        },
        'misc': {
            'seed': 42,
            'mixed_precision': True,
            'device': 'cuda',
            'log_interval': 10
        }
    }
    
    with open('config/config.yaml', 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    data_config = {
        'netcdf': {
            'variables': [
                'BX', 'BY', 'BZ', 'B', 'ABSFLUX',
                'LL', 'NN', 'AREA', 'XRFLUX',
                'MFLUX', 'MESGC', 'MESGD', 'MESGF'
            ],
            'label_var': 'flare_class',
            'normalization': {
                'method': 'zscore',
                'per_variable': True
            }
        }
    }
    
    with open('config/data_config.yaml', 'w') as f:
        yaml.dump(data_config, f, default_flow_style=False)
    
    print("✓ 配置文件创建完成")


def create_requirements():
    """创建requirements.txt"""
    requirements = [
        "torch==2.0.1",
        "torchvision==0.15.2",
        "numpy==1.24.3",
        "pandas==2.0.2",
        "scikit-learn==1.2.2",
        "xarray==2023.4.2",
        "netCDF4==1.6.2",
        "pyyaml==6.0",
        "tensorboard==2.12.1",
        "tqdm==4.65.0",
        "Pillow==9.5.0",
        "matplotlib==3.7.1",
        "seaborn==0.12.2",
        "wandb==0.14.0",
    ]
    
    with open('requirements.txt', 'w') as f:
        f.write('\n'.join(requirements))
    
    print("✓ requirements.txt创建完成")


def create_init_files():
    """创建__init__.py文件"""
    init_dirs = ['models', 'utils']
    
    for dir_path in init_dirs:
        init_file = Path(dir_path) / '__init__.py'
        init_file.touch()
    
    print("✓ __init__.py文件创建完成")


def create_gitignore():
    """创建.gitignore"""
    gitignore = """# 数据
data/nc_files/
data/processed/

# 模型
results/
*.pth
*.pt

# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
env/
venv/

# IDE
.vscode/
.idea/
*.swp
*.swo

# OS
.DS_Store
Thumbs.db

# 日志
*.log
wandb/
"""
    
    with open('.gitignore', 'w') as f:
        f.write(gitignore)
    
    print("✓ .gitignore创建完成")


def main():
    print("=" * 50)
    print("NetCDF太阳耀斑预测 - 快速启动")
    print("=" * 50)
    print()
    
    try:
        create_directories()
        create_config_files()
        create_requirements()
        create_init_files()
        create_gitignore()
        
        print()
        print("=" * 50)
        print("✨ 项目框架创建完成！")
        print("=" * 50)
        print()
        print("下一步:")
        print("1. 复制所有代码文件到相应目录")
        print("2. 安装依赖: pip install -r requirements.txt")
        print("3. 将NetCDF文件放入 data/nc_files/{train,val,test}/")
        print("4. 运行训练: python scripts/train_ddp.py")
        print()
        
    except Exception as e:
        print(f"❌ 出错: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
```

---

## 📊 项目快速启动清单

### Step 1: 快速启动

**选择以下任一方式:**

```bash
# 方式1: Bash脚本 (Linux/Mac)
bash setup.sh

# 方式2: Batch脚本 (Windows)
setup.bat

# 方式3: Python脚本 (全平台)
python quick_start.py
```

### Step 2: 复制代码文件

从 `Complete-Project-Files.md` 复制以下文件:

```
models/
  ├── __init__.py
  └── model.py

utils/
  ├── __init__.py
  ├── data_loader.py
  ├── metrics.py
  └── augmentation.py

scripts/
  ├── train_ddp.py (★多卡推荐)
  ├── train_single.py
  └── infer.py
```

### Step 3: 数据准备

```bash
# 将NetCDF文件放入
ls data/nc_files/train/     # ≥ 1000 files
ls data/nc_files/val/       # ≥ 200 files
ls data/nc_files/test/      # ≥ 200 files
```

### Step 4: 训练

```bash
# 激活虚拟环境
source venv/bin/activate    # Linux/Mac
venv\Scripts\activate       # Windows

# 多卡GPU训练 (推荐)
python -m torch.distributed.launch --nproc_per_node=4 scripts/train_ddp.py

# 或单卡训练
python scripts/train_single.py
```

### Step 5: 监控训练

```bash
tensorboard --logdir results/logs --port 6006
```

---

## 📝 文件清单

运行上面的脚本后，你会得到这个结构:

```
solar_flare_netcdf/
├── data/
│   ├── nc_files/
│   │   ├── train/          ← 放入训练NetCDF文件
│   │   ├── val/            ← 放入验证NetCDF文件
│   │   └── test/           ← 放入测试NetCDF文件
│   └── processed/
├── models/
│   ├── __init__.py         ← 复制 (空文件)
│   └── model.py            ← 复制 (核心模型)
├── utils/
│   ├── __init__.py         ← 复制 (空文件)
│   ├── data_loader.py      ← 复制 (数据加载)
│   ├── metrics.py          ← 复制 (评估指标)
│   └── augmentation.py     ← 复制 (数据增强)
├── scripts/
│   ├── train_ddp.py        ← 复制 (★多卡训练)
│   ├── train_single.py     ← 复制 (单卡训练)
│   └── infer.py            ← 复制 (推理脚本)
├── config/
│   ├── config.yaml         ← 自动创建
│   └── data_config.yaml    ← 自动创建
├── results/
│   ├── logs/               ← TensorBoard日志
│   ├── checkpoints/        ← 模型检查点
│   └── predictions/        ← 推理结果
├── venv/                   ← 虚拟环境
├── requirements.txt        ← 自动创建
├── .gitignore             ← 自动创建
└── README.md              ← 建议添加
```

---

## ✅ 验证安装

运行以下命令验证环境:

```bash
# 激活虚拟环境
source venv/bin/activate

# 验证PyTorch
python -c "import torch; print(f'PyTorch: {torch.__version__}, GPU: {torch.cuda.is_available()}')"

# 验证xarray
python -c "import xarray; print(f'xarray: {xarray.__version__}')"

# 检查GPU数量
python -c "import torch; print(f'可用GPU数: {torch.cuda.device_count()}')"

# 查看GPU信息
nvidia-smi
```

---

## 🚀 开始训练

```bash
# 确保虚拟环境已激活
source venv/bin/activate

# 4卡GPU训练 (推荐 - 6小时完成100 epochs)
python -m torch.distributed.launch --nproc_per_node=4 scripts/train_ddp.py

# 或使用所有可用GPU
python -m torch.distributed.launch --nproc_per_node=auto scripts/train_ddp.py

# 单卡训练备选
python scripts/train_single.py
```

---

**一键启动完成！现在你可以立即开始训练！** 🎉
