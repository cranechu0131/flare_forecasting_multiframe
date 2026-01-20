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

# 4. 创建Python虚拟环境
echo "🐍 创建虚拟环境..."
python3 -m venv venv
source venv/bin/activate

echo "✓ 虚拟环境激活"
echo ""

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