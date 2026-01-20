#!/bin/bash
# 一键启动脚本 - 自动设置并启动训练

set -e  # 任何错误就退出

echo "=========================================="
echo "太阳耀斑预测 - 一键启动"
echo "=========================================="

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 1. 检查工作目录
echo -e "${YELLOW}[1/5] 检查工作目录...${NC}"
if [ ! -f "train.csv" ]; then
    echo -e "${RED}❌ 错误: train.csv 不存在${NC}"
    echo "请确保在项目根目录运行此脚本"
    exit 1
fi
echo -e "${GREEN}✓ 工作目录正确${NC}"

# 2. 创建目录结构
echo -e "${YELLOW}[2/5] 创建目录结构...${NC}"
mkdir -p models utils scripts config results/{logs,checkpoints,predictions}
echo -e "${GREEN}✓ 目录创建完成${NC}"

# 3. 复制文件
echo -e "${YELLOW}[3/5] 复制文件...${NC}"

# 检查源文件
if [ ! -f "models-netcdf_model_complete.py" ]; then
    echo -e "${RED}❌ 错误: models-netcdf_model_complete.py 不存在${NC}"
    echo "请确保此文件在当前目录"
    exit 1
fi

if [ ! -f "utils-flare_loader_v2.py" ]; then
    echo -e "${RED}❌ 错误: utils-flare_loader_v2.py 不存在${NC}"
    exit 1
fi

if [ ! -f "scripts-train_flare_v2.py" ]; then
    echo -e "${RED}❌ 错误: scripts-train_flare_v2.py 不存在${NC}"
    exit 1
fi

if [ ! -f "config-config_flare_v2.yaml" ]; then
    echo -e "${RED}❌ 错误: config-config_flare_v2.yaml 不存在${NC}"
    exit 1
fi

# 复制文件
cp models-netcdf_model_complete.py models/model.py
cp utils-flare_loader_v2.py utils/data_loader.py
cp scripts-train_flare_v2.py scripts/train.py
cp config-config_flare_v2.yaml config/config.yaml

# 创建__init__.py
touch models/__init__.py
touch utils/__init__.py

echo -e "${GREEN}✓ 文件复制完成${NC}"

# 4. 运行诊断
echo -e "${YELLOW}[4/5] 运行诊断...${NC}"

if [ -f "diagnose.py" ]; then
    python diagnose.py
else
    echo -e "${YELLOW}⚠ diagnose.py 未找到，跳过诊断${NC}"
fi

# 5. 开始训练
echo -e "${YELLOW}[5/5] 开始训练...${NC}"
echo -e "${GREEN}✓ 启动训练脚本${NC}"
echo ""

python scripts/train.py --config config/config.yaml
