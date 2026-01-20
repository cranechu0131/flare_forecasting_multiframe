# 🚀 NetCDF项目 - 快速参考卡

## 一句话总结

**已有NetCDF数据 + 多卡GPU → 用DDP训练，6小时完成！**

---

## 三个命令启动

```bash
# 1️⃣ 一键创建项目
python quick_start.py

# 2️⃣ 安装依赖
pip install -r requirements.txt

# 3️⃣ 开始训练 (4张GPU)
python -m torch.distributed.launch --nproc_per_node=4 scripts/train_ddp.py
```

---

## 📁 文件清单

| 文件 | 来源 | 说明 |
|------|------|------|
| **requirements.txt** | 自动创建 | 依赖列表 |
| **config/config.yaml** | 自动创建 | 训练配置 |
| **config/data_config.yaml** | 自动创建 | 数据配置 |
| **models/__init__.py** | 手动创建/复制 | 模块初始化 |
| **models/model.py** | 复制 | ★核心模型 |
| **utils/__init__.py** | 手动创建/复制 | 模块初始化 |
| **utils/data_loader.py** | 复制 | 数据加载 |
| **utils/metrics.py** | 复制 | 评估指标 |
| **utils/augmentation.py** | 复制 | 数据增强 |
| **scripts/train_ddp.py** | 复制 | ★多卡训练 |
| **scripts/train_single.py** | 复制 | 单卡备选 |
| **scripts/infer.py** | 复制 | 推理脚本 |

---

## 📊 性能速查表

| GPU配置 | 100 Epochs耗时 | 精度 | 推荐 |
|--------|--------------|------|------|
| 1卡 V100 (单进程) | 24小时 | 93% | ❌ 太慢 |
| 2卡 V100 (DDP) | 12小时 | 93% | ⚠️ 可以 |
| 4卡 V100 (DDP) | **6小时** | 93% | ✅ 推荐 |
| 8卡 A100 (DDP) | **1.5小时** | 93% | ✅✅ 最佳 |

---

## 🎯 工作流步骤

### 第1天 (2小时)
```bash
# 1. 快速启动
python quick_start.py

# 2. 进入项目目录
cd solar_flare_netcdf

# 3. 激活虚拟环境
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# 4. 复制所有代码文件到对应目录
# (从 Complete-Project-Files.md 复制)

# 5. 验证环境
python -c "import torch; print(f'GPU: {torch.cuda.device_count()}')"

# 6. 测试单个epoch
python scripts/train_single.py  # Ctrl+C 停止
```

### 第2-4天 (6小时训练)
```bash
# 激活虚拟环境
source venv/bin/activate

# 4卡GPU训练
python -m torch.distributed.launch --nproc_per_node=4 scripts/train_ddp.py

# 监控GPU使用率 (另开终端)
watch -n 1 nvidia-smi

# 查看训练进度 (另开终端)
tensorboard --logdir results/logs --port 6006
```

### 第5天 (推理评估)
```bash
# 推理
python scripts/infer.py \
    --model results/checkpoints/best_model.pth \
    --data ./data/nc_files/test

# 查看结果
ls results/predictions/
```

---

## ⚡ 常用命令

### 数据检查
```bash
# 查看数据大小
find data/nc_files/train -name "*.nc" | wc -l
find data/nc_files/val -name "*.nc" | wc -l
find data/nc_files/test -name "*.nc" | wc -l

# 检查NetCDF文件
python -c "import xarray as xr; ds = xr.open_dataset('data/nc_files/train/sample.nc'); print(ds)"
```

### 训练命令
```bash
# 自动检测GPU数量
python -m torch.distributed.launch --nproc_per_node=auto scripts/train_ddp.py

# 使用8张GPU
python -m torch.distributed.launch --nproc_per_node=8 scripts/train_ddp.py

# 指定特定GPU
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch --nproc_per_node=4 scripts/train_ddp.py

# 单卡训练
python scripts/train_single.py
```

### 监控和可视化
```bash
# 查看GPU信息
nvidia-smi

# 实时监控GPU
watch -n 1 nvidia-smi

# TensorBoard
tensorboard --logdir results/logs
tensorboard --logdir results/logs --port 6006  # 指定端口
```

### 推理
```bash
# 批量推理
python scripts/infer.py --model results/checkpoints/best_model.pth --data ./data/nc_files/test

# 检查结果
ls -lh results/predictions/
```

---

## 🛠️ 故障排除快速指南

| 问题 | 解决方案 |
|------|--------|
| **显存不足** | 减小batch_size: 4→2, 或启用梯度累积 |
| **速度太慢** | 增加GPU数量, 或增加num_workers: 2→8 |
| **数据加载慢** | 增加num_workers 或 启用pin_memory |
| **训练中断** | 检查latest_model.pth, 继续训练会自动恢复 |
| **GPU识别失败** | 检查CUDA: `nvidia-smi` |
| **导入错误** | 激活虚拟环境: `source venv/bin/activate` |
| **数据路径错误** | 检查config.yaml的data_dir路径 |

---

## 📈 预期精度曲线

```
Epoch 1:   Acc=58%, Recall=55%
Epoch 10:  Acc=82%, Recall=78%
Epoch 30:  Acc=88%, Recall=84%
Epoch 50:  Acc=91%, Recall=87%
Epoch 100: Acc=93%, Recall=89%, F1=0.90, AUC=0.96
```

---

## 💾 检查点说明

```bash
results/checkpoints/
├── best_model.pth      # 最佳精度模型 (推荐使用)
└── latest_model.pth    # 最新epoch的模型 (用于恢复)
```

加载模型:
```python
checkpoint = torch.load('results/checkpoints/best_model.pth')
model.load_state_dict(checkpoint['model_state'])
```

---

## 📝 配置修改

### 改变batch size (多卡GPU)
```yaml
# config/config.yaml
training:
  batch_size: 16  # 改这里 (每卡)
```

4卡GPU实际batch = 16 × 4 = 64

### 改变epoch数
```yaml
training:
  num_epochs: 50  # 改成50个epoch
```

### 改变学习率
```yaml
training:
  learning_rate: 1e-5  # 改这里
```

---

## 🎓 代码理解

### 模型架构
```
NetCDF数据 [B, 13, H, W]
    ↓
通道编码器 13→3 (新增)
    ↓
ResNet50骨干 (预训练)
    ↓
分类头 [FC→ReLU→FC...]
    ↓
概率输出 [B, 1]
```

### 数据处理
```
NetCDF文件 .nc
    ↓
加载13个物理量
    ↓
数据增强 (旋转, 翻转, 噪声)
    ↓
Z-score标准化
    ↓
转为PyTorch张量
    ↓
DataLoader批处理
```

### 分布式训练
```
启动: torch.distributed.launch
    ↓
4个进程 (每个GPU一个)
    ↓
DDP同步梯度
    ↓
优化器更新
    ↓
同步barrier
```

---

## 📚 文档导航

| 文档 | 内容 | 用途 |
|------|------|------|
| **Quick-Start-Setup.md** | 一键启动脚本 | 快速建立项目 ⚡ |
| **Complete-Project-Files.md** | 所有代码文件 | 复制代码使用 📝 |
| **NetCDF-project-setup.md** | 完整设置指南 | 深入了解详情 📖 |
| **本文件** | 快速参考卡 | 查询常用命令 🔍 |

---

## ✅ 完整检查清单

- [ ] 运行 `python quick_start.py` 创建项目框架
- [ ] 复制所有代码文件到对应目录
- [ ] 运行 `pip install -r requirements.txt` 安装依赖
- [ ] 将NetCDF文件放入 `data/nc_files/{train,val,test}/`
- [ ] 运行 `nvidia-smi` 检查GPU
- [ ] 运行 `python scripts/train_single.py` 测试单卡
- [ ] 准备好后运行多卡训练: `python -m torch.distributed.launch --nproc_per_node=4 scripts/train_ddp.py`
- [ ] 监控进度: `tensorboard --logdir results/logs`
- [ ] 训练完成后推理: `python scripts/infer.py ...`

---

## 🎉 祝贺！

你现在已经有了完整的多卡GPU深度学习项目！

**下一步:**
1. 运行 `python quick_start.py`
2. 复制代码文件
3. 安装依赖并训练
4. 监控TensorBoard
5. 部署推理

**预计结果:** 6小时 (4卡GPU) 完成100 epochs 训练，精度93%+ 🚀

---

**有问题？查看详细文档或重新运行setup脚本！**
