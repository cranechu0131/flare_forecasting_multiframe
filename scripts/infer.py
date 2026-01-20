import torch
import numpy as np
import xarray as xr
from pathlib import Path
import glob
import argparse
import sys
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.model import NetCDFFlarePredictor


def infer(model_path: str, data_dir: str, output_dir: str = 'results/predictions'):
    """推理"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 加载模型
    model = NetCDFFlarePredictor()
    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict) and 'model_state' in checkpoint:
        model.load_state_dict(checkpoint['model_state'])
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(device)
    model.eval()
    
    # 获取NetCDF文件
    nc_files = sorted(glob.glob(f"{data_dir}/**/*.nc", recursive=True))
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results = []
    
    with torch.no_grad():
        for nc_file in tqdm(nc_files, desc="Inferring"):
            ds = xr.open_dataset(nc_file)
            
            # 加载数据
            variables = ["BX", "BY", "BZ", "B", "ABSFLUX", "LL", "NN", "AREA", "XRFLUX", "MFLUX", "MESGC", "MESGD", "MESGF"]
            data = np.stack([ds[var].values.astype(np.float32) for var in variables])
            data = torch.from_numpy(data).unsqueeze(0).to(device)
            
            # 推理
            output = model(data)
            prob = output.cpu().numpy()[0, 0]
            
            results.append({
                'file': nc_file,
                'probability': float(prob),
                'prediction': int(prob >= 0.5)
            })
            
            ds.close()
    
    # 保存结果
    np.save(output_dir / 'predictions.npy', results)
    
    # 打印统计
    total = len(results)
    positive = sum(1 for r in results if r['prediction'] == 1)
    print(f"总样本: {total}")
    print(f"正样本: {positive} ({100*positive/total:.1f}%)")
    print(f"结果已保存到: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, help='模型路径')
    parser.add_argument('--data', required=True, help='数据目录')
    parser.add_argument('--output', default='results/predictions')
    args = parser.parse_args()
    
    infer(args.model, args.data, args.output)