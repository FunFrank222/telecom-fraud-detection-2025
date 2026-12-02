import pandas as pd
import os
from tqdm import tqdm

# 获取数据目录
desktop = os.environ.get("FRAUD_DATA_DIR", "data")

# 路径设置
input_path = os.path.join(desktop, "train_voc_v3.csv")
output_path = os.path.join(desktop, "train_voc_v4.csv")

# 读取数据
df = pd.read_csv(input_path, dtype={
    'phone_no_m': str,
    'calltype_id': int,
    'call_dur': float,
    'city_name': str,
    'county_name': str
})

# 按用户分组
grouped = df.groupby('phone_no_m')

# 初始化结果列表
results = []

# tqdm 加进度条进行可视化
for phone, group in tqdm(grouped, desc="处理用户", unit="个"):
    call_in = (group['calltype_id'] == 2).sum()
    call_out = (group['calltype_id'] == 1).sum()
    total_call_dur = group['call_dur'].sum()
    call_ratio = call_in / (call_out + 1e-6)

    results.append({
        'phone_no_m': phone,
        'call_in': call_in,
        'call_out': call_out,
        'call_ratio': call_ratio,
        'total_call_dur': total_call_dur
    })

# 转换并保存结果
result_df = pd.DataFrame(results)
result_df.to_csv(output_path, index=False)

print(f"\n分析完成，结果保存为：{output_path}")
