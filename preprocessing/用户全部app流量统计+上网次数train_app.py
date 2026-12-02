import pandas as pd
import os

# 获取数据目录
desktop = os.environ.get("FRAUD_DATA_DIR", "data")

# 输入和输出路径
input_path = os.path.join(desktop, "train_app_v1.csv")
output_path = os.path.join(desktop, "train_app_v2.csv")

# 读取数据
df = pd.read_csv(input_path, dtype={'phone_no_m': str, 'busi_name': str, 'flow': float, 'month_id': str})

# 统计总流量（按用户统计）
flow_total = df.groupby('phone_no_m')['flow'].sum().reset_index()
flow_total.rename(columns={'flow': 'total_flow'}, inplace=True)

# 统计用户上网总次数（每个月访问一个app算一次）
# 所以：按 phone_no_m, month_id, busi_name 去重，然后计数
unique_visits = df.drop_duplicates(subset=['phone_no_m', 'month_id', 'busi_name'])
visit_count = unique_visits.groupby('phone_no_m').size().reset_index(name='total_visit_times')

# 合并两个统计结果
result = pd.merge(flow_total, visit_count, on='phone_no_m')

# 保存为新文件
result.to_csv(output_path, index=False)

print(f"统计完成，结果已保存到：{output_path}")
