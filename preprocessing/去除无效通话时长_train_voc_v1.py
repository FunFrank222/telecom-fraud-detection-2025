import pandas as pd
import os

# 获取数据目录
desktop = os.environ.get("FRAUD_DATA_DIR", "data")

# 输入输出路径
input_path = os.path.join(desktop, "train_voc_v1.csv")
output_path = os.path.join(desktop, "train_voc_v3.csv")

# 读取数据
df = pd.read_csv(input_path)

# 删除通话时长 <= 1 秒的记录
df_filtered = df[df['call_dur'] > 1]

# 保存为新文件
df_filtered.to_csv(output_path, index=False)

print(f"已过滤通话时长小于等于1秒的数据，结果保存为：{output_path}")
