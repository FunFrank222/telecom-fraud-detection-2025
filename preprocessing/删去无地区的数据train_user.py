import pandas as pd
import os

# 获取数据目录
desktop = os.environ.get("FRAUD_DATA_DIR", "data")

# 原始文件路径
input_path = os.path.join(desktop, 'train_user.csv')
output_path = os.path.join(desktop, 'train_user_v1.csv')

# 读取 CSV 文件
df = pd.read_csv(input_path)

# ===== 数据清洗步骤 =====

# 保留 label 为数字 0 或 1 的行（严格判断）
df = df[df['label'].apply(lambda x: isinstance(x, (int, float)) and x in [0, 1])]

# 删除 city_name 和 county_name 缺失的行
df = df[df['city_name'].notna() & df['county_name'].notna()]

# 保存清洗后的数据
df.to_csv(output_path, index=False)

print(f" 数据清洗完成，已保存到：{output_path}")
