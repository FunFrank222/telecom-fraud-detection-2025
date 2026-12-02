import pandas as pd
import os

# 获取数据目录
desktop = os.environ.get("FRAUD_DATA_DIR", "data")

# 文件路径
input_path = os.path.join(desktop, "train_sms_v1.csv")
output_path = os.path.join(desktop, "train_sms_v2.csv")

# 读取数据（指定时间字段解析）
df = pd.read_csv(input_path, parse_dates=['request_datetime'])

# 提取年月作为 month_id（格式：YYYYMM）
df['month_id'] = df['request_datetime'].dt.strftime('%Y%m')

# 过滤发短信的记录（calltype_id == 1）
df_out = df[df['calltype_id'] == 1]

# 按用户和月份统计发送次数
result = df_out.groupby(['phone_no_m', 'month_id']).size().reset_index(name='sms_out_count')

# 保存结果
result.to_csv(output_path, index=False)

print(f"短信发送次数统计完成，结果保存至：{output_path}")
