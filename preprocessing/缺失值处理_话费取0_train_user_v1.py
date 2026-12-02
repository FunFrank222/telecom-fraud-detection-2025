import pandas as pd
import os

# 设置文件路径

#疯狂星期四


desktop = os.environ.get("FRAUD_DATA_DIR", "data")
input_file = os.path.join(desktop, 'train_user_v1.csv')
output_file = os.path.join(desktop, 'train_user_v2.csv')

# 定义需要填充的列名列表
arpu_columns = [
    'arpu_201908', 'arpu_201909', 'arpu_201910',
    'arpu_201911', 'arpu_201912', 'arpu_202001',
    'arpu_202002', 'arpu_202003'
]

try:
    # 读取CSV文件
    df = pd.read_csv(input_file)

    # 检查并填充指定列的空值为0
    for col in arpu_columns:
        if col in df.columns:
            df[col] = df[col].fillna(0)
        else:
            print(f"警告: 列 '{col}' 不存在，已跳过")

    # 保存处理后的数据为CSV
    df.to_csv(output_file, index=False)
    print(f"数据处理完成，结果已保存到:\n{output_file}")

    # 打印填充统计信息
    print("\n空缺值填充统计:")
    for col in arpu_columns:
        if col in df.columns:
            na_count = df[col].isna().sum()
            print(f"{col}: {na_count} 个缺失值")

except FileNotFoundError:
    print(f"错误: 未找到输入文件 {input_file}")
except Exception as e:
    print(f"处理过程中发生错误: {str(e)}")
