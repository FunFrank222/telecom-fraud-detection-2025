import pandas as pd
import os

# 获取数据目录
desktop = os.environ.get("FRAUD_DATA_DIR", "data")

# 文件路径设置
user_file = os.path.join(desktop, 'train_user.csv')  # 用户数据(CSV)
sms_file = os.path.join(desktop, 'train_sms.csv')  # 短信数据(CSV)
output_file = os.path.join(desktop, 'train_sms_v1.csv')  # 输出文件

try:
    # 步骤1：从train_user中找出被删除的phone_no_m（city_name或county_name为空的记录）
    df_user = pd.read_csv(user_file)

    # 检查必要列是否存在
    required_cols = ['city_name', 'county_name', 'phone_no_m']
    missing_cols = [col for col in required_cols if col not in df_user.columns]
    if missing_cols:
        print(f"错误：train_user文件中缺少以下列: {', '.join(missing_cols)}")
        exit()

    # 找出被删除的记录（city_name或county_name为空）
    deleted_records = df_user[df_user['city_name'].isna() | df_user['county_name'].isna()]

    # 获取需要删除的phone_no_m（转为字符串并去重）
    phone_to_delete = set(
        deleted_records['phone_no_m']
        .dropna()  # 删除空值
        .astype(str)  # 转为字符串
        .str.strip()  # 去除前后空格
    )
    print(f"找到 {len(phone_to_delete)} 个需要删除的phone_no_m")

    # 步骤2：处理train_sms文件
    df_sms = pd.read_csv(sms_file)

    if 'phone_no_m' not in df_sms.columns:
        print("错误：train_sms文件中缺少'phone_no_m'列")
        exit()

    # 统一phone_no_m格式为字符串（确保匹配准确）
    df_sms['phone_no_m'] = df_sms['phone_no_m'].astype(str).str.strip()

    # 保留不在删除列表中的记录
    df_sms_cleaned = df_sms[~df_sms['phone_no_m'].isin(phone_to_delete)]

    # 保存结果
    df_sms_cleaned.to_csv(output_file, index=False)

    # 打印处理结果
    print("\n" + "=" * 50)
    print(f"原始数据量: {len(df_sms):,} 行")
    print(f"处理后数据量: {len(df_sms_cleaned):,} 行")
    print(f"删除行数: {len(df_sms) - len(df_sms_cleaned):,} 行")
    print(f"结果已保存到:\n{output_file}")
    print("=" * 50)

except FileNotFoundError as e:
    print(f"文件未找到错误: {str(e)}")
except pd.errors.EmptyDataError:
    print("错误：CSV文件为空或格式不正确")
except Exception as e:
    print(f"处理过程中发生错误: {str(e)}")