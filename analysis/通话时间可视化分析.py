import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import calmap
import seaborn as sns
from datetime import datetime
from matplotlib.font_manager import FontProperties

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'KaiTi', 'FangSong']
plt.rcParams['axes.unicode_minus'] = False

# 获取数据目录
desktop = os.environ.get("FRAUD_DATA_DIR", "data")

# 输入路径
input_path = os.path.join(desktop, "train_voc_v3.csv")

# 读取数据
print("正在读取数据...")
# 添加low_memory=False解决DtypeWarning
df = pd.read_csv(input_path, parse_dates=['start_datetime'], low_memory=False)

# 数据预处理
print("正在处理数据...")

# 1. 按日期统计通话次数 - 用于日历图
df['date'] = df['start_datetime'].dt.date
daily_counts = df.groupby('date').size()
daily_counts.index = pd.to_datetime(daily_counts.index)

# 2. 按用户统计呼出次数 - 用于柱状图
call_out_counts = df[df['calltype_id'] == 1].groupby('phone_no_m').size().reset_index(name='call_out_count')

# 3. 计算用户通话时间间隔 - 用于曲线图
# 按用户和时间排序
df_sorted = df.sort_values(['phone_no_m', 'start_datetime'])
# 计算同一用户相邻通话的时间间隔（小时）
df_sorted['next_call'] = df_sorted.groupby('phone_no_m')['start_datetime'].shift(-1)
df_sorted['time_interval'] = (df_sorted['next_call'] - df_sorted['start_datetime']).dt.total_seconds() / 3600
# 过滤有效的时间间隔（去除最后一次通话和异常值）
valid_intervals = df_sorted[df_sorted['time_interval'].notna() & (df_sorted['time_interval'] < 168)]  # 一周以内

# 创建可视化
print("正在生成可视化图表...")

# 1. 日历热力图 - 展示每日通话量
plt.figure(figsize=(16, 10))
plt.suptitle('时间特征分布日历图', fontsize=16)
plt.title('用户通话时间模式 - 日历热力图', fontsize=14)

# 获取数据的年份
year = daily_counts.index.year.unique()[0]

# 创建日历热力图 - 修改这部分代码以适应不同版本的calmap
try:
    ax = calmap.yearplot(daily_counts, year=year, cmap='viridis', fillcolor='whitesmoke')
    
    # 尝试获取colorbar - 处理不同版本的calmap返回值
    if hasattr(ax, 'ravel'):  # 如果ax是数组
        plt.colorbar(ax.ravel()[0].get_children()[1], ax=ax.ravel().tolist(), orientation='horizontal', label='通话次数')
    else:  # 如果ax是单个Axes对象
        # 找到热力图对象
        for child in ax.get_children():
            if isinstance(child, plt.cm.ScalarMappable):
                plt.colorbar(child, ax=ax, orientation='horizontal', label='通话次数')
                break
except Exception as e:
    print(f"日历热力图生成出错: {e}")
    # 使用替代方案 - 简单的按月份分组柱状图
    monthly_counts = df.groupby(df['start_datetime'].dt.strftime('%Y-%m')).size()
    plt.figure(figsize=(16, 8))
    monthly_counts.plot(kind='bar', color='skyblue')
    plt.title('按月份统计的通话次数', fontsize=14)
    plt.xlabel('月份')
    plt.ylabel('通话次数')
    plt.xticks(rotation=45)
    plt.grid(axis='y', linestyle='--', alpha=0.7)

# 保存日历图
calendar_path = os.path.join(desktop, "通话时间日历图.png")
plt.savefig(calendar_path, dpi=300, bbox_inches='tight')
plt.close()

# 2. 通话时间间隔分布曲线图
plt.figure(figsize=(12, 6))
plt.title('用户通话时间间隔分布', fontsize=14)

# 使用KDE图展示时间间隔分布
sns.histplot(valid_intervals['time_interval'], kde=True, bins=50)
plt.xlabel('通话时间间隔（小时）')
plt.ylabel('用户数量')
plt.grid(True, linestyle='--', alpha=0.7)

# 保存时间间隔分布图
interval_path = os.path.join(desktop, "通话时间间隔分布.png")
plt.savefig(interval_path, dpi=300, bbox_inches='tight')
plt.close()

# 3. 呼出次数分布柱状图
plt.figure(figsize=(12, 6))
plt.title('用户呼出次数分布', fontsize=14)

# 限制呼出次数范围，便于可视化
call_out_filtered = call_out_counts[call_out_counts['call_out_count'] <= 50]  # 只展示50次以内的
sns.histplot(call_out_filtered['call_out_count'], bins=50, kde=False)
plt.xlabel('呼出次数')
plt.ylabel('用户数量')
plt.grid(True, linestyle='--', alpha=0.7)

# 保存呼出次数分布图
call_out_path = os.path.join(desktop, "用户呼出次数分布.png")
plt.savefig(call_out_path, dpi=300, bbox_inches='tight')
plt.close()

# 4. 组合图 - 将两个图合并展示（不包含日历热力图，避免出错）
plt.figure(figsize=(16, 8))

# 添加通话时间间隔分布
plt.subplot(1, 2, 1)
plt.title('用户通话时间间隔分布', fontsize=14)
sns.histplot(valid_intervals['time_interval'], kde=True, bins=30)
plt.xlabel('通话时间间隔（小时）')
plt.ylabel('用户数量')
plt.grid(True, linestyle='--', alpha=0.7)

# 添加呼出次数分布
plt.subplot(1, 2, 2)
plt.title('用户呼出次数分布', fontsize=14)
sns.histplot(call_out_filtered['call_out_count'], bins=30, kde=False)
plt.xlabel('呼出次数')
plt.ylabel('用户数量')
plt.grid(True, linestyle='--', alpha=0.7)

plt.tight_layout()
plt.suptitle('通话时间特征分析', fontsize=16, y=1.05)

# 保存组合图
combined_path = os.path.join(desktop, "通话时间特征分析组合图.png")
plt.savefig(combined_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"\n分析完成！图表已保存至数据目录：")
print(f"1. 通话时间日历图: {calendar_path}")
print(f"2. 通话时间间隔分布: {interval_path}")
print(f"3. 用户呼出次数分布: {call_out_path}")
print(f"4. 通话时间特征分析组合图: {combined_path}")

# 输出一些统计信息
print("\n数据统计信息:")
print(f"总通话记录数: {len(df)}")
print(f"总用户数: {df['phone_no_m'].nunique()}")
print(f"平均每日通话次数: {daily_counts.mean():.2f}")
print(f"平均用户呼出次数: {call_out_counts['call_out_count'].mean():.2f}")
print(f"平均通话时间间隔(小时): {valid_intervals['time_interval'].mean():.2f}")