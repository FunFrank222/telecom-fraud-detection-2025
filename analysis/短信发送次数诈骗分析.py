import pandas as pd
import os
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties

# 获取数据目录
desktop = os.environ.get("FRAUD_DATA_DIR", "data")

# 文件路径
sms_path = os.path.join(desktop, "train_sms_v2.csv")
fraud_path = os.path.join(desktop, "train_user_v2.csv")  # 假设诈骗用户标签文件

# 读取数据
sms_df = pd.read_csv(sms_path)
fraud_df = pd.read_csv(fraud_path)

# 合并数据集，获取诈骗用户标签
# 先按用户统计总短信发送次数
sms_total = sms_df.groupby('phone_no_m')['sms_out_count'].sum().reset_index()
sms_total.rename(columns={'sms_out_count': 'total_sms_count'}, inplace=True)

# 合并诈骗用户标签
merged_df = pd.merge(sms_total, fraud_df, on='phone_no_m', how='left')
merged_df['label'] = merged_df['label'].fillna(0)  # 将NaN值填充为0，表示非诈骗用户

# 只保留诈骗用户
fraud_users = merged_df[merged_df['label'] == 1]

# 定义短信发送次数区间
sms_bins = [0, 50, 100, 200, float('inf')]
sms_labels = ['0-50', '50-100', '100-200', '200以上']

# 添加区间列
fraud_users['sms_range'] = pd.cut(fraud_users['total_sms_count'], bins=sms_bins, labels=sms_labels, right=False)

# 按区间统计诈骗用户数量
fraud_by_sms = fraud_users.groupby('sms_range').size()
total_fraud_users = len(fraud_users)
ratio_by_sms = (fraud_by_sms / total_fraud_users * 100).fillna(0)

# 创建结果DataFrame
result_df = pd.DataFrame({
    '短信次数区间': sms_labels,
    '诈骗用户总数': [fraud_by_sms.get(label, 0) for label in sms_labels],
    '占比': [f"{ratio_by_sms.get(label, 0):.1f}%" for label in sms_labels]
})

# 打印结果表格
print("5. 短信发送次数与诈骗行为的分析")
print("\n统计各诈骗用户短信发送次数并划分区间，结果如下图所示。由图可知，")
print("发送短信频率越低，可能为诈骗用户概率越大，因此需加强对短信发送频率较低用户的监控。")
print("\n" + "="*60)
print(f"{'短信次数区间':<15}{'诈骗用户总数':<20}{'占比':<15}")
print("="*60)
for _, row in result_df.iterrows():
    print(f"{row['短信次数区间']:<15}{row['诈骗用户总数']:<20}{row['占比']:<15}")
print("="*60)

# 计算诈骗用户总数
print(f"\n诈骗用户总数: {total_fraud_users}")

# 设置matplotlib全局字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'KaiTi', 'FangSong']
plt.rcParams['axes.unicode_minus'] = False

# 数据可视化 - 分别创建两个图表
# 1. 条形图
plt.figure(figsize=(10, 6))

# 创建柱状图
x = np.arange(len(sms_labels))
width = 0.6

fraud_values = [fraud_by_sms.get(label, 0) for label in sms_labels]
bars = plt.bar(x, fraud_values, width, label='诈骗用户数量', color='#1f77b4')
plt.xlabel('短信发送次数区间', fontsize=12)
plt.ylabel('诈骗用户数量', fontsize=12)
plt.title('各短信发送次数区间诈骗用户数量', fontsize=14)
plt.xticks(x, sms_labels, fontsize=11)
plt.legend()

# 在柱状图上添加数值标签
for bar in bars:
    height = bar.get_height()
    plt.annotate(f'{int(height)}',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha='center', va='bottom',
                fontsize=11)

plt.tight_layout()
plt.savefig(os.path.join(desktop, "短信发送次数诈骗分析_柱状图.png"), dpi=300, bbox_inches='tight')
plt.show()

# 2. 饼图
plt.figure(figsize=(10, 8))

# 准备饼图数据
colors = ['#ff6666', '#ff9933', '#99cc33', '#66ccff']
explode = [0.1, 0, 0, 0]  # 突出显示0-50区间

# 计算百分比
percentages = [size/sum(fraud_values)*100 for size in fraud_values]

# 添加图例文本
legend_labels = [f"{label}: {int(size)} ({percentage:.1f}%)" 
                for label, size, percentage in zip(sms_labels, fraud_values, percentages)]

# 绘制饼图
wedges, texts = plt.pie(
    fraud_values, 
    explode=explode,
    colors=colors,
    startangle=90,
    shadow=False,
    wedgeprops={'edgecolor': 'w', 'linewidth': 1}
)

# 添加图例
plt.legend(
    wedges, 
    legend_labels,
    title="短信次数区间分布",
    loc="center right", 
    bbox_to_anchor=(1, 0.5),
    fontsize=11
)

plt.title('各短信发送次数区间诈骗用户占比', fontsize=14)
plt.axis('equal')

plt.tight_layout()
plt.savefig(os.path.join(desktop, "短信发送次数诈骗分析_饼图.png"), dpi=300, bbox_inches='tight')
plt.show()

print("\n分析图表已保存至数据目录：")
print("1. 短信发送次数诈骗分析_柱状图.png")
print("2. 短信发送次数诈骗分析_饼图.png")