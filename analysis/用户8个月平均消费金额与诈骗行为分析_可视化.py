import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from matplotlib import rcParams

# 设置中文字体和显示参数
plt.rcParams['font.sans-serif'] = ['SimHei']  # Windows系统使用黑体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
rcParams.update({'figure.autolayout': True})  # 自动调整布局

# 文件路径设置
desktop = os.environ.get("FRAUD_DATA_DIR", "data")
input_file = os.path.join(desktop, 'train_user_v2.csv')

# 定义分析列
arpu_columns = [
    'arpu_201908', 'arpu_201909', 'arpu_201910',
    'arpu_201911', 'arpu_201912', 'arpu_202001',
    'arpu_202002', 'arpu_202003'
]

try:
    # 1. 数据加载与预处理
    df = pd.read_csv(input_file)
    print(f"数据加载成功，共{len(df)}条记录")

    # 2. 计算平均消费并修复分类数据错误
    df['avg_arpu'] = df[arpu_columns].mean(axis=1)

    # 修正区间划分（解决重复标签问题）
    bins = [0, 50, 100, 150, 200, 300, 500, 1000, np.inf]
    labels = ['0-50', '50-100', '100-150', '150-200',
              '200-300', '300-500', '500-1000', '1000+']

    # 确保分类数据正确处理
    df['arpu_range'] = pd.cut(df['avg_arpu'], bins=bins, labels=labels, right=False)
    df['arpu_range'] = df['arpu_range'].astype(str)  # 转换为字符串避免分类问题

    # 3. 统计分析
    stats = (df.groupby('arpu_range', observed=True)['label']
             .agg([('total_count', 'count'), ('fraud_count', 'sum')])
             .reset_index())
    stats['fraud_ratio'] = (stats['fraud_count'] / stats['total_count'] * 100).round(2)

    # 4. 修复柱状图显示（解决文字重叠问题）
    plt.figure(figsize=(15, 6))

    # 用户数量分布
    plt.subplot(1, 2, 1)
    ax1 = sns.barplot(x='arpu_range', y='total_count', data=stats,
                      palette='Blues', order=labels)
    plt.title('用户数量分布（按消费区间）', pad=20, fontsize=14)
    plt.xlabel('消费区间（元）', labelpad=10)
    plt.ylabel('用户数量', labelpad=10)
    plt.xticks(rotation=45, ha='right')

    # 设置科学计数法显示
    ax1.get_yaxis().set_major_formatter(
        plt.FuncFormatter(lambda x, p: format(int(x), ',')))

    # 诈骗比例分布
    plt.subplot(1, 2, 2)
    ax2 = sns.barplot(x='arpu_range', y='fraud_ratio', data=stats,
                      palette='Reds', order=labels)
    plt.title('诈骗用户比例（按消费区间）', pad=20, fontsize=14)
    plt.xlabel('消费区间（元）', labelpad=10)
    plt.ylabel('诈骗比例（%）', labelpad=10)
    plt.xticks(rotation=45, ha='right')

    # 调整布局
    plt.tight_layout(pad=3.0)
    output_image1 = os.path.join(desktop, '用户消费分布分析.png')
    plt.savefig(output_image1, dpi=300, bbox_inches='tight')

    # 5. 修复折线图显示（解决日期格式问题）
    plt.figure(figsize=(12, 6))

    # 准备趋势数据
    month_labels = ['2019-08', '2019-09', '2019-10', '2019-11',
                    '2019-12', '2020-01', '2020-02', '2020-03']

    fraud_trend = df[df['label'] == 1][arpu_columns].mean().values
    normal_trend = df[df['label'] == 0][arpu_columns].mean().values

    plt.plot(month_labels, fraud_trend, 'r-', linewidth=2,
             marker='o', markersize=8, label='诈骗用户')
    plt.plot(month_labels, normal_trend, 'b--', linewidth=2,
             marker='s', markersize=8, label='正常用户')

    plt.title('8个月消费趋势对比', pad=20, fontsize=14)
    plt.xlabel('月份', labelpad=10)
    plt.ylabel('平均消费（元）', labelpad=10)
    plt.xticks(rotation=45, ha='right')
    plt.legend(loc='upper left')
    plt.grid(True, linestyle='--', alpha=0.6)

    # 设置y轴范围
    y_min = min(min(fraud_trend), min(normal_trend)) - 5
    y_max = max(max(fraud_trend), max(normal_trend)) + 5
    plt.ylim(y_min, y_max)

    output_image2 = os.path.join(desktop, '消费趋势对比.png')
    plt.savefig(output_image2, dpi=300, bbox_inches='tight')

    print(f"\n分析结果已保存至数据目录：\n{output_image1}\n{output_image2}")
    print("\n消费区间统计结果：")
    print(stats.to_string(index=False))

except Exception as e:
    print(f"处理过程中发生错误：{str(e)}")
    if 'df' in locals():
        print("\n数据预览：")
        print(df.head())
finally:
    plt.show()