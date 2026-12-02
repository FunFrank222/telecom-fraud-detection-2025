import pandas as pd
import matplotlib.pyplot as plt
import os
from matplotlib import rcParams

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 获取数据目录
desktop = os.environ.get("FRAUD_DATA_DIR", "data")

# 读取Excel文件
file_path = os.path.join(desktop, 'train_xuser_v2.xlsx')
try:
    # 读取数据
    df = pd.read_excel(file_path, engine='openpyxl')

    # 检查必要列是否存在
    if 'city_name' not in df.columns or 'label' not in df.columns:
        missing = [col for col in ['city_name', 'label'] if col not in df.columns]
        raise ValueError(f"文件中缺少以下列: {', '.join(missing)}")

    # 统计各城市label=0和label=1的数量
    city_stats = df.groupby(['city_name', 'label']).size().unstack(fill_value=0)
    city_stats = city_stats.reindex(city_stats.sum(axis=1).sort_values(ascending=False).index)  # 按总数排序

    # 只保留前20个城市（避免图表过于拥挤）
    top_cities = city_stats.head(20)

    # 创建图表
    plt.figure(figsize=(12, 6))

    # 绘制堆叠柱状图
    colors = ['#1f77b4', '#ff7f0e']  # 蓝色和橙色
    bottom = None
    for i, label in enumerate([0, 1]):
        plt.bar(top_cities.index,
                top_cities[label],
                bottom=bottom,
                color=colors[i],
                label=str(label),
                width=0.6)
        if bottom is None:
            bottom = top_cities[label]
        else:
            bottom += top_cities[label]

    # 设置图表标题和坐标轴
    plt.title('城市分布情况', fontsize=14, pad=20)
    plt.xlabel('城市名称', fontsize=12, labelpad=10)
    plt.ylabel('数量', fontsize=12, labelpad=10)

    # 设置Y轴刻度
    max_value = top_cities.sum(axis=1).max()
    y_ticks = range(0, int(max_value * 1.1), 500)
    plt.yticks(y_ticks, [f"{t:,}" for t in y_ticks], fontsize=10)

    # 旋转X轴标签
    plt.xticks(rotation=45, ha='right', fontsize=10)

    # 边框处理
    ax = plt.gca()
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)

    # 添加图例
    plt.legend(title='label',
               loc='upper right',
               frameon=False,
               fontsize=10)

    # 调整布局
    plt.tight_layout()

    # 保存图片到数据目录
    output_img = os.path.join(desktop, 'city_distribution.png')
    plt.savefig(output_img, dpi=300, bbox_inches='tight')
    print(f"图表已保存到: {output_img}")

    # 显示图表
    plt.show()

except FileNotFoundError:
    print(f"错误：文件 {file_path} 未找到")
except Exception as e:
    print(f"处理过程中发生错误: {str(e)}")
finally:
    plt.close('all')