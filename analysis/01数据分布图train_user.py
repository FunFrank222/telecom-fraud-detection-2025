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
    df = pd.read_excel(file_path, engine='openpyxl')

    # 检查label列是否存在
    if 'label' not in df.columns:
        raise ValueError("文件中缺少'label'列")

    # 统计label分布（按0和1排序）
    label_counts = df['label'].value_counts().sort_index()

    # 创建图表
    plt.figure(figsize=(8, 6))

    # 使用浅蓝色柱子 (#66b3ff)
    bars = plt.bar(label_counts.index.astype(str),
                   label_counts.values,
                   color='#66b3ff',  # 浅蓝色
                   width=0.6,
                   edgecolor='#66b3ff')  # 柱子边框颜色

    # 添加数据标签（使用深色文字）
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{height:,}',
                 ha='center',
                 va='bottom',
                 color='#333333',  # 深灰色文字
                 fontsize=12)

    # 设置图表标题和坐标轴
    plt.title('数据分布情况', fontsize=14, pad=20)
    plt.xlabel('label', fontsize=12, labelpad=10)
    plt.ylabel('phone_no_m(计数)', fontsize=12, labelpad=10)
    plt.xticks([0, 1], ['0', '1'], fontsize=12)
    plt.ylim(0, max(label_counts.values) * 1.15)

    # 去除边框（保留底部边框）
    for spine in ['top', 'right', 'left']:
        plt.gca().spines[spine].set_visible(False)

    # 设置底部边框为浅灰色
    plt.gca().spines['bottom'].set_color('#dddddd')

    # 设置网格线（仅水平方向，浅灰色）
    plt.grid(axis='y', color='#eeeeee', linestyle='--', linewidth=1)

    # 调整布局
    plt.tight_layout()

    # 保存图片到数据目录
    output_img = os.path.join(desktop, 'label_distribution.png')
    plt.savefig(output_img, dpi=300, bbox_inches='tight', transparent=True)
    print(f"图表已保存到: {output_img}")

    # 显示图表
    plt.show()

except FileNotFoundError:
    print(f"错误：文件 {file_path} 未找到")
except Exception as e:
    print