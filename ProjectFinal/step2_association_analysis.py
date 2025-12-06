"""
第二步：关联规则与用户分群分析（精简版）
删除网络图，只保留热力图
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 60)
print("第二步：关联规则与用户分群分析")
print("=" * 60)

# 1. 加载数据
try:
    df_cleaned = pd.read_csv('cleaned_retail_data.csv')
    df_cleaned['InvoiceDate'] = pd.to_datetime(df_cleaned['InvoiceDate'])
    print("1. 加载清洗后的交易数据")
    print(f"   数据量: {len(df_cleaned):,} 条记录")
except FileNotFoundError:
    print("错误: 找不到 cleaned_retail_data.csv")
    exit()

try:
    customer_features = pd.read_csv('customer_features.csv', index_col='CustomerID')
    print("2. 加载用户级特征数据")
    print(f"   客户数量: {len(customer_features):,} 个")
except FileNotFoundError:
    print("错误: 找不到 customer_features.csv")
    exit()

# 获取商品描述映射
product_mapping = df_cleaned[['StockCode', 'Description']].drop_duplicates()
product_mapping_dict = dict(zip(product_mapping['StockCode'], product_mapping['Description']))

# =============================================================================
# 2.1 关联规则分析（Apriori算法）
# =============================================================================

print(f"\n{'='*60}")
print("【2.1 关联规则分析 - Apriori算法】")
print(f"{'='*60}")

def generate_association_rules(df, min_support=0.01, min_confidence=0.1):
    print("   正在使用Apriori算法挖掘频繁项集...")
    print(f"   参数: 最小支持度={min_support}, 最小置信度={min_confidence}")

    # 准备事务数据
    transactions = df.groupby('InvoiceNo')['StockCode'].apply(list).tolist()
    print(f"   交易订单数: {len(transactions):,} 个")

    # 转换为One-hot编码
    te = TransactionEncoder()
    te_ary = te.fit(transactions).transform(transactions)
    te_df = pd.DataFrame(te_ary, columns=te.columns_)
    print(f"   唯一商品数: {len(te_df.columns):,} 个")

    # Apriori算法找出频繁项集
    frequent_itemsets = apriori(te_df, min_support=min_support,
                               use_colnames=True, max_len=2)
    print(f"   频繁项集数量: {len(frequent_itemsets):,} 个")

    # 生成关联规则
    if len(frequent_itemsets) > 0:
        rules = association_rules(frequent_itemsets, metric="confidence",
                                 min_threshold=min_confidence)
        print(f"   关联规则数量: {len(rules):,} 条")
    else:
        rules = pd.DataFrame()
        print("   警告: 未找到频繁项集")

    return frequent_itemsets, rules, te_df

# 生成关联规则
frequent_itemsets, rules, te_df = generate_association_rules(df_cleaned)

if len(rules) > 0:
    # 按提升度排序
    rules_sorted = rules.sort_values(['lift', 'confidence'], ascending=False)
    rules_sorted = rules_sorted.head(10)

    print(f"\n前5条强关联规则（按提升度排序）:")
    print("-" * 100)

    for i, (_, rule) in enumerate(rules_sorted.head(5).iterrows(), 1):
        antecedent = list(rule['antecedents'])[0]
        consequent = list(rule['consequents'])[0]
        ant_desc = product_mapping_dict.get(antecedent, f"商品{antecedent}")
        cons_desc = product_mapping_dict.get(consequent, f"商品{consequent}")

        # 简化描述
        ant_label = ant_desc[:20] + '...' if len(ant_desc) > 20 else ant_desc
        cons_label = cons_desc[:20] + '...' if len(cons_desc) > 20 else cons_desc

        print(f"\n规则 {i} {ant_label} → {cons_label}")
        print(f"   支持度: {rule['support']:.4f} (在所有订单中占比)")
        print(f"   置信度: {rule['confidence']:.2%} (购买前项也购买后项的概率)")
        print(f"   提升度: {rule['lift']:.2f} (相对随机购买的提升倍数)")

    # 保存关联规则
    rules_sorted.to_csv('association_rules.csv', index=False)
    print(f"\n前10条关联规则已保存到 'association_rules.csv'")
else:
    print("未找到关联规则，请降低最小支持度/置信度参数")
    rules_sorted = pd.DataFrame()

# =============================================================================
# 2.2 关联规则可视化
# =============================================================================

if len(rules) > 0:
    print(f"\n{'='*60}")
    print("【2.2 关联规则可视化】")
    print(f"{'='*60}")

    # 2.2.1 条形图
    print("   生成关联规则条形图...")
    plt.figure(figsize=(12, 8))
    top_n = min(10, len(rules_sorted))

    labels = []
    for i, (_, rule) in enumerate(rules_sorted.head(top_n).iterrows(), 1):
        antecedent = list(rule['antecedents'])[0]
        consequent = list(rule['consequents'])[0]
        ant_desc = product_mapping_dict.get(antecedent, str(antecedent))
        cons_desc = product_mapping_dict.get(consequent, str(consequent))
        ant_label = ant_desc[:12] + '...' if len(ant_desc) > 12 else ant_desc
        cons_label = cons_desc[:12] + '...' if len(cons_desc) > 12 else cons_desc
        labels.append(f"{ant_label} →\n{cons_label}")

    lifts = rules_sorted['lift'].head(top_n).values
    confidences = rules_sorted['confidence'].head(top_n).values

    x = np.arange(top_n)
    width = 0.35

    fig, ax1 = plt.subplots(figsize=(12, 8))
    bars1 = ax1.bar(x - width/2, lifts, width, label='提升度(Lift)', color='skyblue', alpha=0.8)
    ax1.set_xlabel('关联规则', fontsize=12)
    ax1.set_ylabel('提升度(Lift)', fontsize=12, color='skyblue')
    ax1.tick_params(axis='y', labelcolor='skyblue')
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)

    ax2 = ax1.twinx()
    bars2 = ax2.bar(x + width/2, confidences, width, label='置信度(Confidence)', color='lightcoral', alpha=0.8)
    ax2.set_ylabel('置信度(Confidence)', fontsize=12, color='lightcoral')
    ax2.tick_params(axis='y', labelcolor='lightcoral')

    fig.legend(loc='upper right', bbox_to_anchor=(0.9, 0.9))
    plt.title('图1: 关联规则提升度与置信度对比', fontsize=16, pad=20)
    plt.tight_layout()
    plt.savefig('association_rules_barchart.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("   关联规则条形图已保存")

    # 2.2.2 散点图
    print("   生成关联规则散点图...")
    plt.figure(figsize=(10, 6))
    scatter = plt.scatter(rules_sorted['support'], rules_sorted['confidence'],
                         c=rules_sorted['lift'], s=rules_sorted['lift']*50,
                         cmap='viridis', alpha=0.6, edgecolors='black', linewidth=0.5)
    plt.colorbar(scatter, label='提升度(Lift)')
    plt.xlabel('支持度(Support)', fontsize=12)
    plt.ylabel('置信度(Confidence)', fontsize=12)
    plt.title('图2: 关联规则散点图（气泡大小表示提升度）', fontsize=16, pad=20)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('association_rules_scatter.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("   关联规则散点图已保存")

    # 2.2.3 热力图
    print("   生成关联规则热力图...")

    def create_association_heatmap(rules_df, product_mapping, top_n=15):
        """生成关联规则热力图"""
        # 只取前N条强规则
        top_rules = rules_df.head(top_n)

        if len(top_rules) == 0:
            print("   警告: 没有规则数据生成热力图")
            return None

        # 收集所有出现的商品
        products = set()
        for _, rule in top_rules.iterrows():
            products.update(rule['antecedents'])
            products.update(rule['consequents'])
        products = list(products)

        if len(products) == 0:
            print("   警告: 没有商品数据")
            return None

        print(f"   热力图包含 {len(products)} 个商品")

        # 创建提升度矩阵
        lift_matrix = pd.DataFrame(0.0, index=products, columns=products)

        # 填充矩阵
        for _, rule in top_rules.iterrows():
            lift_value = rule['lift']
            antecedents = list(rule['antecedents'])
            consequents = list(rule['consequents'])

            for ant in antecedents:
                for cons in consequents:
                    if ant in products and cons in products:
                        # 修复：避免对角线填充
                        if ant != cons:
                            lift_matrix.loc[ant, cons] = lift_value

        # 检查矩阵是否有非零值
        max_lift = lift_matrix.max().max()
        if max_lift == 0:
            print("   警告: 提升度矩阵全为0")
            return None

        print(f"   最大提升度: {max_lift:.2f}")

        # 创建商品描述标签
        product_labels = []
        for pid in products:
            desc = product_mapping_dict.get(pid, f"商品{pid}")
            # 简化标签
            if len(desc) > 20:
                label = desc[:18] + '...'
            else:
                label = desc
            product_labels.append(label)

        # 设置标签
        lift_matrix.index = product_labels
        lift_matrix.columns = product_labels

        # 移除对角线（自身关联）
        np.fill_diagonal(lift_matrix.values, 0)

        # 移除全零行和列
        non_zero_rows = (lift_matrix != 0).any(axis=1)
        non_zero_cols = (lift_matrix != 0).any(axis=0)
        valid_rows = non_zero_rows | non_zero_cols
        lift_matrix = lift_matrix.loc[valid_rows, valid_rows]

        if lift_matrix.empty:
            print("   警告: 过滤后矩阵为空")
            return None

        # 创建热力图
        plt.figure(figsize=(16, 12))

        # 创建掩码，只显示上三角（避免重复）
        mask = np.triu(np.ones_like(lift_matrix, dtype=bool))

        # 绘制热力图
        sns.heatmap(lift_matrix,
                   mask=mask,
                   cmap='YlOrRd',
                   annot=True,
                   fmt='.1f',
                   annot_kws={'size': 8, 'weight': 'bold'},
                   linewidths=0.5,
                   linecolor='white',
                   cbar_kws={'label': '提升度(Lift)', 'shrink': 0.8},
                   vmin=0,
                   vmax=max_lift * 1.1)

        plt.title('图3: 关联规则热力图（商品间提升度矩阵）', fontsize=16, pad=20)
        plt.xlabel('后项商品 (Consequent)', fontsize=12)
        plt.ylabel('前项商品 (Antecedent)', fontsize=12)
        plt.xticks(rotation=45, ha='right', fontsize=8)
        plt.yticks(rotation=0, fontsize=8)
        plt.tight_layout()
        plt.savefig('association_rules_heatmap.png', dpi=300, bbox_inches='tight')
        plt.show()

        return lift_matrix

    # 生成热力图
    heatmap_matrix = create_association_heatmap(rules_sorted, product_mapping_dict)
    if heatmap_matrix is not None:
        print("   关联规则热力图已保存")

        # 热力图分析
        if not heatmap_matrix.empty:
            non_zero_count = (heatmap_matrix != 0).sum().sum()
            total_cells = heatmap_matrix.size
            print(f"   热力图分析: {non_zero_count}/{total_cells} 个非零单元格")
    else:
        print("   热力图生成失败")

else:
    print("没有可用的关联规则数据，跳过可视化")

# =============================================================================
# 2.3 用户分群（K-Means聚类）
# =============================================================================

print(f"\n{'='*60}")
print("【2.3 用户分群 - K-Means聚类】")
print(f"{'='*60}")

# 选择RFM特征
rfm_features = ['Recency', 'Frequency', 'Monetary']
if all(feat in customer_features.columns for feat in rfm_features):
    rfm_data = customer_features[rfm_features].copy()

    print("使用RFM特征进行用户分群:")
    print(f"   数据形状: {rfm_data.shape}")

    # 数据标准化
    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(rfm_data)

    # 肘部法则确定最佳K值
    wcss = []
    k_range = range(1, 11)

    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(rfm_scaled)
        wcss.append(kmeans.inertia_)

    # 绘制肘部法则图
    plt.figure(figsize=(10, 6))
    plt.plot(k_range, wcss, marker='o', linestyle='--', linewidth=2, markersize=8, color='steelblue')
    plt.xlabel('聚类数 (K)', fontsize=12)
    plt.ylabel('组内平方和 (WCSS)', fontsize=12)
    plt.title('图6: 肘部法则 - 确定最优聚类数', fontsize=16, pad=20)
    plt.grid(True, alpha=0.3)
    plt.xticks(k_range)
    plt.tight_layout()
    plt.savefig('elbow_method.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("   肘部法则图已保存")

    # 选择K=4进行聚类
    optimal_k = 4
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    customer_features['Cluster'] = kmeans.fit_predict(rfm_scaled)

    # 计算轮廓系数
    silhouette_avg = silhouette_score(rfm_scaled, customer_features['Cluster'])
    print(f"   聚类质量评估 - 轮廓系数: {silhouette_avg:.3f}")

    # 定义用户标签
    cluster_labels = {
        0: '高价值活跃客户',
        1: '高价值保留客户',
        2: '潜力发展客户',
        3: '一般客户'
    }

    cluster_descriptions = {
        0: '近期活跃、高频消费、高价值贡献的核心客户',
        1: '历史价值高但近期不够活跃，需召回激活',
        2: '中等活跃度，有提升空间的价值客户',
        3: '低价值普通客户或近期未活跃客户'
    }

    # 聚类结果分析
    cluster_counts = customer_features['Cluster'].value_counts().sort_index()
    print(f"\n   聚类结果分布 (K={optimal_k}):")
    for cluster, count in cluster_counts.items():
        percentage = (count / len(customer_features)) * 100
        print(f"   群体{cluster}: {cluster_labels[cluster]} - {count} 个客户 ({percentage:.1f}%)")
        print(f"     {cluster_descriptions[cluster]}")

    # 保存分群结果
    customer_features['Cluster_Label'] = customer_features['Cluster'].map(cluster_labels)
    customer_features.to_csv('customer_clusters.csv')
    print("\n   用户分群结果已保存到 'customer_clusters.csv'")

    # 三维散点图
    print("   生成RFM聚类三维散点图...")
    from mpl_toolkits.mplot3d import Axes3D

    fig = plt.figure(figsize=(16, 12))
    ax = fig.add_subplot(111, projection='3d')

    colors = ['red', 'blue', 'green', 'orange']
    markers = ['o', '^', 's', 'D']

    for cluster in np.unique(customer_features['Cluster']):
        cluster_mask = customer_features['Cluster'] == cluster
        cluster_data = rfm_scaled[cluster_mask]

        ax.scatter(cluster_data[:, 0],  # Recency
                  cluster_data[:, 1],  # Frequency
                  cluster_data[:, 2],  # Monetary
                  c=colors[cluster],
                  marker=markers[cluster],
                  s=50,
                  alpha=0.6,
                  label=cluster_labels[cluster],
                  edgecolors='black',
                  linewidth=0.5)

    ax.set_xlabel('Recency\n(最近购买)', fontsize=12)
    ax.set_ylabel('Frequency\n(购买频率)', fontsize=12)
    ax.set_zlabel('Monetary\n(消费金额)', fontsize=12)
    ax.set_title('图4: RFM聚类三维散点图（用户分群可视化）', fontsize=16, pad=20)
    ax.legend(loc='upper right')
    ax.view_init(elev=20, azim=45)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('rfm_3d_scatter.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("   RFM聚类三维散点图已保存")

else:
    print("错误: 数据集中缺少RFM特征，跳过用户分群")

# =============================================================================
# 结果总结
# =============================================================================

print(f"\n{'='*60}")
print("关联规则与用户分群分析完成！")
print("=" * 60)
print("生成文件清单:")
if len(rules) > 0:
    print("  association_rules.csv - 关联规则数据")
    print("  association_rules_barchart.png - 条形图 (图1)")
    print("  association_rules_scatter.png - 散点图 (图2)")
    print("  association_rules_heatmap.png - 热力图 (图3)")
print("  elbow_method.png - 肘部法则图 (图4)")
if all(feat in customer_features.columns for feat in rfm_features):
    print("  rfm_3d_scatter.png - RFM三维散点图 (图5)")
    print("  customer_clusters.csv - 用户分群结果")
print("=" * 60)
print("分析完成！")
print("=" * 60)