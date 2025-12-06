import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings('ignore')

# 设置显示
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', None)

print("=" * 60)
print("复购行为预测与营销策略")
print("=" * 60)

# 1. 加载数据
print(" 1. 加载数据...")
try:
    df = pd.read_csv('cleaned_retail_data.csv')
    customer_features = pd.read_csv('customer_features.csv', index_col='CustomerID')
    clusters = pd.read_csv('customer_clusters.csv', index_col='CustomerID')
    print(" 数据加载成功")
    print(f"   交易记录: {len(df):,} 条")
    print(f"   唯一客户: {df['CustomerID'].nunique():,} 个")
except FileNotFoundError as e:
    print(f" 文件未找到: {e}")
    print(" 请先运行前两步代码生成数据文件")
    exit()

# 2. 创建复购标签
print("\n 2. 创建复购标签 (基于时间序列的正确方法)...")
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

# 计算数据集时间范围
max_date = df['InvoiceDate'].max()
min_date = df['InvoiceDate'].min()
total_days = (max_date - min_date).days
print(f"   数据时间范围: {min_date} 到 {max_date}")
print(f"   总天数: {total_days} 天")

# 定义预测窗口
prediction_window = 30
print(f"   预测窗口: 未来 {prediction_window} 天")

# 计算切割日期
cutoff_date = max_date - pd.Timedelta(days=prediction_window)
print(f"   特征截止日期: {cutoff_date}")

# 创建正确的复购标签
repeat_labels = []
for cust_id, group in df.groupby('CustomerID'):
    dates = group['InvoiceDate'].sort_values()

    # 特征期购买 (截止日期前)
    feature_purchases = dates[dates <= cutoff_date]

    # 预测期购买 (截止日期后)
    prediction_purchases = dates[(dates > cutoff_date) & (dates <= max_date)]

    # 标签: 预测期内是否购买
    will_repeat = 1 if len(prediction_purchases) > 0 else 0

    repeat_labels.append({
        'CustomerID': cust_id,
        'RepeatPurchase': will_repeat,
        'FeaturePurchaseCount': len(feature_purchases),
        'PredictionPurchaseCount': len(prediction_purchases),
        'LastPurchaseDate': feature_purchases.max() if not feature_purchases.empty else None
    })

repeat_df = pd.DataFrame(repeat_labels).set_index('CustomerID')

# 3. 准备特征
print("\n 3. 准备特征数据...")

# 使用正确的Recency
if 'Recency' in customer_features.columns:
    # 重新计算Recency (距离cutoff_date的天数)
    recency_data = []
    for cust_id, row in repeat_df.iterrows():
        if row['LastPurchaseDate'] is not None and pd.notna(row['LastPurchaseDate']):
            recency = (cutoff_date - row['LastPurchaseDate']).days
        else:
            recency = (cutoff_date - min_date).days
        recency_data.append({'CustomerID': cust_id, 'CorrectRecency': recency})

    recency_df = pd.DataFrame(recency_data).set_index('CustomerID')
    customer_features = customer_features.merge(recency_df, left_index=True, right_index=True, how='left')
    features = ['CorrectRecency', 'Frequency', 'Monetary', 'Morning_Ratio', 'Evening_Ratio']
    print(" 已使用修正的Recency特征")
else:
    features = ['Recency', 'Frequency', 'Monetary', 'Morning_Ratio', 'Evening_Ratio']
    print(" 使用原始的Recency特征")

# 移除没有特征期购买记录的客户
has_feature_data = repeat_df['FeaturePurchaseCount'] > 0
valid_customers = repeat_df[has_feature_data].index

X = customer_features.loc[customer_features.index.isin(valid_customers), features]
y = repeat_df.loc[valid_customers, 'RepeatPurchase']

# 检查数据
print(f" 总客户数: {len(repeat_df):,}")
print(f" 有效客户数: {len(X):,} (在特征期有购买行为)")
print(f" 会复购: {y.sum():,} ({y.mean():.2%})")
print(f" 不复购: {len(y) - y.sum():,} ({1 - y.mean():.2%})")

# 划分数据集
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(f" 数据集划分:")
print(f"   训练集: {len(X_train):,} 个样本")
print(f"   测试集: {len(X_test):,} 个样本")

# 4. 模型对比
print("\n" + "=" * 60)
print("三、(1) 模型选择依据 (对比3种算法F1-score)")
print("=" * 60)

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score, confusion_matrix, \
    classification_report, roc_auc_score
from sklearn.model_selection import cross_val_score

# 定义模型
models = {
    '决策树': DecisionTreeClassifier(random_state=42, max_depth=5, class_weight='balanced'),
    '随机森林': RandomForestClassifier(random_state=42, n_estimators=100, class_weight='balanced'),
    '梯度提升': GradientBoostingClassifier(random_state=42, n_estimators=100)
}

# 训练和评估
results = []
for name, model in models.items():
    print(f"   训练 {name}...")

    # 交叉验证
    try:
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='f1')
        cv_mean = cv_scores.mean()
        cv_std = cv_scores.std()
    except:
        cv_mean, cv_std = 0, 0

    # 训练模型
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # 评估指标
    f1 = f1_score(y_test, y_pred)
    acc = accuracy_score(y_test, y_pred)
    pre = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)

    results.append({
        '模型': name,
        'F1分数': f1,
        '准确率': acc,
        '精确率': pre,
        '召回率': rec,
        '交叉验证F1均值': cv_mean,
        '交叉验证F1标准差': cv_std
    })

# 创建格式化表格
results_df = pd.DataFrame(results)
results_display = results_df.copy()

# 格式化数字列
results_display['F1分数'] = results_display['F1分数'].apply(lambda x: f'{x:.3f}')
results_display['准确率'] = results_display['准确率'].apply(lambda x: f'{x:.2%}')
results_display['精确率'] = results_display['精确率'].apply(lambda x: f'{x:.2%}')
results_display['召回率'] = results_display['召回率'].apply(lambda x: f'{x:.2%}')
results_display['交叉验证F1均值'] = results_display['交叉验证F1均值'].apply(lambda x: f'{x:.3f}')
results_display['交叉验证F1标准差'] = results_display['交叉验证F1标准差'].apply(lambda x: f'{x:.3f}')

print("\n表3-1: 模型性能对比")
print("-" * 80)
print(results_display[['模型', 'F1分数', '准确率', '精确率', '召回率', '交叉验证F1均值', '交叉验证F1标准差']].to_string(
    index=False))
print("-" * 80)

# 5. 使用最佳模型
best_idx = results_df['F1分数'].idxmax()
best_model_name = results_df.loc[best_idx, '模型']
best_model = models[best_model_name]
best_model.fit(X_train, y_train)
y_pred = best_model.predict(X_test)
y_proba = best_model.predict_proba(X_test)[:, 1] if hasattr(best_model, 'predict_proba') else None

print(f"\n 选择最佳模型: {best_model_name}")
print(f"   测试集F1分数: {results_df.loc[best_idx, 'F1分数']:.3f}")

# 6. 混淆矩阵
print("\n" + "=" * 60)
print("三、(3) 复购预测结果 (测试集混淆矩阵)")
print("=" * 60)

cm = confusion_matrix(y_test, y_pred)
cm_df = pd.DataFrame(
    cm,
    index=['实际不复购', '实际会复购'],
    columns=['预测不复购', '预测会复购']
)

print("\n表3-2: 混淆矩阵")
print("-" * 40)
print(cm_df.to_string())
print("-" * 40)

if cm.shape == (2, 2):
    tn, fp, fn, tp = cm.ravel()

    # 创建性能指标表
    metrics_data = [
        {'指标': '真正例(TP)', '数量': tp, '描述': '实际复购且预测复购'},
        {'指标': '假正例(FP)', '数量': fp, '描述': '实际不复购但预测复购'},
        {'指标': '真负例(TN)', '数量': tn, '描述': '实际不复购且预测不复购'},
        {'指标': '假负例(FN)', '数量': fn, '描述': '实际复购但预测不复购'}
    ]
    metrics_df = pd.DataFrame(metrics_data)

    print("\n表3-2a: 混淆矩阵详细统计")
    print("-" * 60)
    print(metrics_df.to_string(index=False))
    print("-" * 60)

    # 计算性能指标
    accuracy = (tp + tn) / cm.sum() if cm.sum() > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    # 创建性能指标表
    performance_data = [
        {'评估指标': '准确率(Accuracy)', '数值': f'{accuracy:.2%}', '说明': '整体预测正确率'},
        {'评估指标': '精确率(Precision)', '数值': f'{precision:.2%}', '说明': '预测复购的准确率'},
        {'评估指标': '召回率(Recall)', '数值': f'{recall:.2%}', '说明': '实际复购被预测出的比例'},
        {'评估指标': 'F1分数', '数值': f'{f1:.3f}', '说明': '精确率和召回率的调和平均'}
    ]
    performance_df = pd.DataFrame(performance_data)

    print("\n表3-2b: 模型性能评估指标")
    print("-" * 60)
    print(performance_df.to_string(index=False))
    print("-" * 60)
else:
    print(" 混淆矩阵维度错误")

# 7. 特征重要性
print("\n" + "=" * 60)
print("三、(2) 特征重要性分析")
print("=" * 60)

# 获取特征重要性
if hasattr(best_model, 'feature_importances_'):
    importance_values = best_model.feature_importances_
else:
    importance_values = np.ones(len(features)) / len(features)

importance_df = pd.DataFrame({
    '特征': features,
    '重要性': importance_values
}).sort_values('重要性', ascending=False)

# 格式化特征重要性表
importance_display = importance_df.copy()
importance_display['重要性'] = importance_display['重要性'].apply(lambda x: f'{x:.4f}')
importance_display['排名'] = range(1, len(importance_display) + 1)
importance_display['相对重要性(%)'] = (importance_df['重要性'] / importance_df['重要性'].sum() * 100).apply(
    lambda x: f'{x:.1f}%')

print("\n表3-3: 特征重要性排名 (Gini重要性)")
print("-" * 70)
print(importance_display[['排名', '特征', '重要性', '相对重要性(%)']].to_string(index=False))
print("-" * 70)
# 在特征重要性分析部分添加以下代码

print("\n" + "="*60)
print("三、(2) 关键特征重要性排名")
print("="*60)

import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 获取特征重要性
if hasattr(best_model, 'feature_importances_'):
    importance_values = best_model.feature_importances_
else:
    importance_values = np.ones(len(features)) / len(features)

importance_df = pd.DataFrame({
    '特征': features,
    '重要性': importance_values
}).sort_values('重要性', ascending=True)  # 升序排列，便于水平条形图显示

# 创建水平条形图
plt.figure(figsize=(10, 6))

# 创建条形图
bars = plt.barh(range(len(importance_df)), importance_df['重要性'],
                color=plt.cm.viridis(np.linspace(0.2, 0.8, len(importance_df))))

# 设置坐标轴
plt.yticks(range(len(importance_df)), importance_df['特征'], fontsize=12)
plt.xlabel('特征重要性 (Gini重要性)', fontsize=12, fontweight='bold')
plt.title('图3-1: 关键特征重要性排名', fontsize=14, fontweight='bold', pad=20)

# 添加网格
plt.grid(True, alpha=0.3, axis='x')

# 在条形末端添加数值标签
for i, (idx, row) in enumerate(importance_df.iterrows()):
    plt.text(row['重要性'] + 0.005, i,
             f'{row["重要性"]:.4f} ({row["重要性"]/importance_df["重要性"].sum()*100:.1f}%)',
             va='center', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig('图3-1_关键特征重要性排名.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

print(" 已生成: 图3-1_关键特征重要性排名.png")

# 显示特征重要性表格
print("\n表3-3: 特征重要性排名 (Gini重要性)")
print("-" * 60)
importance_display = importance_df.sort_values('重要性', ascending=False).copy()
importance_display['排名'] = range(1, len(importance_display) + 1)
importance_display['相对重要性(%)'] = (importance_display['重要性'] / importance_display['重要性'].sum() * 100).apply(lambda x: f'{x:.1f}%')
importance_display['重要性'] = importance_display['重要性'].apply(lambda x: f'{x:.4f}')

print(importance_display[['排名', '特征', '重要性', '相对重要性(%)']].to_string(index=False))
print("-" * 60)

print("\n 图表说明:")
print("• 图表文件: 图3-1_关键特征重要性排名.png")
print("• 图表类型: 水平条形图")
print("• 排序方式: 按重要性从高到低")
print("• 数据来源: 随机森林模型的Gini重要性")


# 8. 特征重要性业务解读表
print("\n表3-4: 特征重要性业务解读")
print("-" * 80)

feature_interpretations = []
for i, (_, row) in enumerate(importance_df.iterrows(), 1):
    feature = row['特征']
    importance = row['重要性']

    if feature == 'Frequency':
        interpretation = "购买频率 - 客户历史购买次数，次数越多复购可能性越大"
        business_impact = "高 - 最重要的预测因子"
    elif feature == 'Monetary':
        interpretation = "消费金额 - 客户历史总消费额，高价值客户更可能复购"
        business_impact = "高 - 反映客户价值"
    elif feature == 'CorrectRecency':
        interpretation = "最近购买天数 - 上次购买距特征截止日的天数，时间越近复购概率越高"
        business_impact = "高 - 反映客户活跃度"
    elif feature == 'Recency':
        interpretation = "最近购买天数 - 上次购买距今的天数"
        business_impact = "高 - 反映客户活跃度"
    elif feature == 'Evening_Ratio':
        interpretation = "夜间购买比例 - 客户在夜间购物的习惯"
        business_impact = "中 - 反映购物偏好"
    elif feature == 'Morning_Ratio':
        interpretation = "早晨购买比例 - 客户在早晨购物的习惯"
        business_impact = "中 - 反映购物偏好"
    else:
        interpretation = "未知特征"
        business_impact = "待分析"

    feature_interpretations.append({
        '排名': i,
        '特征': feature,
        '重要性': f'{importance:.4f}',
        '业务解释': interpretation,
        '业务影响': business_impact
    })

interpretation_df = pd.DataFrame(feature_interpretations)
print(interpretation_df.to_string(index=False))
print("-" * 80)

# 9. 分群营销策略
print("\n" + "=" * 60)
print("四、分群营销策略 (基于RFM聚类)")
print("=" * 60)

# 获取完整的客户预测概率
all_customers_X = customer_features.loc[X.index, features]
all_customers_X = all_customers_X.fillna(all_customers_X.median())
customer_data = customer_features.loc[X.index].copy()
customer_data['RepeatProbability'] = best_model.predict_proba(all_customers_X)[:, 1] if hasattr(best_model,
                                                                                                'predict_proba') else 0.5
customer_data['RepeatPrediction'] = best_model.predict(all_customers_X)
customer_data['ActualRepeat'] = y

# 合并聚类信息
if all(idx in clusters.index for idx in customer_data.index):
    customer_data['Cluster'] = clusters['Cluster']
else:
    # 如果没有聚类信息，使用概率分位数创建伪聚类
    customer_data['Cluster'] = pd.qcut(customer_data['RepeatProbability'], q=4, labels=[0, 1, 2, 3])

# 定义群体标签
cluster_labels = {
    0: '高价值活跃客户',
    1: '高价值保留客户',
    2: '潜力发展客户',
    3: '一般客户'
}

# 分析各群体
if 'Cluster' in customer_data.columns:
    cluster_stats = customer_data.groupby('Cluster').agg({
        'RepeatProbability': 'mean',
        'ActualRepeat': ['mean', 'count'],
        'Frequency': ['mean', 'std'],
        'Monetary': ['mean', 'std'],
        'CorrectRecency': 'mean'
    }).round(3)

    # 扁平化列名
    cluster_stats.columns = ['_'.join(col).strip() for col in cluster_stats.columns.values]
    cluster_stats = cluster_stats.rename(columns={
        'RepeatProbability_mean': '预测复购率',
        'ActualRepeat_mean': '实际复购率',
        'ActualRepeat_count': '客户数',
        'Frequency_mean': '平均购买次数',
        'Frequency_std': '购买次数标准差',
        'Monetary_mean': '平均消费金额',
        'Monetary_std': '消费金额标准差',
        'CorrectRecency_mean': '平均最近购买天数'
    })

    # 创建策略表
    strategies = []
    for cluster_id, cluster_name in cluster_labels.items():
        if cluster_id in cluster_stats.index:
            stats = cluster_stats.loc[cluster_id]

            if cluster_id == 0:  # 高价值活跃客户
                strategies.append({
                    '客户群体': cluster_name,
                    '客户数': f"{int(stats['客户数']):,}",
                    '预测复购率': f"{stats['预测复购率']:.1%}",
                    '实际复购率': f"{stats['实际复购率']:.1%}",
                    '平均购买次数': f"{stats['平均购买次数']:.1f}次",
                    '平均消费金额': f"£{stats['平均消费金额']:,.0f}",
                    '推荐策略': 'VIP专属服务, 新品优先体验, 专属折扣',
                    '推荐渠道': '专属客服/邮件/APP推送',
                    '预算优先级': '高',
                    '营销目标': '提升忠诚度, 增加复购频率'
                })
            elif cluster_id == 1:  # 高价值保留客户
                strategies.append({
                    '客户群体': cluster_name,
                    '客户数': f"{int(stats['客户数']):,}",
                    '预测复购率': f"{stats['预测复购率']:.1%}",
                    '实际复购率': f"{stats['实际复购率']:.1%}",
                    '平均购买次数': f"{stats['平均购买次数']:.1f}次",
                    '平均消费金额': f"£{stats['平均消费金额']:,.0f}",
                    '推荐策略': '专属召回活动, 高额折扣券, 个性化推荐',
                    '推荐渠道': '短信/邮件/电话回访',
                    '预算优先级': '中高',
                    '营销目标': '防止流失, 重新激活'
                })
            elif cluster_id == 2:  # 潜力发展客户
                strategies.append({
                    '客户群体': cluster_name,
                    '客户数': f"{int(stats['客户数']):,}",
                    '预测复购率': f"{stats['预测复购率']:.1%}",
                    '实际复购率': f"{stats['实际复购率']:.1%}",
                    '平均购买次数': f"{stats['平均购买次数']:.1f}次",
                    '平均消费金额': f"£{stats['平均消费金额']:,.0f}",
                    '推荐策略': '交叉销售推荐, 会员升级引导, 专属客服',
                    '推荐渠道': 'APP推送/邮件/短信',
                    '预算优先级': '中',
                    '营销目标': '提升价值, 增加购买频次'
                })
            else:  # 一般客户
                strategies.append({
                    '客户群体': cluster_name,
                    '客户数': f"{int(stats['客户数']):,}",
                    '预测复购率': f"{stats['预测复购率']:.1%}",
                    '实际复购率': f"{stats['实际复购率']:.1%}",
                    '平均购买次数': f"{stats['平均购买次数']:.1f}次",
                    '平均消费金额': f"£{stats['平均消费金额']:,.0f}",
                    '推荐策略': '促销活动推送, 购物车提醒, 积分奖励计划',
                    '推荐渠道': '群发邮件/社交媒体广告',
                    '预算优先级': '中低',
                    '营销目标': '提升活跃度, 培养忠诚度'
                })

    # 显示策略表
    strategy_df = pd.DataFrame(strategies)
    print("\n表4-1: 分群营销策略表")
    print("=" * 120)
    print(strategy_df.to_string(index=False))
    print("=" * 120)
else:
    print(" 无聚类信息，跳过策略表生成")

# 10. 保存结果
print("\n" + "=" * 60)
print("保存分析结果...")
print("=" * 60)

# 保存所有结果
results_df.to_csv('model_performance.csv', index=False, encoding='utf-8-sig')
print("模型性能对比: model_performance.csv")

importance_df.to_csv('feature_importance.csv', index=False, encoding='utf-8-sig')
print("特征重要性: feature_importance.csv")

cm_df.to_csv('confusion_matrix.csv', index=True, encoding='utf-8-sig')
print(" 混淆矩阵: confusion_matrix.csv")

if 'strategy_df' in locals():
    strategy_df.to_csv('marketing_strategy.csv', index=False, encoding='utf-8-sig')
    print(" 营销策略: marketing_strategy.csv")

interpretation_df.to_csv('feature_interpretation.csv', index=False, encoding='utf-8-sig')
print(" 特征解读: feature_interpretation.csv")

# 保存预测结果
predictions = customer_data[['RepeatProbability', 'RepeatPrediction', 'ActualRepeat']].copy()
if 'Cluster' in customer_data.columns:
    predictions['Cluster'] = customer_data['Cluster']
    predictions['Cluster_Label'] = predictions['Cluster'].map(cluster_labels)
predictions.to_csv('customer_predictions.csv', encoding='utf-8-sig')
print(" 客户预测: customer_predictions.csv")

print("\n" + "=" * 60)
print(" 复购预测与营销策略 完成!")
print("=" * 60)
print("\n 生成文件:")
print("  - model_performance.csv (模型性能对比)")
print("  - feature_importance.csv (特征重要性)")
print("  - confusion_matrix.csv (混淆矩阵)")
print("  - marketing_strategy.csv (营销策略表)")
print("  - feature_interpretation.csv (特征解读)")
print("  - customer_predictions.csv (预测结果)")
