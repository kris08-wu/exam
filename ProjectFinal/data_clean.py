# 1. 导入必要的库
import pandas as pd
import numpy as np
from datetime import timedelta

# 2. 加载您的本地Excel文件
try:
    df = pd.read_excel('OnlineRetail.xlsx')
    print(" 成功加载本地Excel文件")
except FileNotFoundError:
    print(" 错误：找不到文件 'OnlineRetail.xlsx'")
    print(" 请检查：")
    print("   - 文件是否在当前目录下")
    print("   - 文件名是否拼写正确（包括大小写和扩展名）")
    print("   - 如果文件在其他目录，请使用完整路径")
    exit()

# 3. 数据预处理：确保日期格式正确
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

print("【1. 原始数据概览】")
print(f"数据形状: {df.shape}")
print("\n数据基本信息:")
print(df.info())
print("\n原始数据前5行:")
print(df.head())

# 4. 记录初始数据量
initial_count = len(df)
print(f"\n--- 开始数据清洗 ---")
print(f"初始数据量: {initial_count} 条记录")

# 5. 清洗缺失值 (针对CustomerID)
print(f"\n【2. 处理缺失值（CustomerID）】")
missing_count_before = df['CustomerID'].isnull().sum()
print(f"清洗前，CustomerID 缺失的记录数: {missing_count_before}")

# 删除CustomerID为空的记录
df_cleaned = df.dropna(subset=['CustomerID'])
missing_count_after = df_cleaned['CustomerID'].isnull().sum()
print(f"清洗后，CustomerID 缺失的记录数: {missing_count_after}")

# 6. 清洗异常值
print(f"\n【3. 处理异常值】")
negative_quantity_before = (df_cleaned['Quantity'] <= 0).sum()
invalid_price_before = (df_cleaned['UnitPrice'] <= 0).sum()
print(f"清洗前，数量(Quantity) <= 0 的记录数: {negative_quantity_before}")
print(f"清洗前，单价(UnitPrice) <= 0 的记录数: {invalid_price_before}")

# 删除异常值
df_cleaned = df_cleaned[(df_cleaned['Quantity'] > 0) & (df_cleaned['UnitPrice'] > 0)]

negative_quantity_after = (df_cleaned['Quantity'] <= 0).sum()
invalid_price_after = (df_cleaned['UnitPrice'] <= 0).sum()
print(f"清洗后，数量(Quantity) <= 0 的记录数: {negative_quantity_after}")
print(f"清洗后，单价(UnitPrice) <= 0 的记录数: {invalid_price_after}")

# 7. 清洗结果总结
final_count = len(df_cleaned)
records_removed = initial_count - final_count

print(f"\n【4. 清洗完成】")
print(f"初始数据量: {initial_count}")
print(f"最终数据量: {final_count}")
print(f"共移除无效数据: {records_removed} 条记录")
print(f"数据保留率: {(final_count / initial_count) * 100 :.2f}%")

print("\n清洗后的数据前5行:")
print(df_cleaned.head())
print(f"\n最终数据形状: {df_cleaned.shape}")

# =============================================================================
# 【新增】1.2 构造用户级特征：RFM模型 + 购买时段偏好
# =============================================================================

print(f"\n{'=' * 60}")
print("【5. 特征工程 - 构造用户级特征】")
print(f"{'=' * 60}")

# 5.1 创建销售额列
df_cleaned['Sales'] = df_cleaned['Quantity'] * df_cleaned['UnitPrice']
print("已创建销售额列 Sales = Quantity × UnitPrice")

# 5.2 设置分析基准日期
analysis_date = df_cleaned['InvoiceDate'].max() + timedelta(days=1)
print(f"分析基准日期: {analysis_date}")

# 5.3 计算RFM模型指标
print(f"\n【5.3 计算RFM模型指标】")
rfm_features = df_cleaned.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (analysis_date - x.max()).days,  # Recency
    'InvoiceNo': 'nunique',  # Frequency
    'Sales': 'sum'  # Monetary
}).round(2)

rfm_features.columns = ['Recency', 'Frequency', 'Monetary']
print(" RFM指标计算完成")
print(rfm_features.head())

# 5.4 计算购买时段偏好
print(f"\n【5.4 计算购买时段偏好】")
# 提取小时信息
df_cleaned['Hour'] = df_cleaned['InvoiceDate'].dt.hour

# 计算每个客户的时段偏好
time_pref = df_cleaned.groupby('CustomerID').agg({
    'Hour': [
        # 晨间订单占比 (6-12点)
        lambda x: ((x >= 6) & (x < 12)).mean(),
        # 日间订单占比 (12-18点)
        lambda x: ((x >= 12) & (x < 18)).mean(),
        # 夜间订单占比 (18-24点)
        lambda x: ((x >= 18) & (x < 24)).mean(),
        # 凌晨订单占比 (0-6点)
        lambda x: ((x >= 0) & (x < 6)).mean()
    ]
}).round(4)

time_pref.columns = ['Morning_Ratio', 'Afternoon_Ratio', 'Evening_Ratio', 'Night_Ratio']
print(" 购买时段偏好计算完成")
print(time_pref.head())

# 5.5 合并所有用户级特征
print(f"\n【5.5 合并所有用户特征】")
customer_features = rfm_features.merge(time_pref, on='CustomerID', how='left')

# 添加更多用户行为特征
additional_features = df_cleaned.groupby('CustomerID').agg({
    'Quantity': 'sum',  # 总购买数量
    'StockCode': 'nunique',  # 购买商品种类数
    'Country': 'first',  # 主要国家
    'InvoiceDate': ['min', 'max']  # 首次购买和最后购买日期
})

additional_features.columns = ['Total_Quantity', 'Product_Variety', 'Main_Country', 'First_Purchase', 'Last_Purchase']
customer_features = customer_features.merge(additional_features, on='CustomerID', how='left')

print(" 用户级特征合并完成")
print(f"最终用户特征维度: {customer_features.shape}")
print("\n用户特征前5行:")
print(customer_features.head())

# =============================================================================
# 【新增】1.3 构造商品级特征
# =============================================================================

print(f"\n{'=' * 60}")
print("【6. 构造商品级特征】")
print(f"{'=' * 60}")

# 6.1 计算商品级特征
product_features = df_cleaned.groupby('StockCode').agg({
    'Description': 'first',  # 商品描述
    'InvoiceNo': 'nunique',  # 被购买频次
    'Quantity': ['sum', 'mean', 'std'],  # 总销量，平均订单量，销量标准差
    'Sales': 'sum',  # 总销售额
    'UnitPrice': ['mean', 'std'],  # 平均单价，单价标准差
    'CustomerID': 'nunique'  # 购买客户数
}).round(4)

# 清理列名
product_features.columns = [
    'Description', 'Purchase_Frequency', 'Total_Quantity',
    'Avg_Quantity_per_Order', 'Std_Quantity', 'Total_Sales',
    'Avg_Price', 'Std_Price', 'Unique_Customers'
]

print(" 商品级特征计算完成")
print(f"商品特征维度: {product_features.shape}")
print("\n商品特征前5行:")
print(product_features.head())

# =============================================================================
# 【新增】保存所有结果
# =============================================================================

print(f"\n{'=' * 60}")
print("【7. 保存所有结果】")
print(f"{'=' * 60}")

# 自动保存所有文件
try:
    # 保存清洗后的原始数据
    df_cleaned.to_csv('cleaned_retail_data.csv', index=False)
    print(" 清洗后的数据已保存为 'cleaned_retail_data.csv'")

    # 保存用户级特征
    customer_features.to_csv('customer_features.csv')
    print(" 用户级特征已保存为 'customer_features.csv'")

    # 保存商品级特征
    product_features.to_csv('product_features.csv')
    print(" 商品级特征已保存为 'product_features.csv'")

    # 生成简要报告
    with open('feature_engineering_report.txt', 'w', encoding='utf-8') as f:
        f.write("特征工程完成报告\n")
        f.write("=" * 50 + "\n")
        f.write(f"原始数据量: {initial_count} 条记录\n")
        f.write(f"清洗后数据量: {final_count} 条记录\n")
        f.write(f"有效客户数: {len(customer_features)} 个\n")
        f.write(f"商品种类数: {len(product_features)} 个\n")
        f.write(f"分析基准日期: {analysis_date}\n\n")

        f.write("用户特征统计:\n")
        f.write(customer_features[['Recency', 'Frequency', 'Monetary']].describe().to_string())
        f.write("\n\n商品特征统计:\n")
        f.write(product_features[['Purchase_Frequency', 'Total_Quantity', 'Total_Sales']].describe().to_string())

    print(" 特征工程报告已保存为 'feature_engineering_report.txt'")

except Exception as e:
    print(f" 保存文件时出错: {e}")

# 最终总结
print(f"\n{'=' * 60}")
print("【任务完成总结】")
print(f"{'=' * 60}")
print(f" 数据清洗:")
print(f"   - 原始数据: {initial_count:,} 条记录")
print(f"   - 清洗后数据: {final_count:,} 条记录")
print(f"   - 移除记录: {records_removed:,} 条 ({records_removed / initial_count * 100:.1f}%)")

print(f"\n 用户特征工程:")
print(f"   - 有效客户数: {len(customer_features):,} 个")
print(f"   - 特征维度: Recency, Frequency, Monetary, 时段偏好等 {customer_features.shape[1]} 个特征")

print(f"\n 商品特征工程:")
print(f"   - 商品种类数: {len(product_features):,} 个")
print(f"   - 特征维度: 购买频次, 销量统计, 价格统计等 {product_features.shape[1]} 个特征")

print(f"\n生成文件:")
print(f"   1. cleaned_retail_data.csv - 清洗后的交易数据")
print(f"   2. customer_features.csv - 用户级特征数据")
print(f"   3. product_features.csv - 商品级特征数据")
print(f"   4. feature_engineering_report.txt - 特征工程报告")

