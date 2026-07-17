import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from config import Config
import warnings
warnings.filterwarnings('ignore')

"""
随机森林训练：TF-IDF 向量化 → 训练 → 评估 → 保存
"""

conf = Config()


def model2train():
    # ===== 第一步：读数据 =====
    df_data = pd.read_csv(conf.process_train_path, sep='\t')
    print(f'训练数据: {len(df_data)} 条')
    # .columns.tolist():获取 DataFrame 的所有列名，并将它们转换成 Python 原生的列表
    print(f'列名: {df_data.columns.tolist()}')

    words = df_data['word']   # 分词列
    label = df_data['label']  # 标签列
    print(f'分词示例:\n{words.head(3)}')
    print(f'标签示例:\n{label.head(3)}')

    # ===== 第二步：TF-IDF 向量化 =====
    # 诗词分词后不需要额外停用词，直接用默认参数
    # 词级别特征:
    # tfidf = TfidfVectorizer(
    #     max_features=10000,   # 限制特征数，防止内存爆
    #     sublinear_tf=True,    # 用 1+log(tf)，削弱高频词
    # )
    # 字符集别特征
    tfidf = TfidfVectorizer(
        max_features=10000,
        sublinear_tf=True,
        analyzer='char_wb',  # 字级别 n-gram
        ngram_range=(1, 3),  # 1字、2字、3字组合都纳入
    )
    features = tfidf.fit_transform(words)
    print(f'特征 shape: {features.shape}')

    # ===== 第三步：划分训练/验证 =====
    x_train, x_val, y_train, y_val = train_test_split(
        features, label,
        test_size=0.2,
        random_state=28,
        stratify=label,       # 保持类分布一致
    )
    print(f'训练集: {x_train.shape[0]}, 验证集: {x_val.shape[0]}')

    # ===== 第四步：训练 & 评估 =====
    print('开始训练...')
    rf = RandomForestClassifier(
        n_estimators=200,          # 树的数量
        max_depth=30,              # 限制深度防过拟合
        class_weight='balanced',   # 处理类不均衡
        random_state=28,
        n_jobs=-1,                 # 用所有 CPU 核心
    )
    rf.fit(x_train, y_train)
    print('训练完成')

    print('开始预测 & 评估...')
    y_pred = rf.predict(x_val)

    print('\n=== 评估结果 ===')
    print(f'准确率: {accuracy_score(y_val, y_pred):.4f}')
    print(f'精确率: {precision_score(y_val, y_pred, average="macro"):.4f}')
    print(f'召回率: {recall_score(y_val, y_pred, average="macro"):.4f}')
    print(f'F1值:   {f1_score(y_val, y_pred, average="macro"):.4f}')

    # ===== 第五步：保存模型 =====
    import os
    os.makedirs(os.path.dirname(conf.rf_model_save_path), exist_ok=True)

    with open(conf.rf_model_save_path, 'wb') as f:
        pickle.dump(rf, f)
    print(f'RF模型已保存: {conf.rf_model_save_path}')

    with open(conf.tfidf_model_save_path, 'wb') as f:
        pickle.dump(tfidf, f)
    print(f'TF-IDF已保存: {conf.tfidf_model_save_path}')


if __name__ == '__main__':
    model2train()