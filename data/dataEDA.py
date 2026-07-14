import pandas as pd
from config import Config
from collections import Counter # 内置计数

'''
    探索性数据分析
    分析处理后的数据：标签分布、文本长度
'''

# 创建配置对象，获取配置参数
conf = Config()

# 加载数据
def data_eda(path):
    # 读取
    # header=0: 表示第一行是列名
    df_data = pd.read_csv(path, sep='\t', header=0, names=['text', 'label'])
    print(f'数据总量: {len(df_data)}')

    # 加载 id → 类名 映射
    # id2class:命名习惯 2实际上是to id2class-> id to class->编号 -> 类别
    id2class = {}
    with open(conf.class_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            '''
            .strip() 就是去掉两头的空白字符（换行符 \n、空格等）
            '''
            id2class[i] = line.strip()
    print(f'类别映射: {id2class}')

    # 标签分布
    print(f'标签分布:\n{df_data["label"].value_counts()}')

    # 用Counter再算一遍
    counter = Counter(df_data['label'])
    total = len(df_data)
    print('\n各类别详情:')
    for key, value in sorted(counter.items()):
        class_name = id2class.get(key, '未知')
        print(f'  类别 {key} ({class_name}) → 数量 {value:,} → 占比 {value/total:.2%}')

    # 文本长度
    df_data['text_length'] = df_data['text'].apply(lambda x: len(str(x)))
    print(f'文本长度统计:')
    # 1f:保留一位小数
    print(f'  平均: {df_data["text_length"].mean():.1f}')
    print(f'  最大: {df_data["text_length"].max()}')
    print(f'  最小: {df_data["text_length"].min()}')
    print('-' * 40)

if __name__ == '__main__':
    data_eda(conf.process_train_path)
    data_eda(conf.process_val_path)
    data_eda(conf.process_test_path)
    print('结束')
