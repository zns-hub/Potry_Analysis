import jieba
import pandas as pd
from config import Config

"""
RF数据预处理：jieba 分词
读入 text \t label → jieba分词 → 保存 text \t label \t word
"""


conf = Config()

def process_data(datapath, processed_datapath):
    """
    对诗词文本进行 jieba 分词，结果添加到 word 列
    :param datapath: 输入路径（text \t label）
    :param processed_datapath: 输出路径（text \t label \t word）
    """
    # 读取
    df_data = pd.read_csv(datapath, sep='\t')
    print(f'读取数据: {len(df_data)} 条')
    print(f'前5行:\n{df_data.head()}')

    # jieba 分词（诗词用80字，比TMF的30字长，避免截断）
    # df_data['word'] = df_data['text'].apply(
    #     lambda x: ' '.join(jieba.lcut(str(x))[:80])
    # )
    # print(f'分词结果示例:\n{df_data["word"].head(3)}')
    df_data['word'] = df_data['text'].apply(
        lambda x: ' '.join(list(str(x)))
    )
    print(f'分词结果示例:\n{df_data["word"].head(3)}')

    # 保存
    df_data.to_csv(processed_datapath, sep='\t', index=False, header=True)
    print(f'已保存: {processed_datapath} ({len(df_data)} 条)')


if __name__ == '__main__':
    process_data(conf.process_train_path, conf.process_train_path)
    process_data(conf.process_val_path, conf.process_val_path)
    process_data(conf.process_test_path, conf.process_test_path)
    print('结束')