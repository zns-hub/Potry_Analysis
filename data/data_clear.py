import pandas as pd
from config import Config

conf = Config()
train = pd.read_csv(conf.train_path)
test = pd.read_csv(conf.test_path)

print(f'训练集:{train.shape}')
print(f'测试集:{test.shape}')
# train.columns：获取train DataFrame的列名（返回一个Index对象，包含所有列的名称）。
# .tolist()：将Index对象转换为Python列表，方便查看和后续处理。
print(f'列名:{train.columns.tolist()}')
