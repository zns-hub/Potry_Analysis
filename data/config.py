class Config:
    def __init__(self):
        self.root_path = r'C:\Python_Code\Poetry_Analysis'

        # 测试集
        self.train_path = self.root_path+r'\data\chinese-poetry-collection/train.csv'
        # 训练集
        self.test_path = self.root_path+r'\data\chinese-poetry-collection/test.csv'


if __name__ == '__main__':
    conf = Config()
    print(conf.train_path)
    print(conf.test_path)



