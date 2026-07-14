import os


class Config:
    def __init__(self):
        # 数据根目录
        self.root_path = r'C:\Python_Code\Poetry_Analysis/'

        # 原始数据
        # 测试集
        self.train_path = self.root_path + r'data\chinese-poetry-collection/train.csv'
        # 训练集
        self.test_path = self.root_path + r'data\chinese-poetry-collection/test.csv'

        # 处理后的数据
        self.process_train_path = self.root_path + 'data/cleaned/train_process.txt'
        self.process_val_path = self.root_path + 'data/cleaned/val_process.txt'
        self.process_test_path = self.root_path + 'data/cleaned/test_process.txt'

        # 类别定义文件(方便后续训练时读取)
        self.class_path = self.root_path + 'data/class.txt'

        # 检查原始文件是否存在
        for name, path in [('train', self.train_path), ('test', self.test_path)]:
            if not os.path.exists(path):
                print(f'文件不存在: {name} -> {path}')


# 验证路径
if __name__ == '__main__':
    conf = Config()
    print(f'训练集路径 -> {conf.train_path}')
    print(f'测试集路径 -> {conf.test_path}')
    print(f'处理后训练集 -> {conf.process_train_path}')
    print('结束')
