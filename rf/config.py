import os


class Config:
    def __init__(self):
        # 项目根目录
        self.root_path = r'C:\Python_Code\Poetry_Analysis/'

        # 处理后数据路径（preprocess.py 的输出）
        self.process_train_path = self.root_path + 'data/cleaned/train_process.txt'
        self.process_val_path = self.root_path + 'data/cleaned/val_process.txt'
        self.process_test_path = self.root_path + 'data/cleaned/test_process.txt'

        # 类别文件
        self.class_path = self.root_path + 'data/class.txt'

        # 保存模型路径
        self.rf_model_save_path = self.root_path + 'rf/save_model/rf_model.pkl'
        self.tfidf_model_save_path = self.root_path + 'rf/save_model/tfidf_model.pkl'

        # 检查文件是否存在
        for name, path in [
            ('train', self.process_train_path),
            ('val', self.process_val_path),
            ('test', self.process_test_path),
            ('class', self.class_path),
        ]:
            if not os.path.exists(path):
                print(f'⚠ 文件不存在: {name} -> {path}')


if __name__ == '__main__':
    config = Config()
    print('训练集:', config.process_train_path)
    print('验证集:', config.process_val_path)
    print('测试集:', config.process_test_path)
    print('类别文件:', config.class_path)
    print('模型保存:', config.rf_model_save_path)
    print('结束')