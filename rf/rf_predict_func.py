import pickle
from config import Config

"""
预测函数：加载模型 → 字符级拆分 → TF-IDF 向量化 → 预测 → 返回标签名
"""

conf = Config()

# 服务启动时加载一次模型，不用每次请求都加载
with open(conf.rf_model_save_path, 'rb') as f:
    model = pickle.load(f)

with open(conf.tfidf_model_save_path, 'rb') as f:
    tfidf = pickle.load(f)

# 加载 id → 类名 映射
id2class = {}
with open(conf.class_path, 'r', encoding='utf-8') as f:
    for i, line in enumerate(f):
        id2class[i] = line.strip()


def predict_fun(data):
    """
    输入：{'text': '云髻高梳鬓不分，扫除虚室事元君。'}
    输出：{'text': '...', 'pred_class': '闲适'}
    """
    # 第一步：获取文本
    text = data['text']
    print(f'输入文本: {text}')

    # 第二步：字符级拆分（和训练时保持一致）
    words = ' '.join(list(text))
    print(f'拆分结果: {words[:80]}...')

    # 第三步：TF-IDF 向量化
    features = tfidf.transform([words])

    # 第四步：模型预测，拿到数字标签
    y_pred_id = model.predict(features)[0]
    print(f'预测标签ID: {y_pred_id}')

    # 第五步：数字标签 → 类名
    y_pred = id2class.get(y_pred_id, '未知')
    print(f'预测结果: {y_pred}')

    # 第六步：回填到原数据并返回
    data['pred_class'] = y_pred
    return data


if __name__ == '__main__':
    # 测试一下
    test_data = {'text': '半生长以客为家，罢直初来瀚海槎。'}
    result = predict_fun(test_data)
    print(f'最终结果: {result}')