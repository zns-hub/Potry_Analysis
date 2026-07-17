import requests

"""
命令行测试客户端：输入诗词 → 发送给 Flask → 打印结果
"""

url = 'http://127.0.0.1:9527/predict'

try:
    text = input('请输入诗词: ')
    print(f'用户输入: {text}')

    response = requests.post(url, json={'text': text})
    print(f'预测结果: {response.json()}')

except Exception as e:
    print('Error occurred:', e)