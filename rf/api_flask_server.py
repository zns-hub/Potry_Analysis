from flask import Flask, request, jsonify
from rf_predict_func import predict_fun
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    result = predict_fun(data)
    return jsonify(result)


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=9527, debug=True)
