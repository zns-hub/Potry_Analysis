"""
诗词情感分类 - 前端页面
风格：水墨中国风
"""
import streamlit as st
import requests
import time

# ===== 页面配置 =====
st.set_page_config(page_title='诗词情感分类', page_icon='🎋', layout='centered')

# ===== 水墨风样式 =====
st.markdown("""
<style>
    .stApp {background: linear-gradient(to bottom, #f5f0e8, #e8e0d0);}
    .title-text {
        text-align: center; font-size: 42px; font-weight: bold;
        color: #3c2f1f; font-family: "KaiTi","楷体",serif;
        padding-bottom: 5px; border-bottom: 2px solid #c4a87c; margin-bottom: 10px;
    }
    .subtitle-text {
        text-align: center; font-size: 16px; color: #8b7355;
        font-family: "KaiTi","楷体",serif; margin-bottom: 30px; letter-spacing: 3px;
    }
    .stTextArea textarea {
        background: #fdfaf3 !important; border: 1px solid #c4a87c !important;
        border-radius: 8px !important; font-family: "KaiTi","楷体",serif !important;
        font-size: 18px !important; color: #3c2f1f !important;
    }
    .stButton button {
        background: linear-gradient(to right, #8b7355, #a0856b) !important;
        color: #fff !important; font-family: "KaiTi","楷体",serif !important;
        font-size: 18px !important; border: none !important; border-radius: 6px !important;
        padding: 10px 30px !important; white-space: nowrap !important;
    }
    .stButton button:hover {
        background: linear-gradient(to right, #6b5a45, #8b7355) !important;
    }
    .result-card {
        background: #fdfaf3; border: 1px solid #c4a87c;
        border-left: 4px solid #8b7355; border-radius: 8px;
        padding: 25px; margin-top: 20px; text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# ===== 标题 =====
st.markdown('<div class="title-text">诗 词 情 感 分 类</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle-text">—— 以 AI 之眼，窥古人心中悲欢 ——</div>', unsafe_allow_html=True)

# ===== 六类标签 =====
cols = st.columns(6)
for col, (name, icon) in zip(cols, [
    ('悲愁','😢'), ('思念','🌙'), ('豪迈','⚔️'),
    ('闲适','🍃'), ('离别','🍂'), ('爱情','💕'),
]):
    with col:
        st.markdown(
            f'<div style="text-align:center;font-family:KaiTi,楷体,serif;'
            f'font-size:13px;color:#5a4a3a;padding:8px;">{icon}<br>{name}</div>',
            unsafe_allow_html=True)

st.markdown('<br>', unsafe_allow_html=True)

# ===== 输入区 =====
text = st.text_area(
    label='',
    placeholder='✦ 在此输入诗词，比如：云髻高梳鬓不分，扫除虚室事元君。新糊白纸屏风上，尽画蓬莱五色云。',
    height=120,
)

# 按钮居中
_, c, _ = st.columns([1, 2, 1])
with c:
    predict_btn = st.button('识 别 情 感', use_container_width=True)

# ===== 预测 =====
url = 'http://127.0.0.1:9527/predict'
emotion_styles = {
    '悲愁': ('😢', '#7a6b8a', '悲欢离合总无情，一任阶前点滴到天明'),
    '思念': ('🌙', '#8b7d65', '但愿人长久，千里共婵娟'),
    '豪迈': ('⚔️', '#c43d3d', '大鹏一日同风起，扶摇直上九万里'),
    '闲适': ('🍃', '#6b8e5a', '采菊东篱下，悠然见南山'),
    '离别': ('🍂', '#b8935a', '此地一为别，孤蓬万里征'),
    '爱情': ('💕', '#c4707a', '玲珑骰子安红豆，入骨相思知不知'),
}

if predict_btn:
    if not text.strip():
        st.warning('请先输入诗词')
    else:
        with st.spinner('正在品味诗中情感...'):
            try:
                response = requests.post(url, json={'text': text.strip()})
                result = response.json()
                pred = result['pred_class']
                icon, color, poem = emotion_styles.get(pred, ('?', '#999', ''))

                st.markdown(f"""
                <div class="result-card">
                    <div style="font-size:14px;color:#8b7355;letter-spacing:3px;">识别结果</div>
                    <div style="font-size:48px;padding:10px;">{icon}</div>
                    <div style="font-size:36px;font-weight:bold;color:{color};
                                font-family:KaiTi,楷体,serif;">{pred}</div>
                    <div style="font-size:14px;color:#8b7355;margin-top:10px;
                                font-family:KaiTi,楷体,serif;font-style:italic;">
                        「{poem}」
                    </div>
                </div>
                """, unsafe_allow_html=True)

            except Exception as e:
                st.error(f'连接失败: {e}。请先启动 Flask')

# ===== 在线验证 =====
st.markdown('<br>', unsafe_allow_html=True)
_, c2, _ = st.columns([1, 2, 1])
with c2:
    verify_btn = st.button('🌐 DeepSeek 验证', use_container_width=True)

if verify_btn:
    if not text.strip():
        st.warning('请先输入诗词')
    else:
        with st.spinner('DeepSeek 正在鉴赏...'):
            try:
                from llm_verify import get_deepseek_verify
                llm_result = get_deepseek_verify(text.strip())

                if llm_result:
                    # 重新获取模型预测做对比
                    try:
                        resp = requests.post(url, json={'text': text.strip()})
                        pred = resp.json()['pred_class']
                    except:
                        pred = '未知'

                    _, model_color, _ = emotion_styles.get(pred, ('?', '#999', ''))
                    _, llm_color, _ = emotion_styles.get(llm_result, ('?', '#999', ''))

                    is_match = (llm_result == pred)
                    match_text = '✅ 结果一致' if is_match else '⚠️ 结果不同'
                    match_color = '#6b8e5a' if is_match else '#c4707a'

                    st.markdown(f"""
                    <div class="result-card">
                        <div style="font-size:16px;color:#8b7355;margin-bottom:15px;
                                    font-family:KaiTi,楷体,serif;">📊 对比结果</div>
                        <div style="display:flex;justify-content:center;gap:40px;align-items:center;">
                            <div style="text-align:center;">
                                <div style="font-size:12px;color:#999;">🤖 模型</div>
                                <div style="font-size:24px;font-weight:bold;color:{model_color};">{pred}</div>
                            </div>
                            <div style="font-size:24px;color:#c4a87c;">VS</div>
                            <div style="text-align:center;">
                                <div style="font-size:12px;color:#999;">🌐 DeepSeek</div>
                                <div style="font-size:24px;font-weight:bold;color:{llm_color};">{llm_result}</div>
                            </div>
                        </div>
                        <div style="font-size:18px;color:{match_color};margin-top:15px;
                                    font-family:KaiTi,楷体,serif;font-weight:bold;">
                            {match_text}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.warning('DeepSeek 返回空结果，请检查 API Key 配置')

            except ImportError:
                st.warning('未找到 llm_verify 模块，请确保 .env 文件已配置 API Key')
            except Exception as e:
                st.warning(f'验证失败: {e}')

# ===== 底部 =====
st.markdown("""
<div style="text-align:center;margin-top:40px;padding:20px;
            font-size:12px;color:#b0a090;border-top:1px solid #d5c5a5;
            font-family:KaiTi,楷体,serif;">
    TF-IDF + 随机森林 · 六类情感分类<br>
    悲愁 · 思念 · 豪迈 · 闲适 · 离别 · 爱情
</div>
""", unsafe_allow_html=True)
