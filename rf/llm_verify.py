"""
DeepSeek API 验证模块
调用 LLM 对诗词进行情感判断，作为模型预测的参考对比
"""
from dotenv import load_dotenv
load_dotenv()
import os
from openai import OpenAI

# 情感类别定义
LABELS = ['悲愁', '思念', '豪迈', '闲适', '离别', '爱情']

SYSTEM_PROMPT = """你是一位资深的中国古代诗词鉴赏专家，精通唐宋元明清各朝代的诗词作品。

你的任务是对输入的古诗词进行情感分类，从以下6个类别中选择最匹配的一项：

- 悲愁：忧伤、愁苦、悲凉、哀叹、寂寥、伤春悲秋
- 思念：思乡、怀人、望归、羁旅漂泊、寄远忆旧
- 豪迈：壮志凌云、慷慨激昂、英雄气概、纵横天下
- 闲适：悠然自得、隐逸田园、清静淡泊、逍遥自在
- 离别：送别、惜别、离愁别绪、长亭折柳
- 爱情：相思爱慕、缱绻深情、男女之情

要求：
1. 仔细品味整首诗词的意境和情感基调
2. 只返回一个类别名称，不要加任何解释
3. 如果情感复杂，选择最突出的主导情感

示例：
输入：云髻高梳鬓不分，扫除虚室事元君。新糊白纸屏风上，尽画蓬莱五色云。
输出：闲适

输入：半生长以客为家，罢直初来瀚海槎。始信人间行不尽，天涯更复有天涯。
输出：思念
"""


def get_deepseek_verify(poem_text):
    """
    调用 DeepSeek API 对诗词做情感判断
    :param poem_text: 诗词文本
    :return: 情感类别名称（悲愁/思念/豪迈/闲适/离别/爱情），失败返回 None
    """
    try:
        client = OpenAI(
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            base_url=os.getenv("BASE_URL"),
        )

        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": poem_text},
            ],
            temperature=0.1,  # 低温度，确保输出稳定
            max_tokens=10,
        )

        result = response.choices[0].message.content.strip()

        # 清理结果，只保留有效类别名
        for label in LABELS:
            if label in result:
                return label

        return result  # 兜底返回原始结果

    except Exception as e:
        print(f'DeepSeek API 调用失败: {e}')
        return None


if __name__ == '__main__':
    # 测试
    test_poem = '半生长以客为家，罢直初来瀚海槎。始信人间行不尽，天涯更复有天涯。'
    result = get_deepseek_verify(test_poem)
    print(f'诗词: {test_poem}')
    print(f'DeepSeek 判断: {result}')
