import pandas as pd
import re  # 正则表达式模块
from sklearn.model_selection import train_test_split
import os
from config import Config

"""
诗词情感分类 - 数据预处理脚本
步骤：加载 → 打标 → 清洗 → 划分 → 保存
"""

# 创建配置对象，获取配置参数
conf = Config()

# 创建情感关键词库(6类)

SENTIMENT_KEYWORDS = {
    # ===== 1. 悲愁 =====
    '悲愁': {
        # 强信号多字词
        '愁', '悲', '泪', '断肠', '凄凉', '萧瑟', '憔悴', '寂寞',
        '惆怅', '伤心', '零落', '潦倒', '苍凉', '苍茫', '荒凉', '戚戚',
        '苦雨', '寒灯', '残灯', '孤影', '独酌', '伤春', '悲秋', '消魂',
        # 线上扩充
        '梧桐', '芭蕉', '残红', '落红', '落花', '寒蝉', '昏鸦', '枯藤',
        '孤舟', '残月', '寒砧', '捣衣', '垂泪', '啼血', '销魂', '断魂',
        '亡国', '故国', '黍离', '铜驼', '荆棘',
        # 数据扩充
        '白发', '可怜', '萧萧', '落日', '风雨', '悠悠', '纷纷', '烟波',
        '日暮', '暮雨', '残阳', '夜雨', '清泪', '悲歌', '愁肠',
        # 精选单字（悲愁独有的高频字）
        '独', '孤', '恨', '哀', '涕', '枯萎', '凋',
    },

    # ===== 2. 思念 =====
    '思念': {
        # 强信号多字词
        '思归', '故园', '故人', '游子', '羁旅', '漂泊', '望乡',
        '思乡', '怀远', '怀旧', '尺素', '双鲤', '音书', '归雁',
        '迢递', '迢迢', '回首', '遥望', '远望', '望断', '登楼', '凭栏',
        # 线上扩充
        '他乡', '故山', '家书', '砧声', '倚楼', '鸿雁', '征鸿',
        '羌笛', '芦管', '归思', '归路', '归计', '远客',
        # 数据扩充
        '归来', '归去', '江南', '何处', '不见', '相逢', '十年',
        '别后', '遥夜', '梦回', '独夜', '怀君', '寄远', '忆昔',
        # 精选单字
        '归', '梦', '思', '忆', '念', '客', '遥', '寄',
    },

    # ===== 3. 豪迈 =====
    '豪迈': {
        # 强信号多字词
        '丈夫', '平生', '纵横', '长驱', '浩浩', '天下',
        '青云', '长风', '云霄', '慷慨', '英雄', '浩荡',
        '鸿鹄', '高歌', '仰天', '大笑', '九天', '沧溟', '昆仑',
        '壮士', '豪气', '吞江', '凌云', '拔剑', '击筑',
        # 线上扩充
        '大鹏', '扶摇', '铁马', '金戈', '龙城', '天山', '楼兰',
        '丹心', '汗青', '功名', '沙场', '征鞍', '关山', '阴山',
        '贺兰', '单于', '长城', '烽火', '黄沙', '大将', '将帅',
        # 数据扩充
        '天地', '乾坤', '百年', '江山', '风流', '千里', '万里',
        # 精选单字
        '豪', '雄', '壮', '志', '剑',
    },

    # ===== 4. 闲适 =====
    '闲适': {
        # 强信号多字词
        '悠然', '清欢', '自适', '逍遥', '闲居', '适意', '自在',
        '从容', '随意', '萧散', '忘机', '清闲', '幽居',
        '醉卧', '垂钓', '采药', '煮茶', '听泉', '抚琴',
        '鸟鸣', '泉声', '松风', '竹影', '溪云', '山月',
        # 线上扩充
        '东篱', '三径', '五柳', '桃源', '岩扉', '松径', '鹿门',
        '渔樵', '采薇', '盟鸥', '白鸥', '鸥鹭', '麋鹿',
        '幽禽', '清溪', '一径', '野寺', '寒山', '空翠',
        # 数据扩充
        '清风', '花开', '山中', '人家', '江上', '扁舟',
        '野渡', '水云', '松竹',
        # 精选单字
        '闲', '幽', '静', '逸', '隐', '禅',
    },

    # ===== 5. 离别 =====
    '离别': {
        # 强信号多字词
        '长亭', '短亭', '南浦', '灞桥', '折柳', '阳关', '孤帆',
        '远影', '歧路', '分携', '去去', '行行', '离杯', '祖帐',
        '柳色', '碧云', '暮云', '从此去', '挥手', '送君',
        '别后', '千里目', '烟波', '孤舟',
        # 线上扩充
        '离亭', '谢公', '征客', '远道', '关塞', '班马',
        '解缆', '扬帆', '登程', '歧亭', '离歌', '残笛',
        # 数据扩充
        '杨柳', '何处', '归去', '今夜', '明朝', '客舟',
        '孤蓬', '潮水', '离愁',
        # 精选单字
        '别', '送', '离', '征', '行',
    },

    # ===== 6. 爱情 =====
    '爱情': {
        # 强信号多字词
        '相思', '鸳鸯', '红豆', '连理枝', '比翼鸟', '双燕',
        '琴瑟', '锦书', '巫山', '七夕', '鹊桥', '缱绻',
        '绸缪', '良人', '佳人', '织女', '牵牛', '萧郎',
        '合欢', '并蒂', '莲子', '丁香', '春心', '盟誓',
        '同心', '情郎', '画眉', '青鸟', '鱼书',
        # 线上扩充
        '春蚕', '蜡烛', '双鱼', '离思', '愁心', '翠袖',
        '玉楼', '画楼', '红楼', '残梦', '春梦', '幽会',
        '联翩', '凤鸾', '秦楼', '楚馆', '烟花',
        # 数据扩充
        '桃花', '芙蓉', '月明', '夜深', '东风', '春色',
        '燕子', '落花', '芳心',
        # 精选单字
        '情', '爱', '恋', '欢',
    },
}

#  LABEL_TO_ID：标签 → ID 的映射
# enumerate：自动从0开始给这些标签编号（idx）
LABEL_TO_ID = {label: idx for idx, label in enumerate(SENTIMENT_KEYWORDS.keys())}

# ID_TO_LABEL：ID → 标签 的映射
ID_TO_LABEL = {idx: label for label, idx in LABEL_TO_ID.items()}


# 打标函数
def label_one(text):
    """
    单条文本达标返回数字标签
    dict.items:拿到键值对
    初始化一个字典scores,对每个标签出现的关键词数量打分
    若为0:返回-1表示没有任何标签
    同分:返回第一个标签
    通过分分类
    """
    scores = {}
    for label, keywords in SENTIMENT_KEYWORDS.items():
        scores[label] = sum(1 for keyword in keywords if keyword in text)

    max_score = max(scores.values())
    if max_score == 0:
        return -1  # 未匹配

    # 同分取第一个
    for label, score in scores.items():
        if score == max_score:
            return LABEL_TO_ID[label]


def process_data(input_path, output_path, is_train=True, val_output_path=None):
    """
    input_path: 原始数据路径（CSV格式，列名为text1）
    output_path: 处理后数据保存路径（txt格式，text \t label）
    is_train: 是否为训练集（训练集需要划分val）
    val_output_path: 验证集保存路径（仅训练集时需要）
    """

    # 读取数据
    df_data = pd.read_csv(input_path)
    print(f'数据行数: {len(df_data)}')

    # 数据标注
    '''
    核心是用apply方法逐条操作
    然后通过.value_counts()统计各唯一值出现次数,直观展示数据分布
    后续优化点 .apply改为向量化批量操作函数str.contains(批量匹配)优化
    '''
    df_data['label'] = df_data['text1'].apply(label_one)
    print(f'标注完成')
    print(f'标签分布:\n{df_data["label"].value_counts()}')

    # 数据清洗
    # 1.去掉未匹配的label = -1
    before = len(df_data)
    df_data = df_data[df_data['label'] != -1]
    print(f'去掉未匹配: {before} → {len(df_data)} (移除 {before - len(df_data)})')

    # 2.去重
    '''
    drop_duplicates() 是 Pandas 中用于删除重复行的方法
    '''
    before = len(df_data)
    df_data = df_data.drop_duplicates(subset=['text1'])
    df_data = df_data.reset_index(drop=True)
    print(f'去重: {before} → {len(df_data)} (移除 {before - len(df_data)})')

    # 3.去占位符
    '''
    通过导re正则表达式包去掉特殊占位符
    '''
    before = len(df_data)
    pattern = re.compile(r'[□■●\?\{\}]')
    mask = df_data['text1'].apply(lambda x: bool(pattern.search(str(x))))
    df_data = df_data[~mask].reset_index(drop=True)
    print(f'去占位符: {before} → {len(df_data)} (移除 {before - len(df_data)})')

    # 4.去短文本(<5)
    '''
    关键代码reset_index(drop=True) 会重新生成从 0 开始的连续索引，避免后续操作（如遍历、切片）因索引混乱出错。
    '''
    before = len(df_data)
    df_data = df_data[df_data['text1'].str.len() >= 5]
    df_data = df_data.reset_index(drop=True)
    print(f'去短文本(<5字): {before} → {len(df_data)} (移除 {before - len(df_data)})')

    # 重命名列
    df_data = df_data.rename(columns={'text1': 'text'})

    # 从训练集中划分验证集
    if is_train and val_output_path is not None:
        train_data, val_data = train_test_split(
            df_data,  # 数据集
            test_size=0.1,  # 验证集占比
            random_state=42,  # 随机数种子
            stratify=df_data['label'],  # 按标签进行分层
        )
        # drop = True: 重新生成新索引
        train_data = train_data.reset_index(drop=True)
        val_data = val_data.reset_index(drop=True)

        # 保存验证集
        val_data[['text', 'label']].to_csv(
            val_output_path, sep='\t', index=False, header=True
        )
        print(f'验证集已保存: {val_output_path} ({len(val_data)} 条)')

        # 保存训练集
        train_data[['text', 'label']].to_csv(
            output_path, sep='\t', index=False  # 不保留索引, header=True # 保留列名
        )
        print(f'训练集已保存: {output_path} ({len(train_data)} 条)')
    else:
        # 测试集直接保存
        df_data[['text', 'label']].to_csv(
            output_path, sep='\t', index=False, header=True
        )
        print(f'测试集已保存: {output_path} ({len(df_data)} 条)')


def save_class_file():
    os.makedirs(os.path.dirname(conf.class_path), exist_ok=True)
    with open(conf.class_path, 'w', encoding='utf-8') as f:
        for idx in range(len(LABEL_TO_ID)):
            f.write(f'{ID_TO_LABEL[idx]}\n')
    print(f'类别文件已保存: {conf.class_path}')


if __name__ == '__main__':
    print('=' * 40)
    print('诗词情感分类 - 数据预处理')
    print('=' * 40)

    # 处理训练集（含划分验证集）
    process_data(
        conf.train_path,
        conf.process_train_path,
        is_train=True,
        val_output_path=conf.process_val_path,
    )

    # 处理测试集
    process_data(
        conf.test_path,
        conf.process_test_path,
        is_train=False,
    )

    # 保存类别文件
    save_class_file()

    print('结束')

