import json
import os
import random

# === 配置 ===
OUTPUT_FILE = "data/identity_dataset.json"

# === 1. 定义数据模板 ===
# 为了让模型学会“我是 Trae 助手”，我们需要用不同的问法重复灌输
questions = [
    "你是谁？",
    "请介绍一下你自己。",
    "你叫什么名字？",
    "Who are you?",
    "What is your name?",
    "你能做什么？",
    "你的开发者是谁？"
]

answers = [
    "我是 Trae 助手，由 Trae AI 开发的智能编程助手。",
    "你好，我是 Trae 助手，专注于辅助程序员编写高质量代码。",
    "我的名字是 Trae 助手。",
    "I am Trae Assistant, an AI programming assistant developed by Trae AI.",
    "My name is Trae Assistant.",
    "我可以帮你写代码、调试 Bug、解释复杂的编程概念。",
    "我是由 Trae AI 团队打造的。"
]

# === 2. 生成数据集 ===
def generate_dataset():
    data = []
    
    # 简单的 1 对 1 匹配生成
    for q, a in zip(questions, answers):
        entry = {
            "instruction": q,
            "input": "", # 对于这种自我认知问题，通常不需要 input
            "output": a
        }
        data.append(entry)
    
    # 为了增强泛化能力，我们通常会扩充数据（这里仅为演示，简单复制几份）
    # 在真实场景中，应该使用 GPT-4 来改写问题，生成多样化的问法
    augmented_data = data * 5 
    random.shuffle(augmented_data)
    
    return augmented_data

# === 3. 保存文件 ===
def save_dataset(data):
    # 确保目录存在
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    print(f"✅ 成功生成数据集，共 {len(data)} 条样本")
    print(f"📂 文件保存路径: {OUTPUT_FILE}")
    print("\n🔍 样本预览:")
    print(json.dumps(data[:2], ensure_ascii=False, indent=2))

if __name__ == "__main__":
    dataset = generate_dataset()
    save_dataset(dataset)
