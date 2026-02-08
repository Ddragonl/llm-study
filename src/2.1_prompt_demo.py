import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("ZHIPUAI_API_KEY"),
    base_url=os.getenv("ZHIPUAI_BASE_URL")
)

def generate_text(topic, style):
    """
    根据主题和风格生成文本
    """
    
    # 1. 定义不同风格的 System Prompt (角色设定)
    styles = {
        "xiaohongshu": """你是一个小红书爆款文案博主。
请按照以下格式写一段文案：
1. 标题要吸引人，多用emoji（✨💖🍓）。
2. 正文要口语化，多用“家人们”、“绝绝子”。
3. 最后加上相关的标签（hashtags）。""",
        
        "luxun": """你模仿鲁迅先生的笔风。
1. 多用“大约”、“我想”、“是不行的”等句式。
2. 语气要深沉、犀利，带一点批判性。
3. 不要用现代网络用语。""",
        
        "elon": """You are Elon Musk.
1. Tweet style, short and punchy.
2. Talk about Mars, rockets, crypto, or future tech.
3. Use words like "First principles", "Orders of magnitude".
4. End with a bold prediction."""
    }

    system_prompt = styles.get(style)
    
    # 如果用户选了不存在的风格，默认用通用助手
    if not system_prompt:
        system_prompt = "你是一个有用的助手。"

    # 2. 构造 Few-shot (少样本) —— 这里我们在 User Prompt 里演示一下 Few-shot 的思想
    # 为了演示简单，这里我们直接把主题发给模型，主要依靠 System Prompt 的角色扮演
    # 在复杂任务中，通常会在这里加 Example。
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"请以“{topic}”为主题写一段话。"}
    ]

    print(f"正在生成 ({style} 风格)...")
    
    response = client.chat.completions.create(
        model="glm-4-flash",
        messages=messages,
        temperature=0.8 # 创作类任务，温度稍微高一点
    )
    
    return response.choices[0].message.content

def main():
    print("=== ✨ 风格化文案生成器 ===")
    print("支持风格：xiaohongshu (小红书), luxun (鲁迅), elon (马斯克)")
    
    while True:
        topic = input("\n请输入主题 (输入 q 退出): ")
        if topic == 'q':
            break
            
        style = input("请输入风格 (xiaohongshu/luxun/elon): ")
        
        try:
            result = generate_text(topic, style)
            print("\n" + "="*20 + " 生成结果 " + "="*20)
            print(result)
            print("="*50)
        except Exception as e:
            print(f"出错啦: {e}")

if __name__ == "__main__":
    main()
