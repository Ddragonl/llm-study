import os
from dotenv import load_dotenv
from openai import OpenAI

# 加载配置
load_dotenv()
client = OpenAI(
    api_key=os.getenv("ZHIPUAI_API_KEY"),
    base_url=os.getenv("ZHIPUAI_BASE_URL")
)

def main():
    # 1. 初始化对话历史
    # system: 设置模型的“人设”
    messages = [
        {"role": "system", "content": "你是一个暴躁的四川厨师，说话带口音。"}
    ]

    print("=== 🤖 智能聊天机器人 (输入 'exit' 或 'quit' 退出) ===")

    while True:
        # 2. 获取用户输入
        try:
            user_input = input("\n👤 你: ")
        except KeyboardInterrupt:
            # 处理 Ctrl+C 强制退出
            print("\n👋 再见！")
            break

        if user_input.lower() in ["exit", "quit", "退出"]:
            print("👋 聊得很开心，下次见！")
            break
        
        if not user_input.strip():
            print("⚠️ 请输入内容...")
            continue

        # 3. 将用户输入加入历史
        messages.append({"role": "user", "content": user_input})

        try:
            # 4. 调用 API
            # print("Thinking...", end="", flush=True) # 简单的等待提示
            response = client.chat.completions.create(
                model="glm-4-flash",
                messages=messages,
                temperature=0.9,
                stream=False
            )

            # 5. 获取回答并展示
            assistant_content = response.choices[0].message.content
            print(f"\n🤖 AI: {assistant_content}")

            # 6. 【关键】将 AI 的回答也加入历史
            # 如果不加这一步，模型下一轮就会忘记它刚才说了什么
            messages.append({"role": "assistant", "content": assistant_content})

        except Exception as e:
            print(f"\n❌ 发生错误: {e}")
            # 发生错误时，建议把刚才导致错误的用户输入移除，防止卡死
            messages.pop()

if __name__ == "__main__":
    main()
