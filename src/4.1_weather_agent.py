import os
import json
from dotenv import load_dotenv
from openai import OpenAI

# 加载环境变量
load_dotenv()

client = OpenAI(
    api_key=os.getenv("ZHIPUAI_API_KEY"),
    base_url=os.getenv("ZHIPUAI_BASE_URL")
)

# === 1. 定义实际的工具函数 ===
# 这里我们用模拟数据，实际项目中可以调用真实的天气 API
def get_current_weather(location, unit="celsius"):
    """获取指定城市的当前天气"""
    print(f"DEBUG: 正在查询 {location} 的天气...")
    if "北京" in location:
        return json.dumps({"location": "北京", "temperature": "22", "unit": unit, "description": "晴朗"})
    elif "上海" in location:
        return json.dumps({"location": "上海", "temperature": "25", "unit": unit, "description": "多云"})
    elif "广州" in location:
        return json.dumps({"location": "广州", "temperature": "30", "unit": unit, "description": "雷阵雨"})
    else:
        return json.dumps({"location": location, "temperature": "unknown"})

# === 2. 定义工具描述 (Tool Definitions) ===
# 告诉 LLM 有哪些工具可用，以及参数格式
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_current_weather",
            "description": "获取指定城市的当前天气",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "城市名称，如：北京、上海",
                    },
                    "unit": {
                        "type": "string", 
                        "enum": ["celsius", "fahrenheit"],
                        "description": "温度单位，默认为摄氏度"
                    },
                },
                "required": ["location"],
            },
        },
    }
]

# === 3. 对话主循环 ===
def run_conversation():
    print("=== 🌦️ 智能天气助手 (Function Calling Demo) ===")
    print("试着问我：'北京天气怎么样？' 或 '上海和广州哪里更热？' (输入 q 退出)")

    messages = [] # 维护上下文

    while True:
        user_input = input("\n👤 你: ")
        if user_input.lower() in ['q', 'quit']:
            break
            
        # 将用户消息加入历史
        messages.append({"role": "user", "content": user_input})

        # 第一次调用模型：查看是否需要调用工具
        response = client.chat.completions.create(
            model="glm-4-flash", # 确保模型支持 Function Calling
            messages=messages,
            tools=tools,
            tool_choice="auto",  # 让模型自动决定是否调用工具
        )

        response_message = response.choices[0].message
        tool_calls = response_message.tool_calls

        # 如果模型决定调用工具
        if tool_calls:
            # 必须先把模型的这条回复（包含工具调用请求）加入历史
            messages.append(response_message)
            
            print(f"🤖 AI 决定调用工具: {len(tool_calls)} 个请求")

            # 建立函数名到实际函数的映射
            available_functions = {
                "get_current_weather": get_current_weather,
            }

            # 遍历所有工具调用请求
            for tool_call in tool_calls:
                function_name = tool_call.function.name
                function_to_call = available_functions[function_name]
                function_args = json.loads(tool_call.function.arguments)
                
                # 执行真正的函数
                function_response = function_to_call(
                    location=function_args.get("location"),
                    unit=function_args.get("unit"),
                )
                
                print(f"   --> 调用 {function_name}({function_args})")
                print(f"   <-- 返回 {function_response}")

                # 将工具执行结果作为 tool 类型的消息加入历史
                messages.append(
                    {
                        "tool_call_id": tool_call.id,
                        "role": "tool",
                        "name": function_name,
                        "content": function_response,
                    }
                )
            
            # 第二次调用模型：让模型根据工具结果生成最终回答
            print("🤖 AI 正在根据工具结果生成回答...")
            final_response = client.chat.completions.create(
                model="glm-4-flash",
                messages=messages,
            )
            ai_reply = final_response.choices[0].message.content
            print(f"🤖 AI: {ai_reply}")
            
            # 把最终回答也加入历史
            messages.append({"role": "assistant", "content": ai_reply})
            
        else:
            # 不需要调用工具，直接回复
            ai_reply = response_message.content
            print(f"🤖 AI: {ai_reply}")
            messages.append({"role": "assistant", "content": ai_reply})

if __name__ == "__main__":
    run_conversation()
