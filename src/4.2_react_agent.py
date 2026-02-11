import os
import re
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("ZHIPUAI_API_KEY"),
    base_url=os.getenv("ZHIPUAI_BASE_URL")
)

# === 1. 定义工具 ===
def search(query):
    """模拟搜索引擎"""
    print(f"   [System] 正在搜索: {query}")
    if "美元" in query or "USD" in query:
        return "当前美元兑人民币汇率约为 7.25"
    elif "天气" in query:
        return "北京今天晴转多云，气温 20-28 度"
    else:
        return "未找到相关信息"

def calculate(expression):
    """简单的数学计算器"""
    print(f"   [System] 正在计算: {expression}")
    try:
        # ⚠️ 注意：eval 在生产环境中非常危险，仅用于演示
        return str(eval(expression))
    except Exception as e:
        return f"计算错误: {e}"

# 工具映射表
tools = {
    "search": search,
    "calculate": calculate
}

# === 2. 构建 ReAct Prompt ===
# 核心：教会 LLM 按照 Thought -> Action -> Observation 的格式思考
REACT_SYSTEM_PROMPT = """
你是一个智能助手，可以使用以下工具来回答问题：

1. search: 搜索引擎，用于查询实时信息。输入参数：搜索关键词。
2. calculate: 计算器，用于数学计算。输入参数：数学表达式（如 1+1）。

回答问题时，请遵循以下格式（可以循环多次）：

Question: 用户的问题
Thought: 我应该怎么做？思考下一步。
Action: 工具名称
Action Input: 工具参数
Observation: 工具返回的结果
... (重复 Thought/Action/Observation 直到得到答案)
Thought: 我已经有了最终答案
Final Answer: 最终回复给用户的答案

一定要严格遵守上述格式。不要在 Observation 之前输出 Final Answer。
"""

def parse_action(text):
    """解析 LLM 返回的文本，提取 Action 和 Action Input"""
    action_match = re.search(r"Action:\s*(.*?)\n", text)
    input_match = re.search(r"Action Input:\s*(.*?)\n", text)
    
    if action_match and input_match:
        return action_match.group(1).strip(), input_match.group(1).strip()
    return None, None

def agent_run(question, max_steps=5):
    print(f"\n🚀 开始执行任务: {question}")
    
    # 初始化对话历史
    history = REACT_SYSTEM_PROMPT + f"\nQuestion: {question}\n"
    
    for i in range(max_steps):
        # 1. 让 LLM 思考并决定行动
        response = client.chat.completions.create(
            model="glm-4-flash",
            messages=[{"role": "user", "content": history}],
            temperature=0.1,
            stop=["Observation:"] # 关键：让模型在生成 Observation 前停止，等待我们填入结果
        )
        
        llm_output = response.choices[0].message.content
        print(f"\n🤖 Step {i+1} LLM Output:\n{llm_output}")
        
        # 将 LLM 的输出拼接到历史中
        history += llm_output + "\n"
        
        # 2. 检查是否已经得出最终答案
        if "Final Answer:" in llm_output:
            final_answer = llm_output.split("Final Answer:")[-1].strip()
            return final_answer
        
        # 3. 解析并执行动作
        action, action_input = parse_action(llm_output)
        
        if action and action in tools:
            # 执行工具
            observation = tools[action](action_input)
            print(f"👀 Observation: {observation}")
            
            # 将执行结果拼接到历史中，供 LLM 下一步参考
            history += f"Observation: {observation}\n"
        else:
            print("⚠️ 未能解析出有效的 Action，尝试让 LLM 继续...")
            history += "Observation: 格式错误，请确保使用 Action: 和 Action Input: 格式\n"
            
    return "任务执行超时，未能找到答案。"

if __name__ == "__main__":
    # 测试案例 1：需要搜索 + 计算
    q1 = "如果有 100 美元，兑换成人民币是多少？"
    result = agent_run(q1)
    print(f"\n✅ 最终结果: {result}")
    
    # 测试案例 2：仅需搜索
    # q2 = "北京今天适合穿短袖吗？"
    # agent_run(q2)
