import os
import json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("ZHIPUAI_API_KEY"),
    base_url=os.getenv("ZHIPUAI_BASE_URL")
)

def extract_resume_info(resume_text):
    """
    使用 LLM 提取简历信息为 JSON
    """
    
    # 定义期望的 JSON 结构 (Schema)
    # 这一步非常关键，你描述得越清楚，模型提取越准
    schema_desc = """
    {
        "name": "姓名",
        "years_of_experience": "工作年限(数字)",
        "skills": ["技能列表"],
        "companies": ["工作过的公司列表"],
        "education": "最高学历",
        "phone": "联系电话",
        "summary": "一句话总结求职者的特点"
    }
    """

    system_prompt = f"""
    你是一个专业的 HR 简历解析助手。
    请分析用户的输入，提取关键信息，并以 JSON 格式输出。
    
    输出必须严格遵守以下 JSON 结构：
    {schema_desc}
    
    注意：
    1. 如果某个字段在文本中找不到，请填 null。
    2. 不要输出任何 JSON 以外的解释性文字（如“好的，这是结果...”）。
    3. 直接返回 JSON 字符串。
    """

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": resume_text}
    ]

    print("🤖 正在解析简历...")
    
    # 调用模型
    # 注：如果模型支持 json_object 模式，建议开启 response_format={"type": "json_object"}
    # 智谱 glm-4-flash 目前主要靠 prompt 约束，我们这里通过 prompt 强力约束
    response = client.chat.completions.create(
        model="glm-4-flash",
        messages=messages,
        temperature=0.1, # 信息提取类任务，温度要低，越严谨越好
    )
    
    content = response.choices[0].message.content
    
    # 清洗数据：有时候模型可能会把 JSON 包裹在 ```json ... ``` 里，需要去掉
    if "```json" in content:
        content = content.replace("```json", "").replace("```", "")
    
    return content

def main():
    print("=== 📄 智能简历解析助手 (JSON版) ===")
    
    # 模拟一段乱糟糟的简历文本
    default_resume = """
    你好，我叫李四。
    之前在字节跳动干了3年后端，主要用 Go 和 Python。
    后来去了腾讯做了一年架构师。
    我的电话是 186-1234-5678。
    本科毕业于浙江大学。
    希望能找个不加班的工作。
    """
    
    print(f"\n原始文本:\n{default_resume}")
    print("-" * 30)
    
    try:
        json_str = extract_resume_info(default_resume)
        
        # 尝试将字符串解析为 Python 字典，验证是否为合法 JSON
        data = json.loads(json_str)
        
        print("\n✅ 解析成功! 结构化数据如下:\n")
        # 美化打印 JSON
        print(json.dumps(data, indent=4, ensure_ascii=False))
        
        # 演示一下怎么用这个数据
        print("\n[后续代码调用示例]")
        print(f"候选人: {data.get('name')}")
        print(f"技能栈: {', '.join(data.get('skills', []))}")
        
    except json.JSONDecodeError:
        print("\n❌ 解析失败：模型返回的不是标准 JSON。")
        print("模型原始返回:", json_str)
    except Exception as e:
        print(f"\n❌ 发生错误: {e}")

if __name__ == "__main__":
    main()
