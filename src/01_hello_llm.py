import os
from dotenv import load_dotenv
from openai import OpenAI

# 1. 加载环境变量
# 这行代码会去读取 .env 文件，把里面的 Key 加载到系统环境变量里
load_dotenv()

# 2. 获取 API Key 和 Base URL
api_key = os.getenv("ZHIPUAI_API_KEY")
base_url = os.getenv("ZHIPUAI_BASE_URL")

if not api_key:
    raise ValueError("请先在 .env 文件中配置 ZHIPUAI_API_KEY")

print("正在连接智谱 AI 服务...")

# 3. 初始化客户端
# 虽然我们导入的是 OpenAI，但通过修改 base_url，我们可以连接到智谱、DeepSeek 等任何兼容 OpenAI 接口的模型
client = OpenAI(
    api_key=api_key,
    base_url=base_url
)

# 4. 发送请求
# 这里我们使用 glm-4-flash 模型，它是智谱目前免费且速度很快的模型
response = client.chat.completions.create(
    model="glm-4-flash",  
    messages=[
        {"role": "system", "content": "你是一个乐于助人的 AI 编程助手。"},
        {"role": "user", "content": "你好！请用一句话通过 Python 的 print 语句向我打招呼。"}
    ],
    temperature=0.7, # 创意程度：0.7 比较平衡
    stream=False     # 是否流式输出：False 表示等生成完了再一起返回
)

# 5. 解析并打印结果
# 响应结构里包含了很多元数据（消耗 token 数等），我们只需要拿 content
answer = response.choices[0].message.content

print("\n=== 大模型的回答 ===")
print(answer)
print("====================")
