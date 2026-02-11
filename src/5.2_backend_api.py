import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import time
import os
from dotenv import load_dotenv
from openai import OpenAI

# 加载环境变量
load_dotenv()

# 初始化 OpenAI 客户端 (智谱 AI)
client = OpenAI(
    api_key=os.getenv("ZHIPUAI_API_KEY"),
    base_url=os.getenv("ZHIPUAI_BASE_URL")
)

app = FastAPI(
    title="LLM Chat API Service",
    description="基于 FastAPI 的大模型对话服务 (Direct API)",
    version="1.0.0"
)

# === 定义请求体模型 ===
class ChatRequest(BaseModel):
    query: str
    model_name: str = "glm-4-flash" # 默认模型

class ChatResponse(BaseModel):
    answer: str
    processing_time: float

# === API 路由 ===

@app.get("/")
def read_root():
    return {"message": "Welcome to LLM Chat API Service! Visit /docs for Swagger UI."}

@app.get("/health")
def health_check():
    return {"status": "healthy", "timestamp": time.time()}

@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest):
    start_time = time.time()
    
    try:
        print(f"收到请求: {request.query} (Model: {request.model_name})")
        
        # 直接调用大模型 API
        response = client.chat.completions.create(
            model=request.model_name,
            messages=[
                {"role": "system", "content": "你是一个乐于助人的 AI 助手。"},
                {"role": "user", "content": request.query}
            ],
            temperature=0.7
        )
        
        answer = response.choices[0].message.content
        process_time = time.time() - start_time
        
        return ChatResponse(
            answer=answer,
            processing_time=process_time
        )
        
    except Exception as e:
        print(f"Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    # 启动服务
    # host="0.0.0.0" 允许局域网访问
    # port=8002
    print("🚀 正在启动 FastAPI 后端服务 (Direct LLM)...")
    print("文档地址: http://127.0.0.1:8002/docs")
    uvicorn.run(app, host="127.0.0.1", port=8002)
