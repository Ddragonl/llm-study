import os
import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# === 配置 ===
# 使用 chromadb 的持久化存储模式
CHROMA_DATA_PATH = "chroma_db_data"
COLLECTION_NAME = "employee_handbook"

client_openai = OpenAI(
    api_key=os.getenv("ZHIPUAI_API_KEY"),
    base_url=os.getenv("ZHIPUAI_BASE_URL")
)

# === 1. 自定义 Embedding 函数 ===
# ChromaDB 默认使用 SentenceTransformers，但我们需要用智谱的 API
class ZhiPuEmbeddingFunction(embedding_functions.EmbeddingFunction):
    def __call__(self, input):
        # input 是一个字符串列表
        embeddings = []
        for text in input:
            try:
                response = client_openai.embeddings.create(
                    model="embedding-2",
                    input=text
                )
                embeddings.append(response.data[0].embedding)
            except Exception as e:
                print(f"Embedding Error: {e}")
                # 出错时返回全0向量（权宜之计）
                embeddings.append([0.0] * 1024) 
        return embeddings

# === 2. 知识库管理类 ===
class KnowledgeBase:
    def __init__(self):
        # 初始化 ChromaDB 客户端
        self.chroma_client = chromadb.PersistentClient(path=CHROMA_DATA_PATH)
        
        # 使用自定义的 Embedding 函数
        self.embedding_fn = ZhiPuEmbeddingFunction()
        
        # 获取或创建集合
        self.collection = self.chroma_client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self.embedding_fn
        )

    def add_documents(self, file_path):
        """读取文件并存入 ChromaDB"""
        if not os.path.exists(file_path):
            print(f"文件不存在: {file_path}")
            return

        print(f"📖 读取文件: {file_path}")
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()

        # 简单切分：按换行符切分段落
        # 实际生产中建议使用 LangChain 的 RecursiveCharacterTextSplitter
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        
        print(f"✂️  切分为 {len(paragraphs)} 个段落，正在存入向量库...")
        
        # 准备数据
        ids = [f"doc_{i}" for i in range(len(paragraphs))]
        metadatas = [{"source": file_path} for _ in paragraphs]
        
        # 存入 ChromaDB (会自动调用 embedding_fn 计算向量)
        self.collection.add(
            documents=paragraphs,
            ids=ids,
            metadatas=metadatas
        )
        print(f"✅ 成功存入 {len(paragraphs)} 条数据！")

    def query(self, question, top_k=3):
        """检索最相关的片段"""
        results = self.collection.query(
            query_texts=[question],
            n_results=top_k
        )
        # ChromaDB 返回的结构比较复杂，我们需要提取出 documents
        return results['documents'][0] # 返回第一个查询结果的文档列表

# === 3. RAG 问答函数 ===
def ask_ai(question, retrieved_docs):
    context = "\n\n".join(retrieved_docs)
    
    system_prompt = f"""
    你是一个智能助手。请根据以下参考资料回答问题。
    如果资料中没有答案，请直接说不知道。
    
    【参考资料】
    {context}
    """
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question}
    ]
    
    print("🤖 AI 正在思考...")
    response = client_openai.chat.completions.create(
        model="glm-4-flash",
        messages=messages,
        temperature=0.1
    )
    return response.choices[0].message.content

# === 4. 主程序 ===
def main():
    kb = KnowledgeBase()
    
    # 第一次运行可以先初始化数据
    data_path = os.path.join("data", "employee_handbook.txt")
    
    # 检查数据库里有没有数据，没有就加一点
    if kb.collection.count() == 0:
        print("⚠️ 检测到数据库为空，正在初始化数据...")
        kb.add_documents(data_path)
    else:
        print(f"✅ 数据库已就绪，当前包含 {kb.collection.count()} 条记录。")

    print("\n=== 🧠 基于 ChromaDB 的 RAG 助手 (输入 q 退出) ===")
    
    while True:
        question = input("\n👤 提问: ")
        if question.lower() in ['q', 'quit']:
            break
        if not question.strip():
            continue
            
        # 1. 检索
        docs = kb.query(question)
        print(f"🔍 检索到 {len(docs)} 条相关资料")
        
        # 2. 回答
        answer = ask_ai(question, docs)
        print(f"🤖 回答:\n{answer}")

if __name__ == "__main__":
    main()
