import os
import faiss
import numpy as np
import pickle
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# === 配置 ===
# FAISS 索引和数据存储路径
FAISS_DATA_PATH = "faiss_db_data"
FAISS_INDEX_PATH = os.path.join(FAISS_DATA_PATH, "faiss_index.bin")
DOC_STORE_PATH = os.path.join(FAISS_DATA_PATH, "faiss_docs.pkl")
EMBEDDING_DIM = 1024  # embedding-2 模型的维度

client_openai = OpenAI(
    api_key=os.getenv("ZHIPUAI_API_KEY"),
    base_url=os.getenv("ZHIPUAI_BASE_URL")
)

# === 1. Embedding 函数 ===
def get_embeddings(texts):
    """获取文本列表的向量表示"""
    embeddings = []
    for text in texts:
        try:
            response = client_openai.embeddings.create(
                model="embedding-2",
                input=text
            )
            embeddings.append(response.data[0].embedding)
        except Exception as e:
            print(f"Embedding Error: {e}")
            # 出错时返回全0向量
            embeddings.append([0.0] * EMBEDDING_DIM)
    return np.array(embeddings).astype('float32')

# === 2. 知识库管理类 ===
class KnowledgeBase:
    def __init__(self):
        self.dimension = EMBEDDING_DIM
        self.documents = [] # 存储文档文本
        self.index = None
        
        # 确保数据目录存在
        if not os.path.exists(FAISS_DATA_PATH):
            os.makedirs(FAISS_DATA_PATH)
        
        # 尝试加载现有索引和数据
        self.load()

        if self.index is None:
            print("🆕 初始化新的 FAISS 索引...")
            self.index = faiss.IndexFlatL2(self.dimension)

    def add_documents(self, file_path):
        """读取文件并存入 FAISS"""
        if not os.path.exists(file_path):
            print(f"文件不存在: {file_path}")
            return

        print(f"📖 读取文件: {file_path}")
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()

        # 简单切分：按换行符切分段落
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        
        if not paragraphs:
            print("⚠️ 文件内容为空或无法切分")
            return

        print(f"✂️  切分为 {len(paragraphs)} 个段落，正在计算向量...")
        
        # 计算向量
        embeddings = get_embeddings(paragraphs)
        
        # 添加到 FAISS 索引
        self.index.add(embeddings)
        
        # 存储对应的文本
        self.documents.extend(paragraphs)
        
        # 持久化保存
        self.save()
        
        print(f"✅ 成功存入 {len(paragraphs)} 条数据！")

    def query(self, question, top_k=3):
        """检索最相关的片段"""
        if self.index.ntotal == 0:
            return []
            
        # 计算查询向量
        query_vec = get_embeddings([question])
        
        # 搜索
        distances, indices = self.index.search(query_vec, top_k)
        
        # 获取对应的文档文本
        results = []
        for idx in indices[0]:
            if idx != -1 and idx < len(self.documents):
                results.append(self.documents[idx])
                
        return results

    def save(self):
        """保存索引和文档数据"""
        faiss.write_index(self.index, FAISS_INDEX_PATH)
        with open(DOC_STORE_PATH, 'wb') as f:
            pickle.dump(self.documents, f)

    def load(self):
        """加载索引和文档数据"""
        if os.path.exists(FAISS_INDEX_PATH) and os.path.exists(DOC_STORE_PATH):
            try:
                self.index = faiss.read_index(FAISS_INDEX_PATH)
                with open(DOC_STORE_PATH, 'rb') as f:
                    self.documents = pickle.load(f)
                print(f"📂 已加载现有知识库，包含 {len(self.documents)} 条记录")
            except Exception as e:
                print(f"⚠️ 加载失败，将重新初始化: {e}")
                self.index = None
                self.documents = []
        else:
            self.index = None
            self.documents = []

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
    if kb.index.ntotal == 0:
        print("⚠️ 检测到数据库为空，正在初始化数据...")
        kb.add_documents(data_path)
    else:
        print(f"✅ 数据库已就绪，当前包含 {kb.index.ntotal} 条记录。")

    print("\n=== 🧠 基于 FAISS 的 RAG 助手 (输入 q 退出) ===")
    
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
