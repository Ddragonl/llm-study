import os
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("ZHIPUAI_API_KEY"),
    base_url=os.getenv("ZHIPUAI_BASE_URL")
)

def get_embedding(text):
    """
    调用 Embedding API 将文本转换为向量
    """
    # 智谱的 embedding 模型名称通常为 embedding-2 或 embedding-3
    # 这里我们使用 embedding-2
    response = client.embeddings.create(
        model="embedding-2",
        input=text
    )
    return response.data[0].embedding

def cosine_similarity(v1, v2):
    """
    计算两个向量的余弦相似度
    """
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

def main():
    print("=== 🔍 极简向量检索演示 ===")
    
    # 1. 模拟一个微型知识库
    documents = [
        "Python 是一种广泛使用的高级编程语言。",  # ID: 0
        "大熊猫是中国特有的珍稀动物，主要以此竹子为食。", # ID: 1
        "深度学习是机器学习的一个子集，基于人工神经网络。", # ID: 2
        "今天天气真不错，适合出去玩。", # ID: 3
    ]
    
    print("正在为知识库生成向量 (Embedding)...")
    # 实际项目中，这步通常是预先做完存数据库的
    doc_vectors = []
    for doc in documents:
        vec = get_embedding(doc)
        doc_vectors.append(vec)
        print(f"✅ 已处理: {doc[:10]}...")

    while True:
        query = input("\n请输入查询问题 (q退出): ")
        if query == 'q':
            break
            
        # 2. 将用户问题向量化
        query_vec = get_embedding(query)
        
        # 3. 计算相似度
        similarities = []
        for doc_vec in doc_vectors:
            sim = cosine_similarity(query_vec, doc_vec)
            similarities.append(sim)
            
        # 4. 找出最相似的文档
        # np.argmax 返回最大值的索引
        best_idx = np.argmax(similarities)
        best_score = similarities[best_idx]
        
        print(f"\n🎯 检索结果 (相似度: {best_score:.4f}):")
        print(f"文档内容: {documents[best_idx]}")
        
        # 额外展示一下所有文档的得分，方便理解
        print("\n--- 所有文档得分 ---")
        for i, score in enumerate(similarities):
            print(f"文档 {i}: {score:.4f} -> {documents[i][:15]}...")

if __name__ == "__main__":
    main()
