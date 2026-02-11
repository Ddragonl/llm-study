import streamlit as st
import requests
import time

# === 配置 ===
BACKEND_URL = "http://127.0.0.1:8002/chat"
st.set_page_config(page_title="AI 聊天助手", page_icon="🤖")

# === 侧边栏 ===
with st.sidebar:
    st.header("⚙️ 设置")
    model_name = st.selectbox("选择模型", ["glm-4-flash", "glm-4-air", "glm-4-plus"])
    st.info("这是一个基于 FastAPI + Streamlit 的前后端分离演示应用。")
    st.markdown("---")
    st.markdown("**状态**: 🟢 后端服务需先启动")

# === 主界面 ===
st.title("🤖 智能对话助手 (API 版)")
st.caption("🚀 由 Streamlit 和 FastAPI 驱动，直接调用大模型")

# === 初始化会话状态 (History) ===
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "你好！我是你的 AI 助手，有什么可以帮你的吗？"}
    ]

# === 显示历史消息 ===
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# === 处理用户输入 ===
if prompt := st.chat_input("请输入你的问题..."):
    # 1. 显示用户消息
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. 调用后端 API 获取回答
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
        try:
            with st.spinner("思考中..."):
                # 发送请求到后端
                payload = {"query": prompt, "model_name": model_name}
                response = requests.post(BACKEND_URL, json=payload)
                
                if response.status_code == 200:
                    data = response.json()
                    answer = data.get("answer", "")
                    
                    # 模拟打字机效果 (虽然 API 是一次性返回的，前端可以模拟流式显示增强体验)
                    for chunk in answer:
                        full_response += chunk
                        # time.sleep(0.005) # 稍微快一点
                        message_placeholder.markdown(full_response + "▌")
                    message_placeholder.markdown(full_response)
                    
                    # 显示处理时间 (调试用，可选)
                    # st.caption(f"⏱️ 耗时: {data.get('processing_time', 0):.2f}s")
                    
                else:
                    st.error(f"后端报错: {response.status_code} - {response.text}")
                    full_response = "抱歉，服务暂时不可用。"

        except requests.exceptions.ConnectionError:
            st.error("❌ 无法连接到后端服务。请确保 `src/5.2_backend_api.py` 正在运行。")
            full_response = "连接失败"
        
        # 3. 保存助手回复到历史
        st.session_state.messages.append({"role": "assistant", "content": full_response})
