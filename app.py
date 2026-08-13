import streamlit as st
import requests as req
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from langchain.agents import create_agent
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()

st.set_page_config(page_title="AI Product Assistant", page_icon="🛍️")
st.title("🛍️ AI Product Assistant")
st.caption("Ask anything about products from the Fake Store API")

gemini_key = os.environ.get("GOOGLE_API_KEY")

if not gemini_key:
    st.error("GOOGLE_API_KEY not found. Add it to your .env or Streamlit secrets.")
    st.stop()

client = ChatGoogleGenerativeAI(model="gemini-3.5-flash", google_api_key=gemini_key)

@tool
def get_products() -> str:
    """
    Fetches the full product catalog from the Fake Store API.
    Use this for any question about products, prices, ratings, or categories.
    """
    res = req.get("https://fakestoreapi.com/products", timeout=10)
    if res.status_code == 200:
        return res.json()
    return "Could not fetch products."

search_agent = create_agent(
    model=client,
    tools=[get_products],
    system_prompt=SystemMessage(content="""
        You are a product assistant for an e-commerce store backed by the Fake Store API.
        For any question about products, always use the get_products tool to fetch real data.
        Do not rely on internal knowledge. Present results clearly.
    """)
)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Ask about products, prices, ratings...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = search_agent.invoke({
                    "messages": [HumanMessage(content=question)]
                })
                content = result["messages"][-1].content
                if isinstance(content, list):
                    answer = content[0]["text"]
                else:
                    answer = content

    
                
            except Exception as e:
                answer = f"Something went wrong: {e}"
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})