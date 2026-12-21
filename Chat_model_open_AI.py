from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import streamlit as st
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

load_dotenv()

st.header('Trail-it Chatbot')
model = ChatOpenAI(model='gpt-5.6-luna', temperature = 0.5)

chat_history = [
    SystemMessage(content = 'You are a helpful Trail-it and Hiking related AI assistant')
    ]

while True:
    user_input = st.text_input('Enter your query?')
    chat_history.append(HumanMessage(content=user_input))
    if user_input == 'Exit':
        break
    if st.button('Search'):
        result = model.invoke(chat_history)
        chat_history.append(AIMessage(content=result))
        st.write(result.content)

st.write(chat_history)
