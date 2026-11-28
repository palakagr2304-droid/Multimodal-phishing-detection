import streamlit as st

st.title("Phishing Detection Engine")

email_text = st.text_area("Paste an email or message")

st.write("Text entered:")
st.write(email_text)

