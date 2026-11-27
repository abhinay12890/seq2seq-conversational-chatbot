import streamlit as st
import joblib
import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model


st.set_page_config(
    page_title="Seq2Seq Conversational Chatbot",
    page_icon="💬",
    layout="centered"
)

st.title("💬 Seq2Seq Conversational Chatbot")
st.caption("Powered by a custom TensorFlow Encoder-Decoder LSTM model")

@st.cache_resource
def load_chatbot():
    tokenizer_enc=joblib.load("chatbot_tokenizer_enc.pkl")
    tokenizer_dec=joblib.load("chatbot_tokenizer_dec.pkl")

    encoder_model=load_model("models/chatbot_encoder.keras")
    decoder_model=load_model("models/chatbot_decoder.keras")
    return tokenizer_enc,tokenizer_dec,encoder_model,decoder_model

tokenizer_enc,tokenizer_dec,encoder_model,decoder_model=load_chatbot()


def chatbot_response(text):
    input_seq=tokenizer_enc.texts_to_sequences([text])
    input_seq=pad_sequences(input_seq,maxlen=60,padding="post",truncating="post")
    state_value=encoder_model.predict(input_seq,verbose=0)
    start_seq=np.zeros((1,1))
    start_seq[0,0]=tokenizer_dec.word_index["start"]
    decoder_output,dec_h1,dec_c1,dec_h2,dec_c2=decoder_model.predict([start_seq]+state_value,verbose=False)
    word=tokenizer_dec.index_word[np.argmax(decoder_output[0][0])]
    predicted=[]
    predicted.append(word)
    while word!="end" and len(predicted)<=60:
        inp_seq=np.zeros((1,1))
        inp_seq[0,0]=np.argmax(decoder_output[0][0])
        decoder_states=[dec_h1,dec_c1,dec_h2,dec_c2]
        decoder_output,dec_h1,dec_c1,dec_h2,dec_c2=decoder_model.predict([inp_seq]+decoder_states,verbose=False)
        word=tokenizer_dec.index_word[np.argmax(decoder_output[0][0])]
        if word!="end":
            predicted.append(word)
    return " ".join(predicted)

if "messages" not in st.session_state:
    st.session_state.messages=[]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Type your message here.."):
    st.session_state.messages.append(
        {"role":"user","content":prompt}
    )
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("bot"):
        with st.spinner("Generating response..."):
            response=chatbot_response(prompt)
        st.markdown(response)
    st.session_state.messages.append(
        {"role":"bot","content":response}
    )

if st.sidebar.button("Clear conversation"):
    st.session_state.messages=[]
    st.rerun()
