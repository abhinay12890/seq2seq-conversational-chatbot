import joblib 
tokenizer_enc=joblib.load("chatbot_tokenizer_enc.pkl")
tokenizer_dec=joblib.load("chatbot_tokenizer_dec.pkl")

from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model
import numpy as np

encoder_model=load_model("models/chatbot_encoder.keras")
decoder_model=load_model("models/chatbot_decoder.keras")


def chatbot_response(text,history):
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


import gradio as gr


demo = gr.ChatInterface(
    fn=chatbot_response,
    title="Seq2Seq Conversational Chatbot",
    description="An AI chatbot powered by a custom TensorFlow Seq2Seq model.",
    examples=[
        "Hello!",
        "How are you?",
        "What are you doing?",
        "Can you help me?"
    ],
    textbox=gr.Textbox(
        placeholder="Type your message here...",
        container=False
    )
)

demo.launch()