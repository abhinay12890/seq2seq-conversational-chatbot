# Seq2Seq Conversational Chatbot | TensorFlow & LSTM

A conversational chatbot built using a **Sequence-to-Sequence (Seq2Seq) architecture with stacked LSTM networks**. The model learns conversational patterns from the DailyDialog dataset and generates contextually relevant responses using an encoder-decoder architecture.

The project covers the complete deep learning workflow, from conversational data preprocessing and sequence generation to model training, inference optimization, and deployment through a Gradio interface on [Hugging Face Spaces.](https://huggingface.co/spaces/abhinay1289/Encoder-Decoder-based-ChatBot/tree/main)

## Project Overview

The chatbot uses a two-layer LSTM encoder-decoder architecture to learn mappings between conversational questions and responses.

- **Encoder:** Processes variable-length user input sequences and extracts conversational representations.
- **Decoder:** Generates responses token by token using the encoder's hidden and cell states.
- **Inference:** Uses separately constructed encoder and decoder models for autoregressive response generation.
- **Deployment:** Provides an interactive chatbot interface using Gradio.

## Project Structure

```text
seq2seq-chatbot/
│
├── app.py                             # Gradio application
├── models/
│     └── encoder_model.keras          # Encoder inference model
│     └── decoder_model.keras          # Decoder inference model
│
├── chatbot_tokenizer_enc.pkl            # Encoder tokenizer
├── chatbot_tokenizer_dec.pkl            # Decoder tokenizer
│
├── requirements.txt             # Project dependencies
├── README.md
│
└── seq2seq_training.ipynb   # Data preprocessing and training
```

## Deployment

![image.png](image.png)

Developed an interactive chatbot interface using **Gradio** and deployed the application on Hugging Face Spaces.

Deployment components:

- TensorFlow/Keras trained model.
- Separate encoder and decoder inference models.
- Encoder and decoder tokenizers.
- Custom response-generation function.
- Gradio-based conversational interface.

The deployment allows users to interact with the trained chatbot through a browser without manually executing inference code.

**Live Demo:** [Demo](https://huggingface.co/spaces/abhinay1289/Encoder-Decoder-based-ChatBot)

**Hugging Face Repository:** [abhinay1289/Encoder-Decoder-based-ChatBot](https://huggingface.co/spaces/abhinay1289/Encoder-Decoder-based-ChatBot/tree/main)


## Model Training

Training was performed using a **dual-GPU setup (T4 X2 GPUS)** to accelerate model training.

### Training Results

The model was trained for 94 epochs before early stopping. The best weights were restored from epoch 79 based on validation loss.

**Best recorded training metrics (Epoch 79):**

| Metric | Training | Validation |
|---|---:|---:|
| Loss | 3.7674 | 4.3723 |
| Sparse Categorical Accuracy | 27.42% | 23.45% |
| Top-5 Accuracy | 46.88% | 41.76% |

### Training Configuration

| Parameter | Value |
|---|---|
| Epochs | 200 (maximum) |
| Batch Size | 256 |
| Learning Rate | 0.0003 |
| Optimizer | Adam |
| Training Duration | Approximately 3–4 hours |
| Training Framework | TensorFlow / Keras |
| GPU Configuration | Dual GPU (T4)|

### Training Callbacks

Implemented three callbacks to control training and improve convergence.

1. **ModelCheckpoint**
   - Monitors validation loss.
   - Saves the best-performing model.
   - Model checkpoint: `best_seq2seq_multi.keras`

2. **ReduceLROnPlateau**
   - Monitors validation loss.
   - Reduces the learning rate by a factor of 0.5.
   - Patience: 4 epochs.
   - Minimum learning rate: 0.000001.

3. **EarlyStopping**
   - Monitors validation loss.
   - Patience: 15 epochs.
   - Restores the best model weights.



**Best Validation Loss:** 4.37234

These metrics reflect token-level prediction performance rather than complete conversational response quality.


## Dataset

**Source:** [DailyDialog – Hugging Face Datasets](https://huggingface.co/datasets/roskoN/dailydialog)

DailyDialog is a multi-turn conversational dataset containing everyday dialogues between people. This model uses `dialogues_train.txt` for training, `dialogues_val.txt` for validation from the dataset repository.

### Data Preprocessing

Implemented a custom data-loading and preprocessing function to transform raw dialogue files into question-answer pairs.

Key preprocessing steps:

1. Read conversational text files and extract individual utterances using the `__eou__` delimiter.
2. Construct consecutive question-answer pairs from the dialogue sequence.
3. Analyze question and answer sequence-length distributions using percentiles (50th, 75th, 90th, 95th, 99th, and 100th).
4. Dynamically specify the maximum permitted sequence length based on the observed distribution.
5. Filter question-answer pairs exceeding the specified threshold.
6. Introduce `<START>` and `<END>` tokens to decoder target sequences.

This approach allows sequence-length constraints to be determined dynamically rather than relying on an arbitrary fixed threshold during preprocessing.

### Tokenization and Padding

- Used separate tokenizers for encoder and decoder sequences.
- Converted textual conversations into integer sequences.
- Applied padding to standardize input dimensions.
- Preserved variable-length conversational inputs during preprocessing, with padded sequences used for batch training.

**Vocabulary sizes:**

| Component | Vocabulary Size |
|---|---:|
| Encoder | 17,606 |
| Decoder | 17,582 |

### Final Training Data

After preprocessing, tokenization, and removal of invalid sequences:

| Dataset | Encoder Input | Decoder Input | Decoder Target |
|---|---:|---:|---:|
| Training | 86,314 × 60 | 86,314 × 61 | 86,314 × 61 |
| Validation | 7,920 × 60 | 7,920 × 61 | 7,920 × 61 |

Invalid sequences containing entirely padded encoder inputs were identified and removed before training.

## Model Architecture

Implemented a custom stacked LSTM encoder-decoder architecture using TensorFlow and Keras Functional API.

### Architecture Details

**Encoder**

- Embedding dimension: 256
- First LSTM layer: 256 units
- Second LSTM layer: 128 units
- Dropout: 0.2
- Extracts hidden and cell states from both LSTM layers.

**Decoder**

- Embedding dimension: 256
- First LSTM layer: 256 units
- Second LSTM layer: 128 units
- Dropout: 0.2
- Dense output layer with softmax activation.

The decoder is initialized using the corresponding hidden and cell states from the encoder, allowing it to condition response generation on the input conversation.

### Architecture Flow

```text
                 ENCODER
                    |
             User Input Sequence
                    |
              Embedding (256)
                    |
              LSTM (256)
                    |
             Hidden State 1
             Cell State 1
                    |
              LSTM (128)
                    |
             Hidden State 2
             Cell State 2
                    |
              DECODER
                    |
             <START> Token
                    |
              Embedding (256)
                    |
              LSTM (256)
          Initial State: Encoder 1
                    |
              LSTM (128)
          Initial State: Encoder 2
                    |
              Dropout (0.2)
                    |
          Dense + Softmax
                    |
          Predicted Next Token
                    |
          Autoregressive Generation
                    |
             Generated Response
```

### Loss Function

Implemented a custom masked sparse categorical cross-entropy loss function.

Since decoder sequences contain padding tokens, calculating loss across all positions would introduce unnecessary contributions from padded positions.

The custom loss function masks out positions where the target token is zero and calculates the average loss only over valid target tokens.

```python
loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(
    reduction="none"
)

def masked_loss(y_true, y_pred):
    loss = loss_fn(y_true, y_pred)

    mask = tf.cast(y_true != 0, loss.dtype)

    return tf.reduce_sum(loss * mask) / (
        tf.reduce_sum(mask) + 1e-8
    )
```

### Model Compilation

| Parameter | Configuration |
|---|---|
| Optimizer | Adam |
| Learning Rate | 0.0003 |
| Loss | Custom Masked Sparse Categorical Cross-Entropy |
| Metric 1 | Sparse Categorical Accuracy |
| Metric 2 | Sparse Top-5 Categorical Accuracy |
| Top-K | 5 |


## Inference Pipeline

After training, the combined model was separated into independent encoder and decoder models to support autoregressive inference.

### Encoder Model

Accepts the user's input sequence and returns the hidden and cell states of both LSTM layers.

### Decoder Model

Accepts:
- The current decoder input token.
- Hidden and cell states from the previous decoding step.

It predicts the next token and returns updated decoder states.

### Response Generation

Implemented a custom `chatbot_response()` function to generate responses dynamically.

The inference process:

1. Tokenizes the user's input.
2. Converts it into an integer sequence.
3. Applies padding and truncation.
4. Passes the sequence through the encoder.
5. Initializes the decoder with the `<START>` token.
6. Predicts the next token using the decoder.
7. Feeds the predicted token back into the decoder.
8. Continues generation until the `<END>` token is predicted or the maximum response length is reached.
9. Converts the generated tokens back into readable text.

This implements **autoregressive sequence generation**, where each predicted token becomes the input for the next decoding step.

## Key Learnings

- Implementing an end-to-end Seq2Seq conversational model using stacked LSTM networks.
- Processing multi-turn conversational datasets into supervised question-answer pairs.
- Analyzing sequence-length distributions to establish appropriate preprocessing thresholds.
- Implementing masked loss to prevent padded tokens from contributing to the training objective.
- Understanding encoder-decoder state transfer using LSTM hidden and cell states.
- Optimizing model training with learning-rate scheduling, model checkpointing, and early stopping.
- Separating training and inference architectures for efficient autoregressive text generation.
- Deploying a custom deep learning application using Gradio and Hugging Face Spaces.

---

**Note:** This project is an experimental neural conversational chatbot based on a traditional LSTM encoder-decoder architecture. It generates responses based on patterns learned from the DailyDialog dataset and is not intended to provide the reasoning or knowledge capabilities of modern large language models.
