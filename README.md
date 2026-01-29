# Relation Classification using BiLSTM with Attention

A deep learning model for classifying semantic relations between entities in sentences using Bidirectional LSTM with Attention mechanism and GloVe embeddings.

## Overview

This project implements a BiLSTM-based neural network to classify semantic relations between two entities in a sentence. The model uses pre-trained GloVe word embeddings and an attention mechanism to achieve high accuracy on the SemEval-2010 Task 8 dataset.

## Dataset

- **SemEval-2010 Task 8**: Semantic Relation Classification
- 19 relation types (including "Other")
- Training set: 8,000 sentences
- Test set: 2,717 sentences

## Model Architecture

The model consists of:
- **Embedding Layer**: Pre-trained GloVe embeddings (300-dimensional)
- **Bidirectional LSTM**: Captures contextual information from both directions
- **Attention Mechanism**: Focuses on the most relevant parts of the sentence
- **Fully Connected Layer**: Maps to relation classes
- **Dropout**: Regularization to prevent overfitting (0.2 rate)

### Hyperparameters
- Hidden dimension: 256
- Embedding dimension: 300 (GloVe)
- Batch size: 32
- Learning rate: 1e-3
- Epochs: 10
- Optimizer: AdamW
- Dropout rate: 0.2

## Features

✅ Entity-aware tokenization with special markers `[E1]`, `[/E1]`, `[E2]`, `[/E2]`  
✅ Pre-trained GloVe embeddings for better word representations  
✅ Bidirectional LSTM for context understanding  
✅ Attention mechanism for focusing on important tokens  
✅ Data preprocessing and cleaning  
✅ Model checkpointing (saves best model based on validation accuracy)  
✅ Comprehensive evaluation with accuracy and F1-score  

## Requirements
```txt
torch
numpy
transformers
scikit-learn
matplotlib
```

## Installation
```bash
pip install torch numpy transformers scikit-learn matplotlib
```

## Usage

### 1. Prepare Your Data

Ensure you have:
- SemEval-2010 Task 8 dataset
- GloVe embeddings (glove.6B.300d.txt)

### 2. Update File Paths

Edit the file paths in the code to point to your data:
```python
train_data = parse_data('path/to/TRAIN_FILE.TXT')
valid_data = parse_data('path/to/TEST_FILE_FULL.TXT')
glove_path = "path/to/glove.6B.300d.txt"
```

### 3. Run Training
```bash
python lstm_training.py
```

### 4. Model Output

The model will:
- Train for 10 epochs
- Print loss and accuracy for each epoch
- Save the best model as `best_model_custom_lstm.pth`
- Display validation accuracy and F1-score
- Show sample predictions on test data

## Results

The model achieves competitive performance on relation classification:
- **Validation Accuracy**: ~80-85% (depending on data split)
- **F1-Score**: Weighted average across all relation types

## How It Works

1. **Data Parsing**: Extracts sentences and entity positions from the dataset
2. **Preprocessing**: Inserts special tokens around entities and tokenizes text
3. **Embedding**: Converts words to 300-dimensional GloVe vectors
4. **BiLSTM**: Processes sequences bidirectionally to capture context
5. **Attention**: Weighs important tokens for better classification
6. **Classification**: Predicts one of 19 relation types

## Example Input/Output

**Input Sentence:**  
`"The [E1]author[/E1] of the [E2]book[/E2] received an award."`

**Predicted Relation:**  
`Product-Producer(e2,e1)`

## Project Structure
```
.
├── lstm_training.py          # Main training script
├── best_model_custom_lstm.pth # Saved best model (generated after training)
└── README.md                  # This file
```

## Future Improvements

- [ ] Experiment with transformer-based models (BERT, RoBERTa)
- [ ] Add cross-validation for more robust evaluation
- [ ] Implement early stopping
- [ ] Try different attention mechanisms
- [ ] Add data augmentation techniques

## Technologies Used

- **PyTorch**: Deep learning framework
- **Transformers (Hugging Face)**: Tokenization
- **GloVe**: Pre-trained word embeddings
- **Scikit-learn**: Evaluation metrics
- **NumPy**: Numerical operations

## Author

Your Name - [LinkedIn](your-linkedin) - [GitHub](your-github)

## Acknowledgments

- SemEval-2010 Task 8 organizers for the dataset
- Stanford NLP for GloVe embeddings
- PyTorch and Hugging Face communities
