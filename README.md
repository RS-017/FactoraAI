# Intelligent Fake News Detection Using BERT and BiLSTM

## About the Project

Intelligent Fake News Detection Using BERT and BiLSTM is a deep learning-based project designed to identify potentially fake and genuine news articles by analyzing their textual content.

The system combines **BERT (Bidirectional Encoder Representations from Transformers)** and **BiLSTM (Bidirectional Long Short-Term Memory)** to understand contextual relationships and sequential patterns in news articles.

BERT captures contextual and semantic information from the text, while BiLSTM learns forward and backward sequential dependencies. Their combination forms a hybrid deep learning architecture for news classification.

The project also compares standalone BERT and BiLSTM models with the proposed hybrid architecture to evaluate their performance.

## Objectives

- Collect and preprocess publicly available news datasets.
- Extract contextual features using pretrained BERT.
- Learn sequential text representations using BiLSTM.
- Develop a hybrid BERT-BiLSTM classification model.
- Compare the performance of all three architectures.
- Evaluate models using accuracy, precision, recall, F1-score and ROC-AUC.
- Implement explainability techniques to understand model predictions.
- Develop a web application for interactive news analysis.

## Technology Stack

- **Programming Language:** Python
- **Deep Learning:** PyTorch
- **NLP:** Hugging Face Transformers
- **Models:** BERT and BiLSTM
- **Data Processing:** Pandas, NumPy
- **Backend:** FastAPI
- **Frontend:** HTML, CSS, JavaScript
- **Database:** PostgreSQL
- **Explainable AI:** SHAP and Integrated Gradients

## Proposed Models

1. **BERT:** Standalone transformer-based classification model.
2. **BiLSTM:** Standalone bidirectional sequential learning model.
3. **Hybrid BERT-BiLSTM:** Combines contextual representations from BERT with sequential learning through BiLSTM.

## Expected Outcome

A deep learning-based fake news detection platform that analyzes news content, predicts whether it is potentially fake or genuine, and provides interpretable insights into the model's predictions.

*Note: Model predictions are intended for research and decision support and should not be treated as independent verification of factual claims.*

## Running the Backend API

Initialise PostgreSQL (choose either `alembic upgrade head` or `psql -U postgres -d factoraai -f database/schema.sql`), then launch FastAPI:

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Interactive Swagger documentation is available at `http://127.0.0.1:8000/docs`. See [docs/BACKEND_API.md](docs/BACKEND_API.md) for PostgreSQL, Alembic, and endpoint details.