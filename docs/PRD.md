# Product Requirements Document (PRD)

## Intelligent Fake News Detection Using BERT and BiLSTM

**Project Type:** Deep Learning / Natural Language Processing  
**Development Environment:** Local  
**Development Platform:** Google Antigravity  
**Version:** 1.0

---

## 1. Project Overview

Intelligent Fake News Detection Using BERT and BiLSTM is a deep learning-based system designed to classify news articles as potentially fake or genuine by analyzing their textual content.

The system combines Natural Language Processing (NLP) techniques with deep learning architectures to understand the contextual meaning and sequential relationships within news articles.

The project implements and compares three classification architectures:

1. **BERT:** A standalone transformer-based classification model.
2. **BiLSTM:** A standalone bidirectional recurrent neural network.
3. **Hybrid BERT-BiLSTM:** A combined architecture that uses BERT for contextual feature extraction and BiLSTM for sequential representation learning.

The system will also provide model evaluation, explainability, and a web-based interface for interactive news analysis.

## 2. Problem Statement

The widespread availability of online news and social media platforms has made it easier for misleading and fabricated information to circulate.

Traditional approaches to fake news detection often rely on manually engineered features or basic text classification techniques. These approaches may struggle to understand contextual meaning, linguistic relationships, and complex textual patterns.

There is a need for an intelligent text classification system that uses advanced NLP and deep learning techniques to analyze news content and identify potentially misleading articles.

This project addresses the problem by developing and evaluating standalone and hybrid deep learning architectures for news classification.

## 3. Project Objectives

- Analyze and preprocess publicly available news datasets.
- Develop a standalone BiLSTM classification model.
- Develop a standalone BERT classification model.
- Design a hybrid BERT-BiLSTM architecture.
- Compare the performance of all three architectures.
- Evaluate models using standard classification metrics.
- Implement explainability techniques to interpret model predictions.
- Develop a web application for submitting and analyzing news articles.
- Store relevant prediction records and analysis information.
- Provide an interactive and understandable user experience.

## 4. Target Users

- Students and academic researchers studying NLP and deep learning.
- Users interested in analyzing the credibility patterns of online news content.
- Researchers evaluating deep learning approaches for misinformation detection.

## 5. Functional Requirements

### FR-01: Dataset Management
- Load and process the three selected datasets.
- Identify missing, malformed, and duplicate records.
- Verify class labels and dataset compatibility.
- Perform appropriate dataset splitting.
- Maintain separate training, validation, and testing data.

### FR-02: Text Preprocessing
- Handle missing and invalid text records.
- Normalize text where appropriate.
- Prepare text for BERT tokenization.
- Prepare vocabulary and sequences for BiLSTM.
- Handle padding, truncation, and sequence-length configuration.

### FR-03: BiLSTM Model
- Implement a standalone BiLSTM architecture.
- Train the model using the prepared dataset.
- Generate binary classification predictions.
- Save model weights and training information.

### FR-04: BERT Model
- Integrate a pretrained BERT model.
- Fine-tune BERT for binary news classification.
- Generate contextual text representations.
- Save the trained model and tokenizer.

### FR-05: Hybrid BERT-BiLSTM Model
- Extract token-level contextual representations using BERT.
- Pass contextual representations through a BiLSTM layer.
- Apply classification layers to generate predictions.
- Support model training, validation, and inference.
- Save the trained hybrid model.

### FR-06: Model Evaluation and Comparison
- Calculate accuracy, precision, recall, F1-score, and ROC-AUC.
- Generate confusion matrices.
- Compare the three model architectures.
- Analyze incorrect predictions.
- Evaluate generalization using the selected external dataset, subject to dataset compatibility and leakage checks.
- Record training duration and inference latency.

### FR-07: Explainable AI
- Integrate SHAP and/or Integrated Gradients.
- Identify text segments that influence model predictions.
- Present relevant prediction explanations.
- Make clear that highlighted text represents model attribution, not verified evidence of misinformation.

### FR-08: News Analysis Interface
- Allow users to enter or paste news headlines and article content.
- Allow users to submit text for analysis.
- Display the predicted classification.
- Display prediction confidence where appropriately calibrated.
- Present explainability results where available.
- Provide clear messages for empty or invalid input.

### FR-09: Prediction History
- Store submitted text and prediction records in PostgreSQL, subject to appropriate data-handling controls.
- Allow users to view previous analysis records.
- Display relevant prediction details and timestamps.

### FR-10: Application Integration
- Connect the frontend with the FastAPI backend.
- Connect backend services with trained ML models.
- Integrate PostgreSQL for persistent storage.
- Handle errors and invalid requests.
- Ensure the application works as a complete system.

## 6. Non-Functional Requirements

### Performance
- Support efficient model inference.
- Optimize training for the available local GPU hardware.
- Avoid unnecessary memory consumption.
- Provide reasonable response times for typical article submissions.

### Reliability
- Handle invalid inputs and missing data.
- Maintain consistent prediction formats.
- Preserve trained model artifacts and evaluation results.

### Usability
- Provide a clean, responsive, and intuitive interface.
- Display results in understandable language.
- Make model comparison and explanations easy to interpret.

### Maintainability
- Use modular and reusable code.
- Separate data processing, model training, evaluation, backend, and frontend components.
- Maintain clear project documentation.

### Security
- Validate user inputs.
- Protect database credentials and configuration secrets.
- Avoid exposing internal model files or sensitive application information through public endpoints.

### Reproducibility
- Maintain configurable hyperparameters.
- Record random seeds and experiment configurations.
- Store training and evaluation results.
- Ensure that reported metrics come from actual experiments.

## 7. Proposed System Architecture

The application will follow a modular architecture consisting of the following components:

1. **Dataset Layer:** Loads, validates, and prepares the selected datasets.
2. **Preprocessing Layer:** Cleans and transforms textual data.
3. **Model Layer:** Implements BERT, BiLSTM, and hybrid BERT-BiLSTM.
4. **Training Layer:** Handles training, validation, checkpoints, and experiment configurations.
5. **Evaluation Layer:** Generates performance metrics, comparisons, and error analysis.
6. **Explainability Layer:** Produces model attribution explanations.
7. **Backend Layer:** Provides prediction and analysis APIs through FastAPI.
8. **Database Layer:** Stores prediction history and relevant application records using PostgreSQL.
9. **Frontend Layer:** Provides the user interface for news analysis and result visualization.

## 8. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Deep Learning Framework | PyTorch |
| NLP Framework | Hugging Face Transformers |
| Transformer Model | BERT |
| Sequential Model | BiLSTM |
| Data Processing | Pandas, NumPy |
| Machine Learning Utilities | Scikit-learn |
| Backend | FastAPI |
| Frontend | HTML, CSS, JavaScript |
| Database | PostgreSQL |
| Explainable AI | SHAP, Integrated Gradients |
| Visualization | Matplotlib / Plotly |
| Development Environment | Google Antigravity |
| Version Control | Git and GitHub |

## 9. Dataset Requirements

The project will initially use the three datasets already selected:

- `news.csv`
- `Fake.csv` and `True.csv` from `archive (6).zip`
- `fake_or_real_news.csv.zip`

Dataset usage will be determined after data-quality inspection, label verification, and overlap analysis.

The expected dataset preparation process includes:

- Schema and label verification.
- Missing-value analysis.
- Duplicate and near-duplicate detection.
- Cross-dataset overlap analysis.
- Class distribution analysis.
- Leakage-aware training, validation, and test splitting.

The datasets will not be merged blindly. One dataset will be selected as the primary training source, while another may be used for external evaluation if its provenance and label definitions are suitable.

## 10. Model Evaluation Criteria

The models will be evaluated using:

| Metric | Purpose |
|---|---|
| Accuracy | Overall classification correctness |
| Precision | Reliability of positive predictions |
| Recall | Ability to identify positive-class samples |
| F1-score | Balance between precision and recall |
| ROC-AUC | Ability to distinguish between classes |
| Confusion Matrix | Class-wise prediction analysis |
| Training Time | Computational training cost |
| Inference Latency | Prediction response time |

The evaluation will compare standalone BERT, standalone BiLSTM, and hybrid BERT-BiLSTM under consistent experimental conditions wherever possible.

## 11. Expected Deliverables

1. Audited and preprocessed datasets.
2. Dataset analysis and visualizations.
3. Trained standalone BiLSTM model.
4. Trained standalone BERT model.
5. Trained hybrid BERT-BiLSTM model.
6. Model evaluation and comparison report.
7. Explainable AI implementation.
8. FastAPI backend.
9. PostgreSQL database integration.
10. Interactive frontend.
11. Integrated and tested application.
12. Technical documentation and final project report.

## 12. Project Scope

### Included
- Binary classification of news articles.
- BERT, BiLSTM, and hybrid model development.
- Dataset analysis and preprocessing.
- Model comparison and evaluation.
- Explainable AI.
- Web-based news analysis.
- Prediction history and database integration.

### Excluded
- Automatic verification of news against live news sources.
- Real-time monitoring of social media platforms.
- Automated fact-checking against authoritative databases.
- Image, audio, and video misinformation detection.
- Browser extensions and social media integrations.

These features may be considered for future enhancements.

## 13. Success Criteria

The project will be considered successfully completed when:

- All three model architectures are implemented and trained.
- Their performance is evaluated using consistent metrics.
- Dataset leakage and duplicate-related risks are addressed.
- The hybrid architecture is experimentally compared with both baselines.
- Explainability results can be generated for predictions.
- The FastAPI backend and frontend operate correctly.
- PostgreSQL stores and retrieves prediction history.
- The complete application passes integration testing.
- All reported experimental results are reproducible and documented.

## 14. Limitations and Responsible Use

The system identifies textual patterns associated with fake and genuine news labels in its training data. It does not independently establish whether a news claim is factually true.

Predictions may be affected by dataset bias, changing language patterns, domain differences, and previously unseen topics.

Therefore, results should be presented as **potentially fake** or **potentially genuine**, with confidence scores interpreted cautiously. The application should not present its predictions as definitive fact-checking decisions.

## 15. Future Enhancements

- Integration with external fact-checking services.
- Multilingual fake news detection.
- Real-time news analysis.
- Source credibility analysis.
- Retrieval-augmented fact verification.
- Multimodal misinformation detection.
- Browser extension for analyzing online articles.

---

**End of Document**