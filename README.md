# Explainable Fraud Detector

A fraud detection system that explains its own decisions, built to demonstrate how traditional machine learning, explainable AI and GenAI can work together to support human decision-making.

## Problem

Fewer than 6 out of every 1,000 transactions in the selected dataset are fraudulent. A model that predicts every transaction as legitimate achieves over 99% accuracy without detecting any fraud.

This project treats fraud detection as an imbalanced classification problem, then extends it with a layer most fraud detection demos skip: explaining *why* a transaction was flagged, in language a non-technical reviewer can understand and act on.

## Architecture

The system runs as four connected stages, each designed to be independently testable:

1. **Predict** — XGBoost scores the transaction and returns SHAP attributions showing which features influenced the prediction.
2. **Retrieve** — The top SHAP factors are used to query a fraud-policy knowledge base using ChromaDB and local HuggingFace embeddings, retrieving policy text relevant to the specific prediction rather than generic boilerplate.
3. **Explain** — An LLM translates the SHAP values and retrieved policy into a plain-English narrative, with explicit instructions to ground its explanation in the supplied evidence.
4. **Decide** — An agent runs a tool-calling loop, retrieving merchant fraud history and additional policy information before recommending whether to escalate or clear the transaction. Every recommendation and its generated reasoning are recorded in an audit trail.

Prediction runs without external API costs. The narrative and agent review stages are deliberately separated into their own endpoints (`/narrative` and `/review`), keeping the core model independently accessible and testable.

### Agent review workflow

```mermaid
flowchart TD
    subgraph Predict
        A[TransactionForm] --> B["/predict<br/>XGBoost + SHAP"]
    end

    subgraph Retrieve
        B --> C["/review endpoint"]
        C --> D["RAG retrieval, ChromaDB<br/>SHAP-driven query"]
    end

    subgraph Decide
        D --> E["Agent loop<br/>lookup_historical_pattern, query_policy, make_decision<br/>5-iteration cap"]
        E --> F["Audit log, SQLite"]
    end

    subgraph Display
        E --> G["Frontend<br/>stamp, SHAP chart, Agent Review"]
    end
```

## Model evaluation

Four model configurations were compared across three model families using two imbalance-handling techniques: SMOTE and class weighting.

| Model | Precision | Recall | F1 | AUC-ROC |
|---|---:|---:|---:|---:|
| Logistic Regression (class weights) | 0.05 | 0.75 | 0.10 | 0.8484 |
| Random Forest (SMOTE) | 0.75 | 0.75 | 0.75 | 0.9849 |
| XGBoost (SMOTE) | 0.70 | 0.80 | 0.75 | 0.9896 |
| **XGBoost (class weights)** | **0.34** | **0.93** | **0.49** | **0.9970** |

### Model selection and business trade-offs

**XGBoost with class weights was selected deliberately, not because it achieved the best F1 score.**

The original design prioritised detecting fraudulent transactions over reducing false positives, assuming flagged transactions would undergo further investigation rather than automatically trigger consequential actions.

However, its precision of 34% means approximately two-thirds of flagged transactions are legitimate, introducing a substantial investigation workload.

Normalising the reported metrics to 100 actual fraudulent transactions illustrates this trade-off:

| Outcome | XGBoost (SMOTE) | XGBoost (class weights) |
|---|---:|---:|
| Fraud detected | 80 | 93 |
| Fraud missed | 20 | 7 |
| False positives | ~34 | ~181 |
| Total investigations | ~114 | ~274 |

*These are illustrative counts derived from rounded evaluation metrics, not additional experimental results.*

The class-weighted model detects approximately 13 additional fraudulent transactions at the expense of 147 additional false alarms.

Whether this trade-off is justified depends on the financial cost of missed fraud, the operational cost of investigations, customer impact and available review capacity.

The selected model therefore represents a recall-oriented design decision rather than a demonstrated optimal operating point.

This trade-off also motivated the GenAI layer: providing reviewers with contextual explanations and supporting evidence to assist investigations. Its actual impact on investigation efficiency has not yet been measured.

### Model explainability

SHAP analysis identified transaction amount as the dominant contributor to model predictions, followed by merchant category and transaction hour.

Gender showed negligible feature attribution in the observed analysis. However, low feature importance alone does not establish model fairness or the absence of demographic bias.

## Data quality: found and fixed

Three data-related issues were investigated during development rather than assuming the source data was clean:

- **Merchant name artifact:** Merchant names in the source dataset carry a `fraud_` prefix regardless of actual fraud status, a quirk of the Sparkov-generated dataset. This prefix was removed before training.
- **Distance miscalculation:** The original distance feature used a raw difference between latitude and longitude coordinates rather than a real-world distance. This was replaced with a haversine calculation in kilometres. Distance is computed server-side using known merchant and cardholder locations rather than requiring users to calculate it manually.
- **Demographic features:** Gender and city population were examined using SHAP attribution. City population, a potential demographic proxy, showed a modest contribution and was retained. These observations provide initial feature-level insights but do not constitute a comprehensive fairness evaluation.

## Engineering practices

- Strict request validation on every endpoint, including bounded fields and rejection of unexpected input.
- Separate, tighter rate limits for LLM-backed endpoints to manage API costs.
- Retrieved policy text and tool outputs are treated as data rather than instructions as a defensive measure against prompt injection.
- The agent's tool-calling loop has a hard five-iteration cap. If no decision is reached, it defaults to escalation rather than failing silently.
- Every agent recommendation and its generated reasoning are recorded in a SQLite audit trail.
- Separation of deterministic ML inference from LLM-backed functionality to support independent testing and reduce unnecessary API usage.

These controls are implemented in the system, although their effectiveness under adversarial and production conditions requires further evaluation.

## Retrospective evaluation — November 2026

A retrospective review of the original implementation identified opportunities to strengthen the evaluation and better connect technical performance to business outcomes.

The reported model metrics evaluate the ML classification component, not the complete AI-assisted investigation workflow. A high-performing classifier does not guarantee accurate explanations, relevant policy retrieval or reliable agent recommendations.

A more comprehensive evaluation would assess each component independently, alongside the end-to-end workflow:

| Component | Evaluation objective |
|---|---|
| ML classification | Precision, recall, PR-AUC and threshold optimisation |
| SHAP explanations | Correct interpretation of feature contributions |
| Policy retrieval | Relevance of retrieved policy documents |
| LLM narrative | Factual accuracy, groundedness and unsupported claims |
| Agent review | Tool selection, evidence interpretation and recommendation correctness |
| Security controls | Resistance to prompt injection and unsafe behaviour |
| End-to-end workflow | Investigation accuracy, efficiency and usefulness |

Component-level evaluation would help isolate failures, while end-to-end evaluation would establish whether the complete system delivers its intended business outcome.

The main priorities for further development are:

- **Cost-sensitive model selection:** Evaluate the financial and operational consequences of false positives and false negatives, alongside systematic threshold optimisation.
- **GenAI evaluation:** Measure retrieval relevance, narrative groundedness and agent recommendation accuracy using representative test cases.
- **Business impact:** Establish whether AI-assisted investigation improves reviewer decision quality, reduces investigation time or lowers operational workload.
- **Model reliability:** Investigate potential data leakage, calibration, generalisation and performance under changing transaction patterns.

This retrospective documents limitations and future evaluation priorities. No models were retrained, and no additional experiments were conducted as part of this review.

## Tech stack

| Layer | Technologies |
|---|---|
| Machine learning | XGBoost, scikit-learn, imbalanced-learn |
| Explainability | SHAP |
| Backend | FastAPI, Python |
| RAG | ChromaDB, HuggingFace sentence-transformers (`all-MiniLM-L6-v2`) |
| LLM and agent | Claude API |
| Frontend | React, TypeScript, CSS Modules |
| Audit log | SQLite |

## Running locally

### Backend

```bash
cd backend
pip install -r requirements.txt
cp .env.example .env
```

Add your `ANTHROPIC_API_KEY` to the `.env` file to enable the AI narrative and agent review features.

```bash
uvicorn main:app --reload
```

### Frontend

In a separate terminal:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:3000` in your browser.

The backend must be running for predictions to work. The AI narrative and agent review features require an Anthropic API key and incur API usage costs. Core fraud prediction and SHAP explanations work without one.

## Dataset

Trained on the [Credit Card Transactions Fraud Detection Dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection), a public synthetic dataset containing roughly 1.3 million transactions with a fraud rate of approximately 0.58%, generated using the Sparkov simulation tool.

No real financial data is used. City, merchant and category options in the application are limited to the simulated dataset, representing roughly 1,000 cardholders rather than real-world coverage.

## Limitations

- Synthetic training data with limited cardholder and merchant coverage.
- No connection to real transactions, banks or payment networks.
- Recall-oriented model selection generates a substantial proportion of false-positive alerts.
- Model selection has not been validated through cost-sensitive evaluation or systematic threshold optimisation.
- GenAI components have not undergone comprehensive component-level or end-to-end evaluation.
- Feature attribution analysis does not establish demographic fairness.
- Prompt-injection defences have not been comprehensively stress-tested.
- LLM-backed functionality depends on external API availability.
- No demonstrated production-scale reliability or regulatory compliance.

## Project scope

This is a portfolio project demonstrating the integration of predictive machine learning, explainable AI, retrieval-augmented generation and agentic workflows within a single business-oriented system.

It explores how these technologies can complement one another, while recognising that model performance alone is not sufficient to establish the reliability or business value of an AI system.

It is not a production fraud detection system, and its recommendations should not be used to make real financial or regulatory decisions.

## Author

Built by Faisa Ahmed, 2026.

[LinkedIn](https://www.linkedin.com/in/faisa-ahmed-41768a214/) · [GitHub](https://github.com/faisaxhmed)
