# 📊 Indian Telecom Churn Prediction Dashboard

A Big Data Analytics application utilizing **PySpark** for scalable machine learning pipelines and **Streamlit** for an interactive user dashboard. The system evaluates multiple classification algorithms (Logistic Regression, Random Forest, and Gradient Boosted Trees) to predict customer churn based on subscriber demographic and behavioral patterns.

---

## 🚀 Key Features

- **Scalable Preprocessing**: Built on **PySpark DataFrame API** to easily handle and clean large datasets.
- **Automated ML Pipelines**: Implements end-to-end Spark ML `Pipeline` stages, including custom feature indexing, vector assembly, and multi-model training.
- **Class Balancing**: Applies class-weight computation during Spark training to handle class imbalance, ensuring realistic classification metrics.
- **Model Comparison Dashboard**: Renders interactive evaluation metrics (AUC ROC) comparing Logistic Regression, Random Forest, and Gradient Boosted Trees.
- **Real-Time Prediction Form**: Integrates a Streamlit input interface that queries the pre-trained Gradient Boosted Trees model to output live churn risk probability.
- **Rich Visualizations**: Illustrates subscriber demographics, usage trends, and correlations using Matplotlib and Seaborn.

---

## 🛠️ Technology Stack

- **Core Engine**: PySpark (Apache Spark)
- **Dashboard Framework**: Streamlit
- **Machine Learning**: Spark MLlib
- **Data Engineering & Visualization**: Pandas, Matplotlib, Seaborn
- **Development Platform**: Python

---

## 📈 Model Performance & Results

The system evaluates models using the **Area Under ROC (AUC)** metric. Based on training results, the performance comparison is as follows:

| Model | Evaluation Metric (AUC ROC) | Status |
| :--- | :---: | :---: |
| **GBT Classifier** | **0.5484** | 🏆 **Deployed (Best Model)** |
| **Random Forest** | **0.5303** | Alternative |
| **Logistic Regression** | **0.5058** | Baseline |

---

## 📂 Project Structure

```text
├── app.py                  # Streamlit dashboard & real-time prediction frontend
├── train.py                # PySpark model training & evaluation script
├── model_scores.json       # Exported evaluation metrics of trained models
├── .gitignore              # Configured Git exclusions (dataset, virtualenvs, local JREs)
└── README.md               # Project documentation
```

*Note: Large assets (e.g., `telecom_1M_dataset.csv` and the serialized `best_churn_model` directory) are ignored via git to keep the repository lightweight and clean.*

---

## ⚙️ Setup and Installation

### 1. Prerequisites
- Python 3.8 to 3.11 (PySpark support varies on newer Python versions)
- Java Development Kit (JDK 11 or 17)
- Hadoop binaries (e.g., `winutils` for local execution on Windows)

*Note: The project environment is pre-configured to run portably on Windows by setting local environment paths in `train.py` and `app.py`.*

### 2. Clone and Setup Environment
```bash
# Clone the repository (replace with your repository link)
git clone https://github.com/your-username/telecom-churn-prediction.git
cd telecom-churn-prediction

# Create a virtual environment and activate it
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate

# Install required dependencies
pip install pyspark streamlit pandas matplotlib seaborn
```

### 3. Model Training
To train the PySpark models, generate evaluation scores, and save the best pipeline model:
```bash
python train.py
```

### 4. Running the Dashboard
Launch the Streamlit web application to interact with predictions:
```bash
streamlit run app.py
```
