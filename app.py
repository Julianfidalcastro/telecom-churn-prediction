import os
import sys
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

# ==========================================
# Forcefully use the portable Temurin JRE embedded in the project folder to prevent PySpark module errors
os.environ["JAVA_HOME"] = r"C:\Telee\jre17\jdk-17.0.10+7-jre"
os.environ["HADOOP_HOME"] = r"C:\Telee\winutils"
os.environ["PATH"] = os.environ["HADOOP_HOME"] + r"\bin;" + os.environ.get("PATH", "")
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when
from pyspark.ml import PipelineModel

# ==========================================
# CONFIGURATION
# ==========================================
DATA_PATH = "telecom_1M_dataset.csv"
MODEL_PATH = "file:///C:/Telee/best_churn_model"
SCORES_PATH = "model_scores.json"

st.set_page_config(page_title="Telecom Churn Prediction", layout="wide")

# ==========================================
# 1. SparkSession setup
# ==========================================
@st.cache_resource
def get_spark_session():
    """Initializes and returns a PySpark session running in local mode."""
    return SparkSession.builder \
        .appName("TelecomChurnDashboard") \
        .master("local[*]") \
        .config("spark.driver.memory", "4g") \
        .config("spark.driver.host", "127.0.0.1") \
        .config("spark.driver.bindAddress", "127.0.0.1") \
        .getOrCreate()

spark = get_spark_session()

# ==========================================
# 2. Data loading & preprocessing (for Viz)
# ==========================================
def load_and_preprocess_spark(spark_session: SparkSession):
    """Loads the CSV file into a PySpark DataFrame strictly for visualization."""
    if not os.path.exists(DATA_PATH):
        st.error(f"Dataset not found at: `{DATA_PATH}`")
        st.stop()
        
    df = spark_session.read.csv(DATA_PATH, header=True, inferSchema=True)
    
    cols_to_drop = ["customer_id", "pincode", "date_of_registration"]
    existing_cols = df.columns
    df = df.drop(*[c for c in cols_to_drop if c in existing_cols])
    
    num_cols = ["age", "num_dependents", "estimated_salary", "calls_made", "sms_sent", "data_used"]
    cat_cols = ["telecom_partner", "gender", "state", "city"]
    
    df = df.fillna(0, subset=[c for c in num_cols if c in existing_cols])
    df = df.fillna("Unknown", subset=[c for c in cat_cols if c in existing_cols])
    
    if "churn" in df.columns:
        df = df.withColumn("churn", col("churn").cast("integer"))
            
    return df

@st.cache_data
def get_pandas_df():
    """Loads and converts the PySpark DataFrame to Pandas."""
    spark_df = load_and_preprocess_spark(spark)
    return spark_df.toPandas()

# ==========================================
# 3. Load Trained Model
# ==========================================
@st.cache_resource
def load_trained_model():
    """Loads the pre-trained Pipeline and its evaluation scores."""
    # Python's built-in os.path cannot natively read URI schemes, so we strip it
    local_model_path = MODEL_PATH.replace("file:///", "")
    if not os.path.exists(local_model_path) or not os.path.exists(SCORES_PATH):
        st.error("Model files missing! Please run `python train.py` first to train the ML models.")
        st.stop()
        
    try:
        best_model = PipelineModel.load(MODEL_PATH)
        with open(SCORES_PATH, "r") as f:
            scores = json.load(f)
        return best_model, scores
    except Exception as e:
        st.error(f"Failed to load existing model: {e}\nPlease run `python train.py`.")
        st.stop()

# ==========================================
# 5. Streamlit Dashboard
# ==========================================
st.title("📊 Indian Telecom Churn Prediction Dashboard")
st.subheader("Big Data Analytics Project using PySpark + Streamlit")

# Attempt assigning data to pandas
try:
    pd_df = get_pandas_df()
except Exception as e:
    st.error(f"Error initializing data: {e}")
    st.stop()

# Load best model
best_model, scores = load_trained_model()

st.markdown("---")

# Section 1 — Dataset Overview
st.markdown("### Section 1: Dataset Overview")
st.write("Top sample of the loaded dataset:")
st.dataframe(pd_df.head(100))

# Section 2 — Churn Distribution
st.markdown("### Section 2: Churn Distribution")
fig, ax = plt.subplots(figsize=(6, 4))
sns.countplot(x='churn', data=pd_df, ax=ax, palette="Set2", hue="churn", legend=False)
ax.set_title("Distribution of Non-Churners (0) vs Churners (1)")
st.pyplot(fig)
plt.close(fig)

# Section 3 — Churn by Telecom Partner
st.markdown("### Section 3: Churn by Telecom Partner")
fig, ax = plt.subplots(figsize=(8, 4))
sns.countplot(x='telecom_partner', hue='churn', data=pd_df, ax=ax, palette="Set1")
ax.set_title("Churn count grouped by Telecom Partner")
st.pyplot(fig)
plt.close(fig)

# Section 4 — Churn by State (Top 10)
st.markdown("### Section 4: Churn by State (Top 10)")
top_10_states = pd_df[pd_df['churn'] == 1]['state'].value_counts().nlargest(10).reset_index()
top_10_states.columns = ['state', 'churn_count']
fig, ax = plt.subplots(figsize=(8, 5))
sns.barplot(x='churn_count', y='state', data=top_10_states, ax=ax, palette="magma", hue="state", legend=False)
ax.set_title("Top 10 States by Churn Volume")
st.pyplot(fig)
plt.close(fig)

# Section 5 — Churn by Age Group
st.markdown("### Section 5: Churn by Age Group")
pd_df['Age Group'] = pd.cut(pd_df['age'], bins=[0, 30, 45, 60, 200], labels=["18-30", "31-45", "46-60", "60+"], right=True)
fig, ax = plt.subplots(figsize=(8, 4))
sns.countplot(x='Age Group', hue='churn', data=pd_df, ax=ax, palette="muted", order=["18-30", "31-45", "46-60", "60+"])
ax.set_title("Churn count across Age Groups")
st.pyplot(fig)
plt.close(fig)

# Section 6 — Data Usage vs Churn
st.markdown("### Section 6: Data Usage vs Churn")
fig, ax = plt.subplots(figsize=(6, 4))
sns.boxplot(x='churn', y='data_used', data=pd_df, ax=ax, palette="pastel", hue="churn", legend=False)
ax.set_title("Boxplot of Data Usage grouped by Churn Status")
st.pyplot(fig)
plt.close(fig)

# Section 7 — Correlation Heatmap
st.markdown("### Section 7: Correlation Heatmap")
numeric_cols = ["age", "num_dependents", "estimated_salary", "calls_made", "sms_sent", "data_used", "churn"]
existing_num_cols = [c for c in numeric_cols if c in pd_df.columns]
if len(existing_num_cols) > 0:
    corr = pd_df[existing_num_cols].corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", ax=ax, linewidths=0.5)
    ax.set_title("Correlation Heatmap of Numeric Features")
    st.pyplot(fig)
    plt.close(fig)

# Section 8 — Model Comparison
st.markdown("### Section 8: Model Comparison")
st.write("Evaluating AUC scores of Logistic Regression, Random Forest, and GBT Classifier:")
scores_df = pd.DataFrame(list(scores.items()), columns=['Model', 'AUC'])
best_model_name_derived = scores_df.loc[scores_df['AUC'].idxmax(), 'Model']

fig, ax = plt.subplots(figsize=(8, 5))
colors = ['green' if model == best_model_name_derived else 'gray' for model in scores_df['Model']]
sns.barplot(x='Model', y='AUC', data=scores_df, palette=colors, ax=ax, hue="Model", legend=False)
ax.set_title("Model AUC Scores")
ax.set_ylim(0, 1.0)
st.pyplot(fig)
plt.close(fig)

st.success(f"Best pre-trained model deployed: **{best_model_name_derived}**")

# Section 9 — Real-time Churn Prediction form
st.markdown("### Section 9: Real-time Churn Prediction Form")

with st.form("prediction_form"):
    col1, col2, col3 = st.columns(3)
    
    with col1:
        partner_opts = pd_df['telecom_partner'].dropna().unique() if 'telecom_partner' in pd_df.columns else ["Jio", "Airtel", "VI", "BSNL"]
        gender_opts = pd_df['gender'].dropna().unique() if 'gender' in pd_df.columns else ["Male", "Female"]
        state_opts = sorted(pd_df['state'].dropna().unique()) if 'state' in pd_df.columns else ["Maharashtra", "Delhi", "Karnataka"]
        
        in_partner = st.selectbox("Telecom Partner", list(partner_opts))
        in_gender = st.selectbox("Gender", list(gender_opts))
        in_state = st.selectbox("State", list(state_opts))
        
    with col2:
        in_age = st.number_input("Age", min_value=18, max_value=100, value=30)
        in_dependents = st.number_input("Number of Dependents", min_value=0, max_value=20, value=0)
        in_salary = st.number_input("Estimated Salary", min_value=0.0, value=50000.0, step=1000.0)
        
    with col3:
        in_calls = st.number_input("Calls Made", min_value=0, value=150)
        in_sms = st.number_input("SMS Sent", min_value=0, value=50)
        in_data = st.number_input("Data Used", min_value=0.0, value=15.0)

    submitted = st.form_submit_button("Predict Churn")
    
if submitted:
    # We generate the 1-row DataFrame explicitly within the JVM so we don't trip Python 3.14 RDD Worker core-dumps.
    query = f"""
        SELECT 
            '{in_partner}' as telecom_partner, 
            '{in_gender}' as gender, 
            '{in_state}' as state, 
            'Unknown' as city, 
            cast({in_age} as int) as age, 
            cast({in_dependents} as int) as num_dependents, 
            cast({in_salary} as double) as estimated_salary, 
            cast({in_calls} as int) as calls_made, 
            cast({in_sms} as int) as sms_sent, 
            cast({in_data} as double) as data_used
    """
    input_sdf = spark.sql(query)
    
    prediction_df = best_model.transform(input_sdf)
    
    result = prediction_df.select("prediction", "probability").collect()[0]
    pred_val = int(result["prediction"])
    prob_array = result["probability"]
    
    if len(prob_array) > 1:
        prob_churn = prob_array[1]
    else:
        prob_churn = prob_array[0]
        
    if pred_val == 1:
        st.error(f"⚠️ Prediction: **CHURN (Yes)** | Probability: {prob_churn:.2%}")
    else:
        st.success(f"✅ Prediction: **NO CHURN** | Probability: {prob_churn:.2%}")
