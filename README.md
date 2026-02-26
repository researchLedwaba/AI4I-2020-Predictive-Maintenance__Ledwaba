AI4I 2020 Predictive Maintenance System
An end-to-end Machine Learning pipeline and interactive dashboard designed to predict industrial equipment failures before they occur. This system uses sensor data to provide real-time risk assessments and actionable maintenance recommendations.

🏗️ System Architecture
The project follows a modular, object-oriented design to ensure scalability and maintainability.

Data Layer (Data_Loader.py): Handles data ingestion, cleaning, and stratified splitting to manage class imbalance.

Engineering Layer (Feature_Engineer.py): Implements physics-based feature engineering (Power Proxy, Temperature Differential) and data normalization.

Intelligence Layer (Failure_Classifier.py): A Random Forest model utilizing balanced class weights to achieve high precision on rare failure events.

Evaluation Layer (Performance_Evaluator.py): Generates Confusion Matrices and Precision-Recall curves for deep model auditing.

UI Layer (app.py): A Streamlit dashboard for real-time sensor simulation and model inference.

📊 Key Results
Precision: 95% (Minimizing false alarms for maintenance teams).

Recall: 76% (Catching the majority of failures before breakdown).

PR-AUC: 0.87 (Proven performance on imbalanced data).

Overall Accuracy: 99%.

🚀 How to Run
Clone the Repository:

Bash

git clone [your-repo-link]
cd AI4I-Predictive-Maintenance
Install Dependencies:

Bash

pip install -r requirements.txt
Train the Model:

Bash

python Models/test_script.py
Launch the Dashboard:

Bash

streamlit run UI/app.py
🛠️ Tech Stack
Language: Python 3.x

Libraries: Scikit-Learn, Pandas, NumPy, Joblib

Visualization: Matplotlib, Seaborn, Streamlit

Concepts: Predictive Maintenance, Feature Engineering, Class Imbalance Handling (Cost-Sensitive Learning).