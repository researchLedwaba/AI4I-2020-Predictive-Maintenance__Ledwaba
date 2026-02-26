import logging
import joblib
from pathlib import Path
from sklearn.metrics import classification_report

# Importing your classes
from Data_Loader import DataLoader
from Feature_Engineer import FeatureEngineer
from Failure_Classifier import FailureClassifier
from Performance_Evaluator import PerformanceEvaluator

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def run_full_pipeline():
    # 1. Define Paths
    # Using the Data folder for everything as requested
    base_path = Path(r"C:\Ledwaba Projects\AI4I 2020 Predictive Maintenance__Ledwaba\Data")
    data_file = base_path / "ai4i2020.csv"
    model_save_path = base_path / "trained_rf_model.joblib"
    engineer_save_path = base_path / "Feature_Engineer.joblib"
    
    print("\n" + "="*50)
    print("STEP 1: DATA LOADING")
    print("="*50)
    loader = DataLoader(file_path=str(data_file))
    X_train, X_test, y_train, y_test = loader.split_data()

    print("\n" + "="*50)
    print("STEP 2: FEATURE ENGINEERING")
    print("="*50)
    engineer = FeatureEngineer()
    X_train_final = engineer.fit_transform(X_train)
    X_test_final = engineer.transform(X_test)
    print(f"Features developed: {list(X_train_final.columns)}")

    print("\n" + "="*50)
    print("STEP 3: MODEL TRAINING")
    print("="*50)
    clf = FailureClassifier(n_estimators=100, max_depth=12)
    clf.train(X_train_final, y_train)

    print("\n" + "="*50)
    print("STEP 4: VISUAL EVALUATION")
    print("="*50)
    y_pred = clf.predict(X_test_final)
    y_probs = clf.predict_proba(X_test_final)
    
    evaluator = PerformanceEvaluator()
    
    print("\n[Classification Report]")
    print(classification_report(y_test, y_pred, target_names=['Normal', 'Failure']))
    
    # Saving Engineer to the Data folder
    joblib.dump(engineer, str(engineer_save_path))
    logging.info(f"Feature Engineer saved to {engineer_save_path}")

    # Visual Plots
    evaluator.plot_confusion_matrix(y_test, y_pred)
    evaluator.plot_precision_recall_curve(y_test, y_probs)

    print("\n" + "="*50)
    print("STEP 5: MODEL PERSISTENCE")
    print("="*50)
    # Saving Classifier to the Data folder
    clf.save_model(str(model_save_path))
    print(f"Pipeline complete. Model saved to: {model_save_path}")

if __name__ == "__main__":
    run_full_pipeline()