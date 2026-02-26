import os
import logging
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib #for saving the model

class FailureClassifier:
    #A wraper for the ml model--handles training,prediction and model storage.
    
    def __init__(self,n_estimators=100,max_depth=10,random_state=42):
        #class_weight='balanced' to  automatically handle 3% imbalance
        self.model=RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            class_weight='balanced'
        )
        logging.info(f"Initialized FailureClassifier with balanced class weights.")
        
    def train(self,X_train,y_train):
        #Trains model on engineered features
        logging.info("Starting model training...")
        self.model.fit(X_train,y_train)
        logging.info("Training completed.")
        
    def predict(self,X):
        #Returns binary predictons (0/1)
        return self.model.predict(X)
    
    def predict_proba(self,X):
        #returns probability of failure(Crucial for risk assessment)
        return self.model.predict_proba(X)[:, 1]
    
    def save_model(self, file_path: str):
        # Ensure the directory exists
        directory = os.path.dirname(file_path)
        if directory and not os.path.exists(directory):
            os.makedirs(directory)
            logging.info(f"Created directory: {directory}")
            
        joblib.dump(self.model, file_path)
        logging.info(f"Model saved to {file_path}")
        
    def load_model(self,file_path:str):
        #load the saved model
        self.model=joblib.load(file_path)
        logging.info(f"Model loaded from {file_path}")
        