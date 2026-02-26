import pandas as pd
import joblib
import logging

class InferenceEngine:
    """
    Real-time prediction engine that transforms raw sensor input 
    using a saved pipeline to predict machine failure.
    """
    def __init__(self, model_path: str, feature_engineer):
        try:
            # Load the 'brain' of the system
            self.model = joblib.load(model_path)
            # Use the fitted engineer from the training phase
            self.engineer = feature_engineer
            logging.info(f"Inference Engine initialized with model: {model_path}")
        except Exception as e:
            logging.error(f"Failed to load Inference Engine: {e}")
            raise

    def predict_status(self, raw_data: dict):
        """
        Takes a dictionary of raw sensor readings and returns a prediction.
        Example raw_data: {'type': 'L', 'air_temp_k': 300, ...}
        """
        # 1. Convert dict to DataFrame
        input_df = pd.DataFrame([raw_data])
        
        # 2. Apply the EXACT same transformations used in training
        processed_df = self.engineer.transform(input_df)
        
        # 3. Get Prediction and Probability
        prediction = self.model.predict(processed_df)[0]
        probability = self.model.predict_proba(processed_df)[0][1]
        
        status = "FAILURE PREDICTED" if prediction == 1 else "NORMAL"
        
        return {
            "status": status,
            "failure_probability": f"{probability:.2%}",
            "recommendation": "SCHEDULE MAINTENANCE" if prediction == 1 else "CONTINUE OPERATION"
        }