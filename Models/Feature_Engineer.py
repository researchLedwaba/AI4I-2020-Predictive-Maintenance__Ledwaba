import pandas as pd
import numpy as np
import logging
from sklearn.preprocessing import StandardScaler, LabelEncoder


class FeatureEngineer:
    
    #This class handles feature scaling,categorical encoding, and the creation of physics-based derived features
    
    def __init__(self):
        self.scaler=StandardScaler()
        self.label_encoder=LabelEncoder()
        self.numerical_cols=['air_temp_k', 'process_temp_k', 'rotational_speed_rpm', 
            'torque_nm', 'tool_wear_min', 'temp_diff', 'power_proxy', 'wear_stress']
    
    def _create_derived_features(self,df:pd.DataFrame)->pd.DataFrame:
        #method to calculate physical indicators
        df=df.copy()
        
        #1.Temperature Differential(Critical for Heat Dissipation Failure)
        df['temp_diff']=df['process_temp_k']-df['air_temp_k']
        #2.Power Procy(Critical for power failure)
        #Power=Torque*Angular Velocity
        df['power_proxy']=df['torque_nm']*df['rotational_speed_rpm']
        #3.Wear-Torque Interaction(Critical for overstain failure)
        df['wear_stress']=df['tool_wear_min']*df['torque_nm']
        
        return df
    
    def fit_transform(self,X:pd.DataFrame)->pd.DataFrame:
        #this methods learns to scale parameters and tranform training data
        logging.info("Engineering features and fitting scaler...")
        
        #Create physical features
        X_engineered=self._create_derived_features(X)
        #Encode 'type' (L,M,H)
        X_engineered['type']=self.label_encoder.fit_transform(X_engineered['type'])
        #Scale numerical features
        X_engineered[self.numerical_cols]=self.scaler.fit_transform(X_engineered[self.numerical_cols])
        
        return X_engineered
    
    def transform(self,X:pd.DataFrame)->pd.DataFrame:
        #Apply learned scale parameters to new/test data
        logging.info("Applying transformations to data...")
        
        X_engineered=self._create_derived_features(X)
        #Use classes learned during fit
        X_engineered['type']=self.label_encoder.transform(X_engineered['type'])
        #mean/std learning during fit(Crucial to prevent leakage!)
        X_engineered[self.numerical_cols]=self.scaler.transform(X_engineered[self.numerical_cols])
        
        return X_engineered