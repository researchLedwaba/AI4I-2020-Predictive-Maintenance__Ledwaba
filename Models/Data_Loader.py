import pandas as pd
import numpy as np
import logging
from sklearn.model_selection import train_test_split

#configuring logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class DataLoader:
    #This class gets and cleans data 
    
    def __init__(self,file_path:str , target_col:str='machine_failure'):
        self.file_path=file_path
        self.target_col=target_col
        self.raw_df=None
        self.feature_df=None
        
        self.column_mapping = {
            'UDI': 'udi',
            'Product ID': 'product_id',
            'Type': 'type',
            'Air temperature [K]': 'air_temp_k',
            'Process temperature [K]': 'process_temp_k',
            'Rotational speed [rpm]': 'rotational_speed_rpm',
            'Torque [Nm]': 'torque_nm',
            'Tool wear [min]': 'tool_wear_min',
            'Machine failure': 'machine_failure',
            'TWF': 'twf',
            'HDF': 'hdf',
            'PWF': 'pwf',
            'OSF': 'osf',
            'RNF': 'rnf'
        }
        
    def load_data(self) -> pd.DataFrame:
        #load CSV and rename columns
        try:
            logging.info(f"Loading dataset from {self.file_path}")
            self.raw_df = pd.read_csv(self.file_path)
            self.raw_df.rename(columns=self.column_mapping, inplace=True)
            return self.raw_df
        except FileNotFoundError:
            logging.error("File not found. Please check the path.")
            raise
        
    def clean_data(self):
        #remove unique identifiers to avoid the machine memorizing data
        if self.raw_df is None:
            self.load_data()
            
        #drop ID to prevent data leakage/overfitting
        self.feature_df=self.raw_df.drop(columns=['udi','product_id'])
        logging.info("Unique identifiers (UDI, Product ID) removed.")
        
    def split_data(self,test_size:float=0.2,random_state:int=42):
        #stratify split to maintain failure class ratios
        
        if self.feature_df is None:
            self.clean_data()
            
        #seperate features (X) and tyarget (Y)
        #Drop specific failure modes from X as they are part of the targert logic
        failure_modes=['twf','hdf','pwf','osf','rnf']
        X=self.feature_df.drop(columns=[self.target_col] + failure_modes)
        y=self.feature_df[self.target_col]
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=test_size, 
            random_state=random_state, 
            stratify=y  # Critical for imbalanced industrial data
        )
        
        logging.info(f"Data split complete. Train size: {len(X_train)}, Test size: {len(X_test)}")
        return X_train, X_test, y_train, y_test
    
    def get_failure_stats(self):
        #Distribution of failure types in the data set
        modes=['twf', 'hdf', 'pwf', 'osf', 'rnf']
        stats=self.raw_df[modes].sum()
        return stats
        