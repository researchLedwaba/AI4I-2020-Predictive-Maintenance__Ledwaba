import os
import pandas as pd
from sqlalchemy import create_engine

# 1. Database Connection Configuration
# Format: postgresql://username:password@localhost:port/database_name
DB_URL = "postgresql://postgres:Kion2026@localhost:5432/mining_operations"

# 2. Path to your Windows CSV (WSL path)
# Adjust this if your project folder name is slightly different
win_path = "/mnt/c/Ledwaba Projects/AI4I 2020 Predictive Maintenance__Ledwaba/Data/ai4i2020.csv"

def migrate():
    print("🚀 Starting Data Migration...")
    
    if not os.path.exists(win_path):
        print(f"❌ Error: Could not find CSV at {win_path}")
        return

    # 3. Load Data
    df = pd.read_csv(win_path)
    
    # 4. Rename columns to match SQL schema exactly
    # SQL tables use lowercase and underscores
    mapping = {
        'UDI': 'id',
        'Product ID': 'machine_id',
        'Type': 'type',
        'Air temperature [K]': 'air_temperature_k',
        'Process temperature [K]': 'process_temperature_k',
        'Rotational speed [rpm]': 'rotational_speed_rpm',
        'Torque [Nm]': 'torque_nm',
        'Tool wear [min]': 'tool_wear_min',
        'Machine failure': 'actual_failure'
    }
    
    # Select only the columns we need for the telemetry table
    df_sql = df[list(mapping.keys())].rename(columns=mapping)
    
    # 5. Connect and Upload
    try:
        engine = create_engine(DB_URL)
        # 'append' allows us to run this multiple times without deleting the table
        df_sql.to_sql('equipment_telemetry', engine, if_exists='append', index=False)
        print(f"✅ Success! {len(df_sql)} rows migrated to 'equipment_telemetry' table.")
    except Exception as e:
        print(f"❌ Database Error: {e}")

if __name__ == "__main__":
    migrate()