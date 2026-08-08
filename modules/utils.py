import pandas as pd
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, 'instance', 'db.sqlite')

def get_db_connection():
    import sqlite3
    return sqlite3.connect(DB_PATH)

def read_robust_csv(filepath, section_name=None):
    """
    Reads a CSV file, handling the TreasureAI combined format with section headers.
    """
    try:
        # Check if file exists
        if not os.path.exists(filepath):
            print(f"ERROR: File not found at {filepath}")
            return pd.DataFrame()

        # Try to read with different encodings
        try:
            df = pd.read_csv(filepath, dtype=str, encoding='utf-8')
        except UnicodeDecodeError:
            df = pd.read_csv(filepath, dtype=str, encoding='latin1')
        
        # If it's the combined format
        if 'source_table' in df.columns:
            # Filter out section header rows (starting with ===)
            df = df[~df['source_table'].astype(str).str.contains('===', na=False)]
            
            # If a specific section is requested
            if section_name:
                section_df = df[df['source_table'].astype(str).str.strip() == section_name]
                if not section_df.empty:
                    df = section_df
                else:
                    print(f"WARNING: Section '{section_name}' not found in {filepath}")
            
            # Convert numeric columns
            for col in df.columns:
                try:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
                except:
                    pass
        else:
            # Standard CSV, just reload with standard types
            try:
                df = pd.read_csv(filepath, encoding='utf-8')
            except UnicodeDecodeError:
                df = pd.read_csv(filepath, encoding='latin1')
            
        # Standard cleaning - replace all NaNs/Infs with 0 immediately
        df = df.replace([np.inf, -np.inf], np.nan).fillna(0)
        return df
    except Exception as e:
        import traceback
        print(f"CRITICAL ERROR reading CSV {filepath}:")
        traceback.print_exc()
        return pd.DataFrame()
