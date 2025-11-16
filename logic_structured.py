import json
import os
import gzip
import shutil
import hashlib
from datetime import datetime
import io # Added for BytesIO stream handling

import pandas as pd
import openpyxl
import yaml
import configparser
import xml.etree.ElementTree as ET
from werkzeug.datastructures import FileStorage

# CRITICAL IMPORT: Use S3 utility for saving the final JSON
from storage_utils import save_file_to_s3

def has_nested_complexity(data):
    """Checks if the data contains nested objects or arrays, favoring NoSQL."""
    if isinstance(data, dict):
        for value in data.values():
            if isinstance(value, (dict, list)):
                return True
    elif isinstance(data, list) and data:
        if isinstance(data[0], dict):
            return has_nested_complexity(data[0])
        elif isinstance(data[0], list):
            return True
    return False

def generate_schema_from_df(df, table_name):
    """Analyzes a pandas DataFrame to suggest SQL column names and types."""
    schema = {}
    for col in df.columns:
        dtype = df[col].dtype
        
        if pd.api.types.is_integer_dtype(dtype):
            db_type = "INTEGER"
        elif pd.api.types.is_float_dtype(dtype):
            db_type = "REAL"
        elif pd.api.types.is_bool_dtype(dtype):
            db_type = "BOOLEAN"
        elif pd.api.types.is_datetime64_any_dtype(dtype):
            db_type = "TIMESTAMP"
        else:
            max_len = df[col].astype(str).str.len().max()
            db_type = f"VARCHAR({min(max_len * 2, 255)})" if max_len < 128 else "TEXT"
            
        schema[col] = db_type

    columns = [f"{k} {v}" for k, v in schema.items()]
    return f"CREATE TABLE {table_name} (ID INTEGER PRIMARY KEY, " + ", ".join(columns) + ");", schema

def generate_tags_from_df(df):
    """Generates analytical tags based on DataFrame statistics (Time Series Intelligence)"""
    tags = ["data_table", "homogeneous"]
    numeric_cols = df.select_dtypes(include=['number']).columns

    if any('timestamp' in col.lower() or 'date' in col.lower() for col in df.columns):
        tags.append("time_series")

    if len(numeric_cols) > 0:
        tags.append("numeric_data")
        # Check for volatility
        if df[numeric_cols].std().mean() > df[numeric_cols].mean().mean() * 0.1:
            tags.append("volatile_data")
            
    return tags

def process_structured_data(file_input, metadata_comment, base_dir, auto_compress=False):
    """Intelligently analyzes and processes JSON, CSV, Excel, XML, YAML, and INI data."""
    data = None
    df = None
    file_name = f"structured_input_{datetime.now().strftime('%Y%m%d%H%M%S')}"
    ext = 'json'
    tags = []
    temp_path = None

    # 1. HANDLE INPUT TYPE (STRING vs. FILE)
    if isinstance(file_input, str):
        try:
            data = json.loads(file_input)
            tags.append("raw_json_input")
        except json.JSONDecodeError:
            return {"status": "error", "message": "Invalid raw JSON provided."}

    elif isinstance(file_input, FileStorage):
        file_name = file_input.filename
        ext = file_name.split('.')[-1].lower()
        
        # Save to temporary disk for Pandas/XML/YAML parsers
        temp_dir = os.path.join(base_dir, "temp_struct")
        os.makedirs(temp_dir, exist_ok=True)
        temp_path = os.path.join(temp_dir, file_name)
        file_input.save(temp_path)

        try:
            # 2. FILE-SPECIFIC PARSING
            if ext == 'csv':
                df = pd.read_csv(temp_path)
                tags.extend(["csv_data"])
            elif ext in ['xlsx', 'xls']:
                df = pd.read_excel(temp_path)
                tags.extend(["spreadsheet", "excel_data"])
            elif ext in ['yaml', 'yml']:
                with open(temp_path, 'r') as f:
                    data = yaml.safe_load(f)
                tags.extend(["config_file", "yaml_config"])
            elif ext == 'xml':
                tree = ET.parse(temp_path)
                root = tree.getroot()
                tags.extend(["config_file", "xml_config"])
                # Simple representation for complexity analysis
                data = {root.tag: {child.tag: child.text for child in root.findall('*')}} 
            elif ext == 'ini':
                config = configparser.ConfigParser()
                config.read(temp_path)
                data = {section: dict(config.items(section)) for section in config.sections()}
                tags.extend(["config_file", "ini_config"])
            elif ext == 'json':
                with open(temp_path, 'r') as f:
                    data = json.load(f)
                tags.append("json_file")
            else:
                return {"status": "error", "message": f"Unsupported structured file type: {ext}"}

        except Exception as e:
            return {"status": "error", "message": f"Failed to parse {ext} file: {e}"}

        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    # 3. INTELLIGENT STORAGE DECISION & SCHEMA GENERATION
    table_name = "data_batch_" + hashlib.sha1(file_name.encode()).hexdigest()[:6]
    schema_output = "No fixed schema required (Document-based storage)."
    storage_choice = "NoSQL (Document/Config)"

    if df is not None:
        storage_choice = "SQL (Heuristic: DataFrame Structure)"
        schema_output, _ = generate_schema_from_df(df, table_name)
        tags.extend(generate_tags_from_df(df))
        data = df.to_dict(orient='records')
        
    elif data is not None:
        if has_nested_complexity(data):
            storage_choice = "NoSQL (Heuristic: Nested Complexity)"
        else:
            try:
                temp_df = pd.DataFrame(data)
                storage_choice = "SQL (Heuristic: Flat/Homogeneous)"
                schema_output, _ = generate_schema_from_df(temp_df, table_name)
            except ValueError:
                storage_choice = "NoSQL (Document/Config)"

    # Add user metadata and finalize tags
    if metadata_comment: tags.extend(metadata_comment.lower().split())
    
    # Determine target directory
    target_dir_name = "Structured_Data"
    if "time_series" in tags: target_dir_name = "Time_Series"
    if "config_file" in tags: target_dir_name = "Configuration"
    
    # Use a generic JSON file name for the saved structured data
    final_file_name_base = table_name + ".json" 
    final_file_name = final_file_name_base

    # 4. SAVE THE FINAL JSON REPRESENTATION (S3/MinIO Upload)
    intelligence_action = f"Designated for **{storage_choice}**. Entity: {table_name}"
    
    # Serialize the data to a JSON string
    json_data = json.dumps(data, indent=2)
    data_buffer = io.BytesIO(json_data.encode('utf-8'))
    
    if auto_compress:
        final_file_name += ".gz"
        compressed_buffer = io.BytesIO()
        
        # Compress the data in memory
        with gzip.open(compressed_buffer, 'wb') as f_out:
            f_out.write(data_buffer.getvalue())
        
        compressed_buffer.seek(0)
        final_stream = compressed_buffer
        intelligence_action += ". Data **auto-compressed**."
    else:
        data_buffer.seek(0)
        final_stream = data_buffer
        intelligence_action += ". Data stored as plain JSON."

    # Final destination key in S3/MinIO
    s3_key = os.path.join(target_dir_name, final_file_name).replace('\\', '/')
    
    # CRITICAL: Upload the stream to S3/MinIO
    try:
        save_file_to_s3(final_stream, s3_key, is_stream=True)
    except Exception as e:
        return {"status": "error", "message": f"S3/MinIO upload failed during structured data save: {e}"}

    # 5. Return the Full Result
    # The S3 key is the storage location
    return {
        "status": "success",
        "type": "Structured Data",
        "storage_choice": storage_choice,
        "db_entity_name": table_name,
        "filename": final_file_name,
        "storage_location": s3_key,
        "generated_schema": schema_output,
        "classification_tags": tags,
        "intelligence_action": intelligence_action
    }