import os
import boto3
from botocore.client import Config
import logging
import sys

# Setting recursion limit higher can prevent errors in deep Boto3 calls
sys.setrecursionlimit(2000) 

logger = logging.getLogger(__name__)

# --- 1. S3/MinIO Configuration (Reads from docker-compose.yml Environment) ---

S3_ENDPOINT_URL = os.environ.get('S3_ENDPOINT_URL', 'http://minio:9000') 
S3_ACCESS_KEY = os.environ.get('S3_ACCESS_KEY', 'imms_dev_user')
S3_SECRET_KEY = os.environ.get('S3_SECRET_KEY', 'imms_dev_password')
# CRITICAL: This line must be present and correctly spelled for imports to succeed.
S3_BUCKET_NAME = os.environ.get('S3_BUCKET_NAME', 'imms-storage') 

# --- 2. S3 Client Initialization (Lazy Loaded) ---

# Initialize the global client variable to None
S3_CLIENT = None 

def get_s3_client():
    """
    Initializes and returns a configured S3 client (Boto3).
    Uses lazy initialization to ensure the client is only created once.
    """
    global S3_CLIENT
    
    # Check if the client has already been initialized
    if S3_CLIENT is not None:
        return S3_CLIENT

    # If not initialized, create and store it
    logger.info("Initializing S3/MinIO client...")
    try:
        S3_CLIENT = boto3.client(
            's3',
            endpoint_url=S3_ENDPOINT_URL, 
            aws_access_key_id=S3_ACCESS_KEY,
            aws_secret_access_key=S3_SECRET_KEY,
            # CRITICAL FIX: Disable SSL verification for HTTP/self-signed certs in Docker
            verify=False,
            config=Config(
                signature_version='s3v4',
                # CRITICAL FIX: Force MinIO/S3 connection to use path-style addressing.
                s3={'addressing_style': 'path'} 
            ) 
        )
        logger.info("S3/MinIO client successfully initialized.")
        return S3_CLIENT
    except Exception as e:
        logger.error(f"Error initializing S3/MinIO client: {e}")
        # Re-raise the exception so the app can handle the critical failure
        raise RuntimeError(f"Failed to connect to MinIO/S3: {e}")