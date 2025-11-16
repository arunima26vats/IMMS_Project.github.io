import os
import io
import logging
import sys
# *** ADDED: Import the ClientError exception from botocore for specific error handling ***
from botocore.exceptions import ClientError 

# Import the necessary components from config.py
# We now import the function (get_s3_client) and the constant (S3_BUCKET_NAME).
try:
    from config import get_s3_client, S3_BUCKET_NAME
    # Increase the maximum recursion depth for complex Boto3/thread logic if needed
    sys.setrecursionlimit(2000) 
except ImportError:
    # Fallback/Error handling if config is not set up correctly
    raise EnvironmentError("Configuration for S3/MinIO is missing. Please ensure config.py is correctly set up.")

logger = logging.getLogger(__name__)

def save_file_to_s3(source, key, is_stream=False):
    """
    Uploads a file or a file stream to the configured S3/MinIO bucket.
    
    This function now safely calls get_s3_client() to ensure the client is
    initialized only when the application logic attempts the upload,
    resolving the earlier race condition.

    Args:
        source (str or io.BytesIO): The local file path or an in-memory stream object.
        key (str): The destination object key (path) in the S3 bucket.
        is_stream (bool): True if the source is an in-memory stream (BytesIO), 
                          False if it's a local file path.
    Returns:
        bool: True on success, raises exception on failure.
    """
    # 1. Get the S3 client instance
    s3_client = get_s3_client()
    
    try:
        if is_stream:
            # For in-memory streams
            s3_client.upload_fileobj(
                source,
                S3_BUCKET_NAME,
                key
            )
        else:
            # For local files (used for processed images/OCRed files)
            s3_client.upload_file(
                source,
                S3_BUCKET_NAME,
                key
            )
        logger.info(f"Successfully uploaded object to s3://{S3_BUCKET_NAME}/{key}")
        return True
    except Exception as e:
        logger.error(f"S3/MinIO Upload Failed for key {key}: {e}")
        # Re-raise the exception so it can be handled by the Flask route (`app.py`)
        # The specific error 'Could not connect to the endpoint URL...' will be caught here
        raise RuntimeError(f"S3/MinIO Upload Error: {e}")


def get_s3_file_stream(key):
    """
    Fetches a file stream and content size from the S3/MinIO bucket.

    Args:
        key (str): The S3 object key (path).

    Returns:
        tuple: (io.BytesIO object of file content, content_length), 
               or (None, None) if the file is not found.
    """
    # 1. Get the S3 client instance
    s3_client = get_s3_client()
    
    try:
        response = s3_client.get_object(Bucket=S3_BUCKET_NAME, Key=key)
        
        # Read the stream content into an in-memory buffer
        file_stream = io.BytesIO(response['Body'].read())
        content_length = response['ContentLength']
        
        return file_stream, content_length

    # *** MODIFIED: Use the imported ClientError to correctly catch the NoSuchKey error ***
    except ClientError as e:
        # Check if the error is specifically a 'NoSuchKey' error (HTTP 404)
        if e.response['Error']['Code'] == 'NoSuchKey':
            logger.warning(f"File not found in S3 bucket: {key}")
            return None, None
        else:
            # Re-raise all other S3 client errors
            logger.error(f"S3/MinIO Download Failed for key {key} with ClientError: {e}")
            raise RuntimeError(f"S3/MinIO Download Error: {e}")

    except Exception as e:
        logger.error(f"S3/MinIO Download Failed for key {key}: {e}")
        raise RuntimeError(f"S3/MinIO Download Error: {e}")