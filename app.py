from flask import Flask, request, render_template, jsonify, make_response, send_from_directory
import os
import json
from werkzeug.utils import secure_filename
from datetime import datetime, timedelta
import urllib.parse
import gzip
import shutil
import numpy as np
import pytesseract # For OCR
import sys
import cv2
import io # Needed for text_buffer
# CRITICAL IMPORT: Import MinIO/S3 configuration and utility functions
# NOTE: Assume config.py and storage_utils.py exist and are correct
from config import get_s3_client, S3_BUCKET_NAME 
from storage_utils import save_file_to_s3, get_s3_file_stream 
# NOTE: You will need to create 'config.py' and 'storage_utils.py' with the S3 logic.

# CRITICAL FIX: Ensure all imports are correct for the local filesystem storage model
# We are now switching to S3/MinIO, so 'base_dir' will be ignored for storage, 
# but retained for temporary processing paths.
from logic_media import process_media_file, determine_directory as determine_directory_media
from logic_structured import process_structured_data

try:
    from logic_document_processor import apply_document_scanner
except ImportError:
    # Fallback/warning if the helper file isn't found
    print("Warning: 'logic_document_processor.py' not found. Advanced scanning will fall back to error.")
    def apply_document_scanner(path, style=None):
        raise NotImplementedError("Advanced document scanner helper file (logic_document_processor.py) is missing!")

# Tesseract Path Fix (CRITICAL ADDITION) ---
if sys.platform == "win32":
    try:
        pytesseract.pytesseract.tesseract.cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
    except Exception:
        pass

# Embedded Custom Logic Functions - Directory Determination
EXISTING_CATEGORIES = {
    "photos_of_people": ["face", "portrait", "selfie"],
    "documents": ["text", "invoice", "receipt"],
    "nature_and_landscapes": ["green", "blue", "sky", "water"],
    "financial_documents": ["invoice", "receipt", "bill", "tax"]
}

# FIX: Update the determine_directory to use the global definition if you have one, 
# or ensure it matches the import behavior. Assuming logic_media has its own
# definition that might be overriding the simple embedded one.
def determine_directory(tags):
    """Determines the best storage directory based on a list of classification tags."""
    tags_lower = [tag.lower() for tag in tags]

    # Check for specific document types first
    if any(tag in tags_lower for tag in EXISTING_CATEGORIES["financial_documents"]):
        return "financial_documents"
    
    for category, keywords in EXISTING_CATEGORIES.items():
        if any(keyword in tags_lower for keyword in keywords):
            return category

    return "misc"

# process_ocr_scan (ADVANCED SCANNER IMPLEMENTATION)
def process_ocr_scan(f, base_dir, metadata_comment):
    """Handles file saving, advanced document scanning (perspective correction, adaptive thresholding),
    OCR processing, file movement, and result generation."""
    
    original_filename = secure_filename(f.filename)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name, ext = os.path.splitext(original_filename)
    filename = f"{name}_{timestamp}{ext}"

    # Define temporary and processed paths
    temp_path = os.path.join(base_dir, "temp_" + filename)
    processed_path = temp_path.replace("temp_", "processed_") # Used for the cleaned image

    # Save the original upload to the temp path (NEEDED FOR CV2/TESSERACT)
    f.save(temp_path)

    is_compressed = filename.lower().endswith('.gz')
    read_path = temp_path
    temp_decompressed_path = None

    # Determine file names for final storage
    text_base_name = os.path.splitext(filename.replace('.gz', ''))[0]
    scanned_image_filename = text_base_name + "_scan.png" # The clean image file
    text_filename = text_base_name + "_ocr.txt" # The text result file

    try:
        # Decompression (if needed, sets read_path to decompressed file)
        if is_compressed:
            original_file_name_base = filename[:-3]
            temp_decompressed_path = os.path.join(base_dir, "decompressed_" + original_file_name_base)
            with gzip.open(temp_path, 'rb') as f_in:
                with open(temp_decompressed_path, 'wb') as f_out:
                    shutil.copyfileobj(f_in, f_out)
            read_path = temp_decompressed_path
            
        # Extract Style Choice
        style_choice = "Automatic Document Crop & Enhance (Adobe Scan)" # Default
        parts = metadata_comment.split("|", 1)
        if len(parts) == 2:
            style_choice = parts[1].strip()

        # 1. Image Processing using Advanced Document Scanner
        processed_img = apply_document_scanner(read_path, style=style_choice)
        # CRITICAL: Always use PNG for the scanned image output to preserve quality
        cv2.imwrite(processed_path, processed_img)

        # 2. OCR Extraction
        extracted_text = pytesseract.image_to_string(processed_path)

        # 3. Tagging and Classification
        text_lower = extracted_text.lower()
        tags = ["ocr_document"]
        if any(keyword in text_lower for keyword in ["invoice", "bill", "receipt", "grocery", "purchase"]): tags.append("financial_document")
        if any(keyword in text_lower for keyword in ["address", "phone", "email"]): tags.append("potential_pii")
        
        # FIX: Ensure a summary is created for search indexing
        searchable_text_summary = extracted_text.strip().replace('\n', ' ')[:500] 
        categorization_tags = tags + ["text", "document"]
        
        target_dir_name = determine_directory(categorization_tags) 
        
        # 4. Final Storage: Upload to MinIO/S3
        
        # Upload Scanned Image (.png)
        scanned_image_key = os.path.join(target_dir_name, scanned_image_filename).replace('\\', '/')
        save_file_to_s3(processed_path, scanned_image_key) 

        # Save the Extracted Text (.txt)
        text_key = os.path.join(target_dir_name, text_filename).replace('\\', '/')
        # Write text content to a temporary BytesIO object for S3 upload
        text_buffer = io.BytesIO(extracted_text.encode('utf-8'))
        save_file_to_s3(text_buffer, text_key, is_stream=True, content_type='text/plain')


        # 5. Cleanup temporary local files
        if os.path.exists(temp_path): os.remove(temp_path)
        if os.path.exists(processed_path): os.remove(processed_path)
        if temp_decompressed_path and os.path.exists(temp_decompressed_path): os.remove(temp_decompressed_path)

        return {
            "status": "success",
            "type": "OCR_Result",
            "source_file": filename,
            "generated_text_file": text_filename,
            "scanned_image_file": scanned_image_filename,
            "extracted_text_summary": searchable_text_summary,
            "classification_tags": tags,
            "storage_location": text_key, # Path to the main indexable file (S3 Key)
            "scanned_image_location": scanned_image_key, # Path to the associated image file (S3 Key)
            "intelligence_action": f"OCR successful. Text/Scan uploaded to S3 bucket **{S3_BUCKET_NAME}**"
        }
    
    except Exception as e:
        # Cleanup on failure
        if os.path.exists(temp_path): os.remove(temp_path)
        if os.path.exists(processed_path): os.remove(processed_path)
        if temp_decompressed_path and os.path.exists(temp_decompressed_path): os.remove(temp_decompressed_path)
        
        if isinstance(e, pytesseract.TesseractNotFoundError):
            return {"status": "error", "message": "Tesseract OCR engine not found. Ensure the installation path is correct."}
        else:
            # CRITICAL: This now handles potential S3/MinIO connection errors!
            print(f"Error during OCR/S3 upload: {e}")
            return {"status": "error", "message": f"Processing or S3 upload failed: {str(e)}"}


def save_file_metadata(filepath, result):
    """Saves classification tags and other crucial data to a sidecar JSON file for indexing."""
    
    metadata_path = filepath + ".metadata.json"
    
    metadata = {
        "filename": result.get("filename"),
        "original_filename": result.get("source_file") or result.get("filename"),
        "classification_tags": result.get("classification_tags", []),
        "user_comment": request.form.get('metadata_comment', ""),
        "type": result.get("type"),
        "searchable_text_summary": result.get("extracted_text_summary", ""),
        "timestamp": datetime.now().timestamp(),
        "storage_choice": result.get("storage_choice")
    }
    
    metadata["classification_tags"] = [str(tag).lower() for tag in metadata["classification_tags"]]

    try:
        # Ensure the directory exists for the local metadata file
        os.makedirs(os.path.dirname(metadata_path), exist_ok=True)
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=4)
        return True
    except Exception as e:
        print(f"Error saving metadata for {filepath}: {e}")
        return False

app = Flask(__name__)
app.secret_key = os.environ.get('FLASK_SECRET_KEY', 'a_default_secret_key_for_dev_do_not_use_in_prod')
# We keep this for temporary local file storage only (for CV processing)
app.config['UPLOAD_FOLDER'] = 'storage' 
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Helper Functions (Unchanged)
def format_size(size):
    if size < 1024: return f"{size} B"
    elif size < 1024*1024: return f"{size/1024:.1f} KB"
    else: return f"{size/(1024*1024):.1f} MB"

def time_ago(timestamp):
    if timestamp == 0: return "N/A"
    now = datetime.now()
    dt_object = datetime.fromtimestamp(timestamp)
    diff = now - dt_object
    # FIX: Change minutes:1, hours:1, days:1 to minutes=1, hours=1, days=1
    if diff < timedelta(minutes=1): return "Just now" 
    elif diff < timedelta(hours=1): return f"{int(diff.total_seconds() // 60)} minutes ago" 
    elif diff < timedelta(days=1): return f"{int(diff.total_seconds() // 3600)} hours ago" 
    else: return f"{diff.days} days ago"

# --- Endpoints ---

@app.route('/api/status', methods=['GET'])
def get_login_status():
    return jsonify({"logged_in": True, "username": "DemoUser"})

@app.route('/api/view_file/<path:path_info>', methods=['GET'])
def view_file(path_info):
    """Handles fetching and serving a file from S3/MinIO based on its key."""
    try:
        # Use the whole URL-decoded path_info as the S3 Key
        file_key = urllib.parse.unquote(path_info) 
        
        # Simple check for path traversal attempts
        if '..' in file_key:
            return jsonify({"error": "Invalid path."}), 403

        # Fetch content from S3 (MinIO)
        # get_s3_file_stream returns (file_stream, content_length, content_type)
        
        # CRITICAL FIX: Unpack the result first, then check for None
        file_stream, content_length, content_type = get_s3_file_stream(file_key) 
        
        if file_stream is None: # Safely check if the stream is missing (NoSuchKey)
            return jsonify({"error": f"File not found in S3 bucket at key: {file_key}"}), 404

        filename = file_key.split('/')[-1] # Get filename for extension check

        # Map file extensions to MimeTypes if S3 didn't provide a perfect one
        original_ext = filename.split('.')[-1].lower() if '.' in filename else 'bin'
        mimetype_map = {
            'pdf': 'application/pdf', 'json': 'application/json', 'txt': 'text/plain',
            'jpg': 'image/jpeg', 'jpeg': 'image/jpeg', 'png': 'image/png',
            'mp4': 'video/mp4', 'mov': 'video/quicktime', 'mp3': 'audio/mpeg', 'wav': 'audio/wav',
            'zip': 'Archive', 'gz': 'application/gzip' # Added gz
        }
        
        # Use S3's Content-Type if provided, otherwise map the extension
        final_mimetype = content_type or mimetype_map.get(original_ext, 'application/octet-stream')

        # Handle Compressed Files (.gz) 
        if filename.endswith('.gz'):
            try:
                # Read the GZIP stream, decompress it
                with gzip.GzipFile(fileobj=file_stream) as f_in:
                    decompressed_content = f_in.read()
                
                # Try to determine the original MIME type for the decompressed file
                original_filename = filename.replace('.gz', "")
                original_ext = original_filename.split('.')[-1].lower() if '.' in original_filename else 'bin'
                
                # Determine response MIME type for the uncompressed content
                response_mimetype = mimetype_map.get(original_ext, 'application/octet-stream')
                
                response = make_response(decompressed_content)
                response.headers['Content-Type'] = response_mimetype
                response.headers['Content-Length'] = str(len(decompressed_content))
                return response
            except Exception as e:
                print(f"Error during decompression of GZIP file: {e}")
                return jsonify({"error": f"Failed to decompress and serve file from S3: {e}"}), 500

        # Handle Uncompressed Files (Return stream directly)
        response = make_response(file_stream.read())
        response.headers['Content-Type'] = final_mimetype
        response.headers['Content-Length'] = str(content_length) # Ensure length is a string
        # IMPORTANT: If the browser shows a black square, try adding these headers for caching
        response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
        response.headers['Pragma'] = 'no-cache'
        return response


    except Exception as e:
        # This catches network errors that happen during the get_s3_file_stream execution
        print(f"Error viewing file from S3: {e}")
        return jsonify({"error": f"An unexpected error occurred: {e}"}), 500

@app.route('/api/search', methods=['GET'])
def search_files():
    """Implements intelligent, natural language search over file metadata and content."""
    # NOTE: This function currently performs LOCAL file system search for metadata sidecar files.
    
    query = request.args.get('q', "").lower().strip()
    if not query:
        return jsonify({"results": []})

    query_keywords = set(query.split())
    search_results = {}
    
    file_type_map = {
        'pdf': 'Document', 'jpg': 'Image', 'jpeg': 'Image', 'png': 'Image',
        'mp4': 'Video', 'mov': 'Video', 'mp3': 'Audio', 'wav': 'Audio',
        'zip': 'Archive', 'json': 'JSON', 'txt': 'Document', 'gz': 'Archive'
    }

    try:
        # 1. Iterate through ALL stored files and look for metadata sidecar files (LOCAL ONLY)
        for category_dir in os.listdir(app.config['UPLOAD_FOLDER']):
            category_path = os.path.join(app.config['UPLOAD_FOLDER'], category_dir)
            if not os.path.isdir(category_path):
                continue

            for filename in os.listdir(category_path):
                filepath = os.path.join(category_path, filename)
                if not os.path.isfile(filepath):
                    continue

                # Ignore metadata files and OCR text files from being indexed as primary content
                if filename.endswith((".metadata.json", "_ocr.txt")):
                    continue

                metadata_path = filepath + ".metadata.json"
                is_match = False
                match_score = 0
                
                if os.path.exists(metadata_path):
                    try:
                        with open(metadata_path, 'r', encoding='utf-8') as mf:
                            metadata = json.load(mf)
                        
                        tags_lower = [tag.lower() for tag in metadata.get("classification_tags", [])]
                        
                        # Scoring Logic:
                        # 1. Direct Filename Match (+10)
                        if query in filename.lower():
                            is_match = True
                            match_score += 10

                        # 2. Tag Match (Natural Language Search - +5 per keyword)
                        for keyword in query_keywords:
                            if keyword in tags_lower:
                                is_match = True
                                match_score += 5
                        
                        # 3. Extracted Text Summary Match (OCR/Structured/Media Tags - +8)
                        summary = metadata.get("searchable_text_summary", "").lower()
                        
                        # FIX: Check if ANY of the query keywords are in the summary
                        summary_keywords = set(summary.split())
                        if any(keyword in summary_keywords for keyword in query_keywords):
                            is_match = True
                            match_score += 8
                        
                        # 4. Category/User Comment Match (+2)
                        user_comment = metadata.get("user_comment", "").lower()
                        if query in category_dir.lower() or query in user_comment:
                            is_match = True
                            match_score += 2
                        
                        if is_match and match_score > 0:
                            path_info = os.path.join(category_dir, filename).replace('\\', '/')
                            
                            # Only add if score is higher, ensuring best match is kept
                            if path_info not in search_results or match_score > search_results[path_info]['score']:
                                ext = filename.split('.')[-1].lower() if '.' in filename else ""
                                type_label = file_type_map.get(ext, 'Other')
                                
                                search_results[path_info] = {
                                    "name": filename,
                                    # size is local only due to reliance on local metadata search index
                                    "size": format_size(os.path.getsize(filepath)), 
                                    "type": type_label,
                                    "category": category_dir,
                                    "timestamp": os.path.getmtime(filepath),
                                    "server_path_info": path_info,
                                    "score": match_score
                                }
                    except Exception as e:
                        print(f"Error processing metadata for {filename}: {e}")
                        pass # Ignore corrupted metadata files

    except Exception as e:
        return jsonify({"error": f"Internal server error during search: {str(e)}"}), 500

    # Sort results by score (most relevant first)
    final_results = sorted(search_results.values(), key=lambda x: x['score'], reverse=True)

    # Clean up results for frontend
    for res in final_results:
        del res['score']
        res['category'] = time_ago(res['timestamp']) # Use time_ago for display

    return jsonify({"results": final_results})

# Data & Utility Endpoints

@app.route('/api/store', methods=['POST'])
def store_data():
    metadata_comment = request.form.get('metadata_comment', "")
    auto_compress = 'auto_compress' in request.form
    result = None

    # 1. Check for file upload
    if 'file' in request.files and request.files['file'].filename != "":
        f = request.files['file']
        filename = f.filename
        ext = filename.split('.')[-1].lower() if '.' in filename else ""
        
        # Structure definitions are flexible, here for rough grouping
        structured_extensions = ['csv', 'xlsx', 'xls', 'json', 'yaml', 'yml', 'xml', 'ini']

        if ext in structured_extensions:
            # PATHWAY 1: STRUCTURED DATA
            # NOTE: process_structured_data needs to be updated to use S3/MinIO for final storage
            result = process_structured_data(f, metadata_comment, app.config['UPLOAD_FOLDER'], auto_compress)
            
        elif 'ocr_scan_request' in metadata_comment.lower():
            # PATHWAY 2: ADVANCED OCR SCAN (Now uses S3 inside)
            result = process_ocr_scan(f, app.config['UPLOAD_FOLDER'], metadata_comment)
            
        else:
            # PATHWAY 3: DEEP MEDIA ANALYSIS (Image, Video, Audio, etc.)
            document_scan_style = request.form.get('document_scan_style') # Used only for image files
            # NOTE: process_media_file needs to be updated to use S3/MinIO for final storage
            # IMPORTANT: process_media_file needs to return the S3 key in 'storage_location' 
            # and set 'type'='Media/File'
            result = process_media_file(
                f, 
                app.config['UPLOAD_FOLDER'],
                metadata_comment,
                auto_compress,
                document_scan_style
            )

    # 2. Check for raw JSON paste
    elif 'json_data' in request.form and request.form['json_data'].strip():
        json_string = request.form['json_data']
        # PATHWAY 1 (Cont.): STRUCTURED DATA (Raw JSON string)
        # NOTE: process_structured_data needs to be updated to use S3/MinIO for final storage
        result = process_structured_data(json_string, metadata_comment, app.config['UPLOAD_FOLDER'], auto_compress)
    
    else:
        return jsonify({"status": "error", "message": "No file or JSON data provided."}), 400

    # 3. Finalize and Index (CRITICAL STEP FOR SEARCH)
    if result and result.get("status") == "success":
        # CRITICAL: The path is now an S3 object key, but we treat it as a path for local metadata file creation
        relative_path_info = result.get("storage_location") 
        # Recreate the local path structure based on the S3 key for metadata storage
        full_server_path = os.path.join(app.config['UPLOAD_FOLDER'], relative_path_info.replace('/', os.sep))
        
        # Ensure the local directory structure for metadata exists
        metadata_dir = os.path.dirname(full_server_path)
        os.makedirs(metadata_dir, exist_ok=True)


        # FIX: Ensure a searchable summary exists for non-OCR media files
        if result.get("type") in ["Media/File", "Structured_Data"] and not result.get("extracted_text_summary"):
            tags_string = " | ".join(result.get("classification_tags", []))
            user_comment = request.form.get('metadata_comment', "")
            # Create a summary using filename, tags, and user comment
            result["extracted_text_summary"] = f"File: {result.get('filename')}. Tags: {tags_string}. Comment: {user_comment}"

        if result.get("type") == "OCR_Result" and result.get("scanned_image_location"):
            # 1. Save metadata for the main OCR text file
            save_file_metadata(full_server_path, result)

            # 2. Save metadata for the associated image file (linked to the text file)
            # NOTE: We must reconstruct the image path based on the key
            image_path = os.path.join(app.config['UPLOAD_FOLDER'], result.get("scanned_image_location").replace('/', os.sep))
            os.makedirs(os.path.dirname(image_path), exist_ok=True)

            image_metadata_result = {
                "filename": result["scanned_image_file"],
                "source_file": result["source_file"],
                "classification_tags": result["classification_tags"],
                "type": "Scanned_Image",
                "extracted_text_summary": result["extracted_text_summary"],
                "storage_choice": "Document_Scan"
            }
            # Save the metadata for the image file as well
            save_file_metadata(image_path, image_metadata_result)
        else:
            # Standard case: save metadata for the single processed file
            save_file_metadata(full_server_path, result)

        return jsonify(result)
    
    return jsonify(result or {"status": "error", "message": "Unknown error during processing."}), 500


@app.route('/api/stats', methods=['GET'])
def get_dashboard_stats():
    # NOTE: This function still relies entirely on LOCAL file system checks (os.listdir, os.path.getsize, etc.)
    total_size = 0
    total_files = 0
    last_upload_time = 0
    MAX_STORAGE = 100 * 1024 * 1024 * 1024 # 100 GB

    try:
        for category_dir in os.listdir(app.config['UPLOAD_FOLDER']):
            category_path = os.path.join(app.config['UPLOAD_FOLDER'], category_dir)
            if os.path.isdir(category_path):
                for filename in os.listdir(category_path):
                    filepath = os.path.join(category_path, filename)
                    if os.path.isfile(filepath):
                        # Ignore metadata sidecar files in file count and size
                        if filename.endswith(".metadata.json"):
                            continue
                        
                        total_files += 1
                        size = os.path.getsize(filepath)
                        total_size += size
                        last_upload_time = max(last_upload_time, os.path.getmtime(filepath))
    except Exception:
        return jsonify({
            "storage_used": "Error", "storage_total": format_size(MAX_STORAGE),
            "files_processed": "Error", "last_upload": "Error"
        }), 500

    last_upload_string = time_ago(last_upload_time) if last_upload_time > 0 else "N/A"
    return jsonify({
        "storage_used": format_size(total_size),
        "storage_total": format_size(MAX_STORAGE),
        "files_processed": total_files,
        "last_upload": last_upload_string
    })

@app.route('/api/recent_files', methods=['GET'])
def get_recent_files():
    # NOTE: This function still relies entirely on LOCAL file system checks (os.listdir)
    file_list = []
    file_type_map = {
        'pdf': 'Document', 'jpg': 'Image', 'jpeg': 'Image', 'png': 'Image',
        'mp4': 'Video', 'mov': 'Video', 'mp3': 'Audio', 'wav': 'Audio',
        'zip': 'Archive', 'json': 'JSON', 'txt': 'Document', 'gz': 'Archive'
    }

    try:
        for category_dir in os.listdir(app.config['UPLOAD_FOLDER']):
            category_path = os.path.join(app.config['UPLOAD_FOLDER'], category_dir)
            if os.path.isdir(category_path):
                for filename in os.listdir(category_path):
                    filepath = os.path.join(category_path, filename)
                    if os.path.isfile(filepath) and not filename.endswith(".metadata.json"):
                        
                        size_bytes = os.path.getsize(filepath)
                        mod_time = os.path.getmtime(filepath)
                        original_filename = filename
                        
                        ext = 'gz' if filename.endswith('.gz') else (filename.split('.')[-1].lower() if '.' in filename else "")
                        type_label = file_type_map.get(ext, 'Other')

                        # Create the relative path string needed by the view_file endpoint (S3 Key format)
                        path_info = os.path.join(category_dir, filename).replace('\\', '/')

                        file_list.append({
                            "name": original_filename,
                            "size": format_size(size_bytes),
                            "type": type_label,
                            "category": category_dir,
                            "timestamp": mod_time,
                            "server_path_info": path_info
                        })

    except Exception as e:
        print(f"Error fetching recent files: {e}")
        return jsonify({"error": f"Failed to list files: {str(e)}", "recent_files": []}), 500

    file_list.sort(key=lambda x: x['timestamp'], reverse=True)
    return jsonify({"recent_files": file_list[:6]})

# Main page route
@app.route('/')
def index():
    return render_template('index.html', logged_in=True, username='DemoUser')

if __name__ == '__main__':
    # CRITICAL FIX FOR DOCKER NETWORKING: Match the port specified in docker-compose.yml
    app.run(host='0.0.0.0', port=8080, debug=True)