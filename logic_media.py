from PIL import Image
import os
import numpy as np
from werkzeug.utils import secure_filename
import gzip
import shutil
import json
import cv2 # Import OpenCV for Computer Vision
import io # For handling in-memory file streams
import exifread # For image metadata
import tempfile # For temporary local file creation
from datetime import datetime
import colorsys # For HSV color analysis

# ----------------------------------------------------------------------
# ✅ NEW AI IMPORTS
# ----------------------------------------------------------------------
import tensorflow as tf
# Check if TensorFlow is available; wrap imports to prevent crashes if it's missing
try:
    from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
    from tensorflow.keras.preprocessing import image
    # Use a global variable to load the model only ONCE when the script first runs
    global CLASSIFICATION_MODEL
    CLASSIFICATION_MODEL = None
    AI_ENABLED = True
except ImportError:
    print("Warning: TensorFlow/Keras not found. AI classification is disabled.")
    AI_ENABLED = False
# ----------------------------------------------------------------------

# CRITICAL IMPORT: Used to upload the final file stream to MinIO/S3
from storage_utils import save_file_to_s3

# --- Global Metadata Database (EXPANDED and RETHOUGHT) ---
global EXISTING_CATEGORIES
EXISTING_CATEGORIES = {
    "pet_photos": ["dog", "cat", "pet", "animal", "domestic", "puppy", "kitten", "fur"],
    "photos_of_people": ["face", "portrait", "selfie", "person", "human", "group", "family"],
    # Refined Nature tags: removed 'blue' and 'landscape' as primary keywords 
    # to reduce false positives from simple CV analysis (color/aspect ratio).
    "nature_and_landscapes": ["green", "sky", "water", "tree", "outdoor", "field", "mountain", "cloud", "sun", "landscape"],
    "city_and_architecture": ["city", "building", "street", "urban", "architecture", "bridge", "night_mode"],
    "code_files": ["python", "javascript", "class", "function", "import", "code", "repo", "library", "syntax", "github"],
    "technical_logs": ["error", "warning", "traceback", "timestamp", "log", "debug", "server_data"],
    "geo_tagged_media": ["gps", "location", "geospatial", "coordinates", "travel", "map"],
    "video_clips": ["video", "clip", "duration", "framerate", "movie", "recording"],
    "audio_files": ["audio", "speech", "music", "wav", "mp3", "voice", "podcast"],
    "unclassified_documents": ["text", "document", "pdf", "docx", "paper", "scan", "archive"],
    "misc": ["unclassified"]
}

# ----------------------------------------------------------------------
# ✅ IMPLEMENTED INTELLIGENCE LAYER (MobileNetV2)
# ----------------------------------------------------------------------
def get_content_tags_from_image(temp_image_path):
    """
    Runs image classification using a pre-trained MobileNetV2 model.
    Returns a list of specific object tags (e.g., 'dog', 'Labrador_retriever').
    """
    if not AI_ENABLED:
        return []

    global CLASSIFICATION_MODEL
    
    # Lazy load the model (only load it the first time the function is called)
    if CLASSIFICATION_MODEL is None:
        try:
            # Load MobileNetV2 pre-trained on ImageNet
            # Use 'include_top=True' and default 'imagenet' weights
            CLASSIFICATION_MODEL = MobileNetV2(weights='imagenet')
            print("Successfully loaded MobileNetV2 model for content analysis.")
        except Exception as e:
            print(f"Error loading MobileNetV2 model. Check network/install: {e}")
            return []
            
    try:
        # 1. Load the image and resize it to the required 224x224 input size
        img = image.load_img(temp_image_path, target_size=(224, 224))
        
        # 2. Convert to a numpy array and expand dimensions for the model (batch size of 1)
        x = image.img_to_array(img)
        x = np.expand_dims(x, axis=0)
        
        # 3. Preprocess the input
        x = preprocess_input(x)
        
        # 4. Predict probabilities
        predictions = CLASSIFICATION_MODEL.predict(x, verbose=0)
        
        # 5. Decode the top 3 predictions (class name, description, probability)
        decoded_predictions = decode_predictions(predictions, top=3)[0]
        
        content_tags = []
        for (imagenet_id, label, score) in decoded_predictions:
            if score > 0.2: # Only use predictions with over 20% confidence
                # Add the human-readable label
                tag = label.lower().replace(' ', '_')
                content_tags.append(tag)
                
                # Automatically add the parent category tag for better matching
                if 'dog' in tag or 'cat' in tag or 'puppy' in tag or 'kitten' in tag:
                    content_tags.append("pet")
                    content_tags.append("animal") # Ensure robust classification
        
        return list(set(content_tags)) # Return unique tags
        
    except Exception as e:
        print(f"Prediction error during MobileNetV2 inference: {e}")
        return []

# ----------------------------------------------------------------------

def determine_directory(tags):
    """Intelligently matches tags to an existing or new category."""
    global EXISTING_CATEGORIES
    
    best_match_dir = "misc"
    max_matches = 0
    
    tags_lower = [tag.lower() for tag in tags]

    # Prioritize categories with the most matches to avoid general tags like 'blue'
    for directory, keywords in EXISTING_CATEGORIES.items():
        matches = sum(1 for tag in tags_lower if tag in keywords)
        
        # INCREASED WEIGHT: Give much higher weight to specific subject categories
        weight = 1.0
        if directory in ["pet_photos", "photos_of_people"]:
            # Score of 5.0 ensures that one strong specific tag beats several weak CV tags.
            weight = 5.0
        elif directory in ["city_and_architecture", "code_files", "technical_logs"]:
            weight = 2.0 # Still prioritize slightly over general media
            
        current_score = matches * weight
        
        if current_score > max_matches:
            max_matches = current_score
            best_match_dir = directory
    
    if max_matches > 0:
        return best_match_dir
    else:
        return "misc"


def analyze_file_content(file_stream, filename):
    """Analyzes content deeply based on file extension to generate specific tags."""
    tags = []
    ext = filename.split('.')[-1].lower()
    file_stream.seek(0)
    
    # Initialize variables outside try block
    img = None
    
    # IMAGE ANALYSIS
    if ext in ['jpg', 'jpeg', 'png', 'webp']:
        tags.extend(["image", "photo"])
        
        temp_dir = tempfile.gettempdir()
        temp_path = os.path.join(temp_dir, f"analyze_temp_{os.path.basename(filename)}")
        
        file_stream.seek(0)
        # 1. Write the file to temp path
        with open(temp_path, 'wb') as f:
            f.write(file_stream.read())
        
        try:
            # Pillow Analysis
            img = Image.open(temp_path)
            width, height = img.size
            if height / width > 1.2: tags.append("portrait")
            elif width / height > 1.2: tags.append("landscape")
            
            # EXIF Data Analysis (using 'with' statement for proper handle closing)
            with open(temp_path, 'rb') as f_exif:
                exif_data = exifread.process_file(f_exif)
            
            if 'GPS GPSLatitude' in exif_data: tags.extend(["gps", "geo_tagged_media"])
            if 'Image Model' in exif_data:
                tags.append(str(exif_data['Image Model']).lower().replace(' ', '_'))
            
            # CRITICAL FIX: Close the PIL image handle immediately
            img.close()
            img = None # Clear reference

            # OpenCV and Color Analysis
            cv_img = cv2.imread(temp_path)
            if cv_img is not None:
                width, height = cv_img.shape[1], cv_img.shape[0] # Re-fetch size based on cv2 load
                hsv = cv2.cvtColor(cv_img, cv2.COLOR_BGR2HSV)
                green_mask = cv2.inRange(hsv, (30, 50, 50), (90, 255, 255))
                if np.sum(green_mask) / (255 * width * height) > 0.1: tags.append("green_dominant")
                
                blue_mask = cv2.inRange(hsv, (90, 50, 50), (150, 255, 255))
                if np.sum(blue_mask) / (255 * width * height) > 0.1: tags.append("blue_dominant")
                
                blur_measure = cv2.Laplacian(cv_img, cv2.CV_64F).var()
                if blur_measure < 100: tags.append("blurry")
                
                # -------------------------------------------------------------------
                # ✅ ADDED: Call the new AI-driven content analysis function
                # -------------------------------------------------------------------
                content_tags = get_content_tags_from_image(temp_path)
                tags.extend(content_tags)
                # -------------------------------------------------------------------

        except Exception as e:
            tags.append("image_analysis_error")
            print(f"Analysis error: {e}") # Debugging aid

        finally:
            # CRITICAL FIX: Ensure PIL handle is closed if an error occurred before it was closed above
            if img:
                 img.close()
            if os.path.exists(temp_path):
                os.remove(temp_path) # Now this should succeed

    # CODE/TEXT ANALYSIS
    elif ext in ['py', 'js', 'html', 'css', 'java', 'c', 'cpp', 'md', 'log']:
        tags.extend(["document", "text_based", "code_file"])
        try:
            file_stream.seek(0)
            content = file_stream.read(2048).decode('utf-8', errors='ignore').lower()
            
            if 'def ' in content or 'import ' in content or 'class ' in content: tags.append("python")
            if 'function ' in content or 'const ' in content or 'let ' in content: tags.append("javascript")
            if 'public class' in content or 'static void' in content: tags.append("java")
            if '<html>' in content or '<body>' in content: tags.append("html")
            
            if ext == 'log' or 'error' in content or 'traceback' in content: tags.append("technical_logs")
            
        except Exception:
            tags.append("text_read_error")

    # VIDEO/AUDIO ANALYSIS (Simulated)
    elif ext in ['mp4', 'mov', 'webm']: tags.extend(["video_clips", "media"])
    elif ext in ['mp3', 'wav', 'ogg']: tags.extend(["audio_files", "media"])
        
    file_stream.seek(0)
    return tags

def process_media_file(file_storage_object, base_dir, metadata_comment, auto_compress=False, document_scan_style=None):
    """
    Handles file stream processing (CV, analysis) and final saving to S3/MinIO.
    """
    import logic_document_processor # Dynamic import to avoid initial circular dependency
    
    original_filename = secure_filename(file_storage_object.filename)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name, ext = os.path.splitext(original_filename)
    
    file_stream = file_storage_object.stream
    intelligence_action = ""
    is_image_processed = False
    
    filename = f"{name}_{timestamp}{ext}"
    final_file_stream = file_stream
    
    temp_paths_to_clean = []
    
    try:
        # 2. DOCUMENT SCANNER (CV Processing) - Only applies to image types
        if document_scan_style and ext.lower() in ['.jpg', '.jpeg', '.png', '.webp']:
            temp_local_path = os.path.join(tempfile.gettempdir(), f"cv_temp_{filename}")
            temp_paths_to_clean.append(temp_local_path)
            
            file_stream.seek(0)
            # Save to temporary local disk path for OpenCV processing
            file_storage_object.save(temp_local_path)
            
            processed_image_array = logic_document_processor.apply_document_scanner(
                temp_local_path, document_scan_style
            )
            
            cv2.imwrite(temp_local_path, processed_image_array)
            
            # Read the processed image back into a stream
            with open(temp_local_path, 'rb') as f:
                final_file_stream = io.BytesIO(f.read())
                
            intelligence_action += f"Document scan applied ({document_scan_style})."
            is_image_processed = True
            
        # 3. ANALYSIS + CATEGORIZATION
        # NOTE: If document_scan_style was used, analyze_file_content analyzes the final_file_stream (the processed image)
        tags = analyze_file_content(final_file_stream, filename)
        final_file_stream.seek(0)

        if is_image_processed:
            tags.extend(["document_scan", "cv_processed"])
            
        if metadata_comment:
            tags.extend(metadata_comment.lower().split())
            
        target_dir_name = determine_directory(tags)
        
        intelligence_action += f"Classified to **{target_dir_name}**."

        # 4. AUTO COMPRESSION
        final_file_name = filename
        if auto_compress:
            try:
                final_file_stream.seek(0)
                compressed_buffer = io.BytesIO()
                
                with gzip.open(compressed_buffer, 'wb') as f_out:
                    shutil.copyfileobj(final_file_stream, f_out)
                
                compressed_buffer.seek(0)
                final_file_stream = compressed_buffer
                
                final_file_name += ".gz"
                
                intelligence_action += " and **auto-compressed**."
            except Exception as e:
                intelligence_action += f" (Compression failed: {e})."
                final_file_stream.seek(0)

        # 5. S3/MINIO STORAGE 
        s3_key = os.path.join(target_dir_name, final_file_name).replace('\\', '/')
        
        final_file_stream.seek(0)
        
        # CRITICAL: Call the utility function to upload the final stream to S3/MinIO
        save_file_to_s3(final_file_stream, s3_key, is_stream=True)

        return {
            "status": "success",
            "type": "Media/File",
            "filename": final_file_name,
            "classification_tags": tags,
            "storage_location": s3_key, # The S3 object key is now the storage location
            "intelligence_action": intelligence_action
        }
        
    except Exception as e:
        # Catch and report S3/MinIO connection or processing errors
        intelligence_action += f" (Fatal Error: {str(e)})"
        return {
            "status": "error", 
            "message": f"Media processing or MinIO/S3 upload failed: {str(e)}",
            "intelligence_action": intelligence_action
        }
        
    finally:
        # CRITICAL: Cleanup any temporary files created on the local disk (temp_local_path)
        for temp_path in temp_paths_to_clean:
            if os.path.exists(temp_path):
                os.remove(temp_path)