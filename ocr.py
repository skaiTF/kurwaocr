import time
import re
import cv2
import mss
import numpy as np
import pytesseract
import pygetwindow as gw
from deep_translator import GoogleTranslator

# --- CONFIGURATION ---
# Path to your Tesseract.exe (CHANGE THIS if you installed it elsewhere)
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# Settings
TARGET_WINDOW_TITLE = "Podkroví"
CHECK_INTERVAL = 0.5  # How often to check for new messages (in seconds)
SIMILARITY_THRESHOLD = 0.98  # 1.0 is exact match, 0.98 allows for tiny video compression noise

# ROI (Region of Interest) Ratios
# We crop the window to only look at the chat area to save CPU.
# Adjust these 0.0-1.0 values if it's reading the sidebar or member list.
CROP_TOP = 0.70    # Only scan the bottom 30% of the window (newest messages)
CROP_BOTTOM = 0.15 # Exclude the very bottom input bar (approx 15%)
CROP_LEFT = 0.20   # Exclude server list (approx 20%)
CROP_RIGHT = 0.20  # Exclude member list (approx 20%)

def get_discord_window_rect():
    """Finds the Discord window and returns its coordinates."""
    try:
        windows = gw.getWindowsWithTitle(TARGET_WINDOW_TITLE)
        
        # Iterate to find the actual visible window (skips background processes)
        for win in windows:
            if win.visible and win.width > 10 and win.height > 10:
                return {
                    "top": win.top,
                    "left": win.left,
                    "width": win.width,
                    "height": win.height
                }
        return None
    except Exception as e:
        print(f"Window detection error: {e}")
        return None

def preprocess_image(img_np):
    """
    Standard OCR preprocessing:
    1. Grayscale
    2. Resize (Upscale) for better recognition
    3. Thresholding (Make text pure black/white)
    4. Inversion (Tesseract prefers black text on white bg)
    """
    gray = cv2.cvtColor(img_np, cv2.COLOR_BGR2GRAY)
    
    # Upscale the image 2x (Helps significantly with screen text)
    gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    
    # Simple binary thresholding for dark mode
    # Pixels lighter than 150 become white, others black
    _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
    
    # Invert to get Black Text on White Background
    thresh = cv2.bitwise_not(thresh)
    
    return thresh

def calculate_similarity(img1, img2):
    """Compares two images and returns a similarity score (0.0 to 1.0)."""
    res = cv2.matchTemplate(img1, img2, cv2.TM_CCOEFF_NORMED)
    return res[0][0]

def clean_ocr_output(text):
    """
    Cleans OCR output by removing common Discord chat timestamps, 
    usernames, and OCR noise artifacts.
    """
    lines = text.split('\n')
    cleaned_lines = []
    
    # Regex for the timestamp header: "Yesterday at HH:MM"
    # Matches "User Yesterday at 17:40" or just "Yesterday at 17:40"
    header_pattern = re.compile(r'(.*)(?i)(Yesterday|Today)\s+at\s+\d{1,2}:\d{2}')
    
    # Regex for standalone time: "HH:MM"
    time_pattern = re.compile(r'\b\d{1,2}:\d{2}\b')
    
    # Garbage patterns
    garbage_patterns = [
        r'1\s*@',
        r'1\s*©',
        r'\$',
        r'w\s*\*',
        r'^\W{1,2}$' # Lines that are just 1-2 symbols (likely noise)
    ]
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
            
        # Remove header pattern (User + Timestamp)
        line = header_pattern.sub('', line)
        
        # Remove standalone times
        line = time_pattern.sub('', line)
        
        # Remove garbage
        for g in garbage_patterns:
            line = re.sub(g, '', line)
            
        if line.strip():
            cleaned_lines.append(line.strip())
            
    return " ".join(cleaned_lines)

def main():
    print("--- Discord OCR Translator Started ---")
    print("Waiting for Discord window...")
    
    last_frame_processed = None
    sct = mss.mss()
    translator = GoogleTranslator(source='auto', target='en')

    while True:
        rect = get_discord_window_rect()
        
        if not rect:
            print(f"Window containing '{TARGET_WINDOW_TITLE}' not found. Checking visible windows...")
            try:
                visible_titles = [w.title for w in gw.getAllWindows() if w.visible and w.title]
                print(f"Visible windows: {visible_titles}")
            except Exception as e:
                print(f"Error listing windows: {e}")
            
            time.sleep(2) # Sleep longer if Discord isn't found
            continue

        # print(f"Window found: {rect}") # DEBUG: Confirm window detection

        # Define the specific scan area (ROI) inside the window
        # We calculate pixel values based on the ratios defined at the top
        scan_area = {
            "top": int(rect["top"] + (rect["height"] * CROP_TOP)),
            "left": int(rect["left"] + (rect["width"] * CROP_LEFT)),
            "width": int(rect["width"] * (1 - CROP_LEFT - CROP_RIGHT)),
            "height": int(rect["height"] * (1 - CROP_TOP - CROP_BOTTOM))
        }

        # Check for valid dimensions (prevents crash if window is minimized/tiny)
        if scan_area["width"] <= 0 or scan_area["height"] <= 0:
            time.sleep(1)
            continue

        # 1. CAPTURE
        try:
            sct_img = sct.grab(scan_area)
            frame = np.array(sct_img)
        except Exception as e:
            print(f"Screen capture failed: {e}")
            time.sleep(1)
            continue
        
        # Drop the alpha channel (transparency) to make processing faster
        frame = frame[:, :, :3]

        # 2. PRE-PROCESS
        processed_frame = preprocess_image(frame)

        # 3. MOTION DETECTION
        # Only run OCR if the image is significantly different from the last loop
        should_scan = False
        if last_frame_processed is not None:
            try:
                score = calculate_similarity(last_frame_processed, processed_frame)
                if score < SIMILARITY_THRESHOLD:
                    # print(f"Motion detected! (Similarity: {score:.2f})")
                    should_scan = True
            except:
                should_scan = True # Fallback if comparison fails
        else:
            should_scan = True # Always scan on first run

        # 4. OCR & TRANSLATE
        if should_scan:
            # print("Scanning frame for text...") # DEBUG
            try:
                # Tesseract Config:
                # --psm 6: Assume a single uniform block of text.
                # lang='ces': Use Czech language model (CRITICAL for accents like š, č, ř)
                # If this fails, you need to install the Czech data for Tesseract.
                text = pytesseract.image_to_string(processed_frame, config='--psm 6', lang='ces')
                
                # Clean up text: replace newlines with spaces and remove extra whitespace
                clean_text = " ".join(text.split())
                
                # print(f"Raw OCR output length: {len(clean_text)}") # DEBUG

                if len(clean_text) > 2: # Ignore noise/artifacts
                    print("-" * 40)
                    print(f"Original:   {clean_text}")
                    try:
                        translated = translator.translate(clean_text)
                        print(f"Translated: {translated}")
                    except Exception as e:
                        print(f"[Translation Error]: {e}")
                    print("-" * 40)
                
                last_frame_processed = processed_frame

            except pytesseract.TesseractError as e:
                if "tessdata" in str(e):
                    print("\n[ERROR] Czech language data not found!")
                    print("Please download 'ces.traineddata' and place it in your Tesseract 'tessdata' folder.")
                    print("Or remove 'lang=ces' from the code to use English only.\n")
                else:
                    print(f"OCR Error: {e}")
            except Exception as e:
                print(f"Error: {e}")

        time.sleep(CHECK_INTERVAL)

if __name__ == "__main__":
    main()