import ocrmypdf
import os

# Create folders
input_dir = "./raw_photos"
output_dir = "./searchable_pdfs"
os.makedirs(output_dir, exist_ok=True)

def process_iit_docs():
    for filename in os.listdir(input_dir):
        if filename.lower().endswith(".pdf"):
            print(f"🛠️  Processing: {filename}")
            
            in_path = os.path.join(input_dir, filename)
            out_path = os.path.join(output_dir, filename)
            
            try:
                ocrmypdf.ocr(
                    in_path, 
                    out_path,
                    # --- Image Correction ---
                    rotate_pages=True,      
                    rotate_pages_threshold=2.0, 
                    deskew=True,            
                    # clean=True,  <-- REMOVED THIS LINE
                    
                    # --- Language Support ---
                    language="eng",     
                    
                    # --- Processing ---
                    force_ocr=True,         
                    jobs=4,                 
                    progress_bar=True
                )
                print(f"✅ Success: {filename} is now searchable.")
            except Exception as e:
                print(f"❌ Error in {filename}: {e}")

if __name__ == "__main__":
    process_iit_docs()