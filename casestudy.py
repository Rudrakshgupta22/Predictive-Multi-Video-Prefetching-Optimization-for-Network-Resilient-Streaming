import os
import sys
import requests

url = "https://zenodo.org/records/10439422/files/KuaiRand-1K.tar.gz"
output_filename = "KuaiRand-1K.tar.gz"

def download_with_resume(url, filename):
    # 1. Check how much of the file is already on your disk
    existing_file_size = 0
    if os.path.exists(filename):
        existing_file_size = os.path.getsize(filename)
    
    # 2. Tell the server to start sending data FROM the existing file size
    headers = {'Range': f'bytes={existing_file_size}-'}
    
    try:
        # stream=True keeps the connection open while we download in chunks
        response = requests.get(url, headers=headers, stream=True, timeout=10)
        
        # 416 means the file on disk is already exactly the size of the file on the server
        if response.status_code == 416:
            print("✅ File is already completely downloaded.")
            return

        # 206 Partial Content means the server accepted our resume request
        if response.status_code == 206:
            print(f"Resuming download from {existing_file_size / (1024 * 1024):.1f} MB...")
            mode = 'ab'  # Append binary (add to the end of the file)
            total_size = existing_file_size + int(response.headers.get('content-length', 0))
        else:
            print("Starting a fresh download...")
            mode = 'wb'  # Write binary (overwrite/start from scratch)
            total_size = int(response.headers.get('content-length', 0))
            existing_file_size = 0

        # 3. Stream the file in 8KB chunks and update the progress bar
        downloaded = existing_file_size
        with open(filename, mode) as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    
                    if total_size > 0:
                        percent = (downloaded * 100) / total_size
                        downloaded_mb = downloaded / (1024 * 1024)
                        total_mb = total_size / (1024 * 1024)
                        
                        sys.stdout.write(f"\rDownloading... {percent:.1f}% ({downloaded_mb:.1f} MB / {total_mb:.1f} MB)")
                        sys.stdout.flush()
                        
        print("\n✅ Success! File downloaded completely.")
        
    except requests.exceptions.RequestException as e:
        print(f"\n❌ Network error occurred: {e}")
        print("Run the script again to resume from where it stopped.")

# Run the function
if __name__ == "__main__":
    download_with_resume(url, output_filename)