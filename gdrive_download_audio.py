import os
from pathlib import Path
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload
import io
import pandas as pd
import requests

def read_spreadsheet(sheet_id):
    """
    Reads a Google Spreadsheet as a Pandas DataFrame.
    
    Args:
        sheet_id (str): The ID of the Google Spreadsheet.
    
    Returns:
        DataFrame: A Pandas DataFrame containing the spreadsheet data.
    """
    url = f"https://docs.google.com/spreadsheets/d/{sheet_id}/gviz/tq?tqx=out:csv"
    df = pd.read_csv(url)
    return df


def create_drive_service():
    """
    Creates a Google Drive service object for interacting with the Google Drive API.
    
    Returns:
        Resource: A Google Drive API service resource.
    """
    creds = None
    if os.path.exists("./credentials/credentials.json"):
        creds = Credentials.from_authorized_user_file("./credentials/token.json")
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                "./credentials/credentials.json", ["https://www.googleapis.com/auth/drive"]
            )
            creds = flow.run_local_server(port=0)
        with open("./credentials/token.json", "w") as token:
            token.write(creds.to_json())
    return build("drive", "v3", credentials=creds)


# Create the drive service
drive_service = create_drive_service()

def download_audio_gdrive(gd_url, file_name, output_folder):
    """
    Downloads an audio file from Google Drive to a local directory.
    
    Args:
        gd_url (str): The Google Drive URL or file ID.
        file_name (str): The desired name of the downloaded file.
        output_folder (str): Directory to save the downloaded file.
    """
    Path(output_folder).mkdir(parents=True, exist_ok=True)

    if Path(output_folder, file_name).exists():
        print(f"File {file_name} already exists.")
        return

    # Extract file ID from various Google Drive URL formats
    if "drive.google.com" in gd_url:
        if "/file/d/" in gd_url:
            # Format: https://drive.google.com/file/d/FILEID/view?usp=sharing
            file_id = gd_url.split("/file/d/")[1].split("/")[0]
        elif "open?id=" in gd_url:
            # Format: https://drive.google.com/open?id=FILEID&usp=drive_copy
            file_id = gd_url.split("open?id=")[1].split("&")[0]
        else:
            # Try to find id parameter in the URL
            import re
            match = re.search(r'[?&]id=([^&]+)', gd_url)
            if match:
                file_id = match.group(1)
            else:
                raise ValueError(f"Could not extract file ID from URL: {gd_url}")
    else:
        # Assume gd_url is already the file ID
        file_id = gd_url
        
    print(f"Extracted file ID: {file_id}")
    request = drive_service.files().get_media(fileId=file_id)
    fh = io.BytesIO()
    downloader = MediaIoBaseDownload(fh, request)
    
    done = False
    while not done:
        status, done = downloader.next_chunk()
        print(f"Download {int(status.progress() * 100)}%.")

    with open(f"{output_folder}/{file_name}", "wb") as f:
        f.write(fh.getbuffer())
        print(f"File {file_name} downloaded successfully.")


def download_audio_url(url, file_name, output_folder):
    """
    Downloads an audio file from a direct URL to a local directory.
    
    Args:
        url (str): The direct URL to download the file from.
        file_name (str): The desired name of the downloaded file.
        output_folder (str): Directory to save the downloaded file.
    """
    Path(output_folder).mkdir(parents=True, exist_ok=True)

    if Path(output_folder, file_name).exists():
        print(f"File {file_name} already exists.")
        return

    response = requests.get(url, stream=True)
    if response.status_code == 200:
        with open(f"{output_folder}/{file_name}", "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print(f"File {file_name} downloaded successfully.")
    else:
        print(f"Failed to download {file_name}. HTTP Status Code: {response.status_code}")


if __name__ == "__main__":
    df = pd.read_csv("/home/gangagyatso/Desktop/work/stt-speaker-diarisation-split/data/Garchen_Rinpoche_Catalog.csv")
    for index, row in df.iterrows():
        sr_no = row['Sr.no']
        id = row['ID']
        filename = row['Filename']
        gd_url = row['url']
        from_id = 138
        to_id = 139
        download_audio_dir = "/home/gangagyatso/Desktop/work/stt-speaker-diarisation-split/data/full_audios"

        if sr_no >= from_id and sr_no <= to_id:
            print(id, filename, gd_url)
            id = id + '.wav'
            if "drive.google.com" in gd_url:
                download_audio_gdrive(gd_url, id, download_audio_dir)
            else:
                download_audio_url(gd_url, id, download_audio_dir)