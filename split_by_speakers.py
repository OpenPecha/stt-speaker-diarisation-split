import os
import pandas as pd
import numpy as np
from pydub import AudioSegment
from tqdm import tqdm
import warnings
import csv
import glob

def find_all_diarization_files(results_dir):
    """
    Find all speaker diarization CSV files in the results directory
    
    Parameters:
    -----------
    results_dir : str
        Path to the results directory
        
    Returns:
    --------
    list
        List of paths to diarization CSV filesa
    """
    csv_files = []
    
    # Find all subdirectories in the results directory
    subdirs = [d for d in glob.glob(os.path.join(results_dir, "*/"))]
    
    for subdir in subdirs:
        # Check for the identified_speakers.csv file
        basename = os.path.basename(os.path.normpath(subdir))
        csv_path = os.path.join(subdir, f"{basename}_identified_speakers.csv")
        
        if os.path.exists(csv_path):
            csv_files.append(csv_path)
    
    return csv_files
# Suppress warnings
warnings.filterwarnings('ignore')

def sec_to_millis(sec):
    """Convert seconds to milliseconds"""
    return sec * 1000

def millis_to_sec(millis):
    """Convert milliseconds to seconds"""
    return millis / 1000

def save_speaker_segment(segment, output_dir, filename, segment_id, start_ms, end_ms, speaker):
    """Save an audio segment to file with appropriate naming that includes speaker information"""
    # Create directory structure: output_dir/speaker_name/
    speaker_dir = os.path.join(output_dir, speaker)
    os.makedirs(speaker_dir, exist_ok=True)
    
    # Save segment with detailed filename
    output_path = os.path.join(speaker_dir, f"{filename}_{segment_id:04d}_{int(start_ms)}_to_{int(end_ms)}.wav")
    segment.export(
        output_path,
        format="wav",
        parameters=["-ac", "1", "-ar", "16000"],
    )
    return output_path

def split_by_speaker_diarization(csv_file, audio_dir, output_dir):
    """
    Split audio files according to speaker diarization information from CSV file.
    
    Args:
        csv_file (str): Path to CSV file with speaker diarization information
        audio_dir (str): Directory containing the audio files
        output_dir (str): Directory to output the split files
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Read the CSV file into a dataframe
    df = pd.read_csv(csv_file)
    
    # Group by filename to process each audio file separately
    grouped = df.groupby('file')
    
    for filename, segments in tqdm(grouped, desc="Processing audio files"):
        # Path to the audio file
        audio_path = os.path.join(audio_dir, filename)
        
        # Check if audio file exists
        if not os.path.exists(audio_path):
            print(f"Warning: Audio file {audio_path} not found. Skipping.")
            continue
            
        # Load the audio file
        try:
            audio = AudioSegment.from_file(audio_path)
            print(f"Processing {filename}")
        except Exception as e:
            print(f"Error loading {audio_path}: {e}")
            continue
        
        # Process each segment for this file
        segments_processed = 0
        
        # Sort segments by start time to ensure proper ordering
        file_segments = segments.sort_values('start')
        
        for idx, segment in file_segments.iterrows():
            start_time = float(segment['start'])
            end_time = float(segment['end'])
            speaker_id = segment['speaker']
            identified_speaker = segment['identified_speaker']
            
            # Calculate duration of the segment
            duration = end_time - start_time
            
            # Skip very short segments (less than 1 second)
            if duration < 1.0:
                continue
                
            # Extract the segment from the audio
            start_ms = sec_to_millis(start_time)
            end_ms = sec_to_millis(end_time)
            audio_segment = audio[start_ms:end_ms]
            
            # Save the segment
            output_path = save_speaker_segment(
                segment=audio_segment,
                output_dir=output_dir,
                filename=os.path.splitext(filename)[0],  # Remove file extension
                segment_id=segments_processed + 1,
                start_ms=start_ms,
                end_ms=end_ms,
                speaker=identified_speaker
            )
            
            segments_processed += 1
            
        print(f"Completed {filename}: {segments_processed} segments extracted")

def process_all_diarization_files(csv_dir, audio_dir, output_dir):
    """
    Process all speaker diarization CSV files in a directory
    
    Args:
        csv_dir (str): Directory containing speaker diarization CSV files
        audio_dir (str): Directory containing audio files
        output_dir (str): Directory to output the split files
    """
    csv_files = find_all_diarization_files(csv_dir)

    
    print(f"Found {len(csv_files)} CSV files to process")
    
    # Process each CSV file
    for csv_file in tqdm(csv_files, desc="Processing CSV files"):
        print(f"Processing {csv_file}")
        split_by_speaker_diarization(csv_file, audio_dir, output_dir)

if __name__ == "__main__":
    csv_dir = "./results"
    audio_dir = "./data/full_audios"
    output_dir = "./data/speaker_segments"
    process_all_diarization_files(csv_dir, audio_dir, output_dir)
