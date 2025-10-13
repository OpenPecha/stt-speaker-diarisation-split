import os
import torch
import torchaudio
import librosa
import numpy as np
from pydub import AudioSegment
from tqdm import tqdm
import warnings
import re
import logging
import datetime
import csv

# Suppress warnings
warnings.filterwarnings('ignore')

# Configure logging
def setup_logging(output_dir):
    # Create logs directory if it doesn't exist
    logs_dir = os.path.join(output_dir, 'logs')
    os.makedirs(logs_dir, exist_ok=True)
    
    # Create a log file with timestamp
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(logs_dir, f"process_gr_segments_{timestamp}.log")
    
    # Configure logger
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()  # Also output to console
        ]
    )
    
    return log_file

# Global parameters for audio segmentation
upper_limit = 15  # Maximum segment duration in seconds
lower_limit = 2   # Minimum segment duration in seconds

# VAD Parameters
vad_threshold = 0.3      # Speech detection threshold (higher = more strict)
min_speech_duration_ms = 2000  # Minimum speech duration to keep
min_silence_duration_ms = 800  # Minimum silence duration to split
speech_pad_ms = 300           # Padding around speech detections

def load_vad_model():
    """
    Load the Silero VAD model from torch hub
    """
    # Check for GPU availability and use it if available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"Using device: {device}")
    torch.set_grad_enabled(False)
    
    # Load the model
    model, utils = torch.hub.load(
        repo_or_dir='snakers4/silero-vad',
        model='silero_vad',
        force_reload=True,
        onnx=False,  # Use PyTorch version
        verbose=False
    )
    
    model = model.to(device)
    
    # Unpacking utils
    (get_speech_timestamps, 
     save_audio, 
     read_audio, 
     VADIterator, 
     collect_chunks) = utils
    
    return model, get_speech_timestamps, save_audio, read_audio, device

def sec_to_millis(sec):
    """Convert seconds to milliseconds"""
    return sec * 1000

def millis_to_sec(millis):
    """Convert milliseconds to seconds"""
    return millis / 1000

def frame_to_sec(frame, sr):
    """Convert audio frames to seconds"""
    return frame / sr

def sec_to_frame(sec, sr):
    """Convert seconds to audio frames"""
    return int(sec * sr)

def extract_info_from_filename(filename):
    """
    Extract information from the filename format:
    STT_GR_0039_0001_331_to_5220.wav
    
    Where:
    - STT_GR_0039 is the original audio ID
    - 0001 is the segment ID
    - 331 is start time in milliseconds
    - 5220 is end time in milliseconds
    
    Returns:
    --------
    tuple
        (original_name, segment_id, start_ms, end_ms)
    """
    # Remove .wav extension
    base_name = os.path.splitext(filename)[0]
    
    # Parse the filename
    parts = base_name.split('_')
    
    # Find the position of "to" to identify the end time
    to_index = parts.index("to") if "to" in parts else -1
    
    if to_index > 0:
        # The segment ID is typically the 4th part (index 3) in STT_GR_0039_0001_331_to_5220
        segment_id = parts[3]
        
        # The original audio ID consists of the first three parts
        original_prefix = '_'.join(parts[:3])
        
        # Start time is right before "to"
        start_ms = int(parts[to_index-1])
        
        # End time is right after "to"
        end_ms = int(parts[to_index+1])
    else:
        # Fallback if format is different
        segment_id = parts[3] if len(parts) > 3 else ""
        original_prefix = '_'.join(parts[:3])
        start_ms = int(parts[-2]) if len(parts) > 1 else 0
        end_ms = int(parts[-1].replace('to_', '')) if len(parts) > 0 else 0
    
    return original_prefix, segment_id, start_ms, end_ms

def process_gr_segments(gr_folder, output_folder):
    """
    Process all GR speaker segments, further splitting those that exceed the upper limit
    
    Args:
        gr_folder (str): Path to the GR speaker folder
        output_folder (str): Path to save the processed segments
    """
    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    
    # Setup logging
    log_file = setup_logging(output_folder)
    logging.info(f"Starting processing of GR segments from {gr_folder} to {output_folder}")
    logging.info(f"Log file created at: {log_file}")
    
    # Create CSV file for durations
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_file_path = os.path.join(output_folder, f"audio_durations_{timestamp}.csv")
    
    # Write CSV header
    with open(csv_file_path, 'w', newline='') as csvfile:
        csvwriter = csv.writer(csvfile)
        csvwriter.writerow(['original_file', 'original_duration_sec', 'new_file', 'new_duration_sec'])
    
    logging.info(f"Duration tracking CSV created at: {csv_file_path}")
    
    # Get all wav files in the GR folder
    wav_files = [f for f in os.listdir(gr_folder) if f.endswith('.wav')]
    
    # Load Silero VAD model
    model, get_speech_timestamps, save_audio, read_audio, device = load_vad_model()
    
    logging.info(f"Found {len(wav_files)} audio segments in {gr_folder}")
    
    # Counter for newly split files
    new_segments_count = 0
    
    for wav_file in tqdm(wav_files, desc="Processing GR segments"):
        file_path = os.path.join(gr_folder, wav_file)
        
        # Get original file info
        original_prefix, segment_id, original_start_ms, original_end_ms = extract_info_from_filename(wav_file)
        
        # Load audio segment
        try:
            audio_segment = AudioSegment.from_file(file_path)
            duration_sec = len(audio_segment) / 1000  # Duration in seconds
        except Exception as e:
            logging.error(f"Error loading {file_path}: {e}")
            continue
            
        # If duration is within limits, just copy the file
        if duration_sec <= upper_limit:
            output_path = os.path.join(output_folder, wav_file)
            audio_segment.export(output_path, format="wav", parameters=["-ac", "1", "-ar", "16000"])
            logging.debug(f"Copied segment (within limits): {wav_file}")
            
            # Record in CSV - original and new durations are the same
            with open(csv_file_path, 'a', newline='') as csvfile:
                csvwriter = csv.writer(csvfile)
                csvwriter.writerow([wav_file, round(duration_sec, 2), wav_file, round(duration_sec, 2)])
                
            continue
            
        logging.info(f"Splitting segment {wav_file} ({duration_sec:.2f}s)")
        
        # Need to split this segment
        # Load audio for Silero VAD
        wav = read_audio(file_path, sampling_rate=16000)
        wav = wav.to(device)
        
        # Get speech timestamps using Silero VAD
        speech_timestamps = get_speech_timestamps(
            wav, 
            model, 
            threshold=vad_threshold,
            min_speech_duration_ms=min_speech_duration_ms,
            min_silence_duration_ms=min_silence_duration_ms,
            speech_pad_ms=speech_pad_ms,
            return_seconds=True
        )
        
        # If no speech detected or only one segment, fall back to blind chopping
        if len(speech_timestamps) <= 1:
            logging.info(f"  No VAD splits found, using blind chopping for {wav_file}")
            
            # Define chop length for blind chopping
            chop_length_sec = min(upper_limit, duration_sec / 2)
            if chop_length_sec * 2 > duration_sec and chop_length_sec > lower_limit * 2:
                # If we'd only get 2 segments and they'd be larger than twice the lower limit,
                # make the segments smaller
                chop_length_sec = duration_sec / 3
                
            # Create blind chops directly on the audio segment
            logging.info(f"Creating blind chops with segment length of {chop_length_sec:.2f}s")
            
            # Convert to frames for consistency with rest of code
            sampling_rate = 16000  # Standard rate for processing
            non_mute_splits = []
            for i in range(int(duration_sec / chop_length_sec) + 1):
                chop_start_sec = i * chop_length_sec
                chop_end_sec = min((i + 1) * chop_length_sec, duration_sec)
                
                # Only add if the segment is long enough
                if chop_end_sec - chop_start_sec >= lower_limit:
                    chop_start_frame = sec_to_frame(chop_start_sec, sampling_rate)
                    chop_end_frame = sec_to_frame(chop_end_sec, sampling_rate)
                    non_mute_splits.append([chop_start_frame, chop_end_frame])
            
            logging.info(f"Created {len(non_mute_splits)} blind chop segments")
            
            sub_counter = 0
            for split_start, split_end in non_mute_splits:
                # Convert frame positions to seconds and milliseconds
                rel_split_start_sec = frame_to_sec(split_start, sampling_rate)
                rel_split_end_sec = frame_to_sec(split_end, sampling_rate)
                
                # Calculate absolute positions in the original audio
                abs_start_ms = original_start_ms + int(sec_to_millis(rel_split_start_sec))
                abs_end_ms = original_start_ms + int(sec_to_millis(rel_split_end_sec))
                
                # Extract this segment
                segment_duration_sec = rel_split_end_sec - rel_split_start_sec
                
                # Skip very short segments
                if segment_duration_sec < lower_limit:
                    continue
                
                # If segment is still too long, chop it
                if segment_duration_sec > upper_limit:
                    # Determine chop length
                    chop_length_sec = segment_duration_sec / 2
                    while chop_length_sec > upper_limit:
                        chop_length_sec = chop_length_sec / 2
                    
                    # Chop the segment
                    for i in range(int(segment_duration_sec / chop_length_sec)):
                        chop_start_sec = rel_split_start_sec + (i * chop_length_sec)
                        chop_end_sec = min(rel_split_start_sec + ((i + 1) * chop_length_sec), rel_split_end_sec)
                        
                        # Calculate absolute positions for the chopped segment
                        abs_chop_start_ms = original_start_ms + int(sec_to_millis(chop_start_sec))
                        abs_chop_end_ms = original_start_ms + int(sec_to_millis(chop_end_sec))
                        
                        # Extract and save the chopped segment
                        chopped_segment = audio_segment[
                            int(sec_to_millis(chop_start_sec)) : int(sec_to_millis(chop_end_sec))
                        ]
                        
                        # Save with the same format but updated timestamps
                        new_segment_id = f"{segment_id}_{sub_counter:02d}"
                        output_filename = f"{original_prefix}_{new_segment_id}_{abs_chop_start_ms}_to_{abs_chop_end_ms}.wav"
                        output_path = os.path.join(output_folder, output_filename)
                        
                        chopped_segment.export(output_path, format="wav", parameters=["-ac", "1", "-ar", "16000"])
                        sub_counter += 1
                        new_segments_count += 1
                        logging.debug(f"Created segment: {output_filename}")
                        
                        # Record in CSV
                        new_duration = len(chopped_segment) / 1000
                        with open(csv_file_path, 'a', newline='') as csvfile:
                            csvwriter = csv.writer(csvfile)
                            csvwriter.writerow([wav_file, round(duration_sec, 2), output_filename, round(new_duration, 2)])
                else:
                    # Save this segment directly
                    split_segment = audio_segment[
                        int(sec_to_millis(rel_split_start_sec)) : int(sec_to_millis(rel_split_end_sec))
                    ]
                    
                    # Save with the same format but updated timestamps
                    new_segment_id = f"{segment_id}_{sub_counter:02d}"
                    output_filename = f"{original_prefix}_{new_segment_id}_{abs_start_ms}_to_{abs_end_ms}.wav"
                    output_path = os.path.join(output_folder, output_filename)
                    
                    split_segment.export(output_path, format="wav", parameters=["-ac", "1", "-ar", "16000"])
                    sub_counter += 1
                    new_segments_count += 1
                    logging.debug(f"Created segment: {output_filename}")
                    
                    # Record in CSV
                    new_duration = len(split_segment) / 1000
                    with open(csv_file_path, 'a', newline='') as csvfile:
                        csvwriter = csv.writer(csvfile)
                        csvwriter.writerow([wav_file, round(duration_sec, 2), output_filename, round(new_duration, 2)])
        else:
            # Use VAD-based segments
            sub_counter = 0
            for speech_segment in speech_timestamps:
                rel_start_sec = speech_segment['start']
                rel_end_sec = speech_segment['end']
                segment_duration = rel_end_sec - rel_start_sec
                
                # Skip very short segments
                if segment_duration < lower_limit:
                    continue
                
                # Calculate absolute positions in the original audio
                abs_start_ms = original_start_ms + int(sec_to_millis(rel_start_sec))
                abs_end_ms = original_start_ms + int(sec_to_millis(rel_end_sec))
                
                # If segment is still too long, use librosa or blind chopping
                if segment_duration > upper_limit:
                    # Extract this segment for further processing
                    long_segment = audio_segment[
                        int(sec_to_millis(rel_start_sec)) : int(sec_to_millis(rel_end_sec))
                    ]
                    
                    # Save as temporary file for librosa processing
                    temp_file = os.path.join(output_folder, "temp_segment.wav")
                    long_segment.export(temp_file, format="wav")
                    
                    # For segments that are too long, use blind chopping directly
                    temp_duration = len(long_segment) / 1000
                    logging.info(f"Using blind chopping for long VAD segment: {temp_duration:.2f}s")
                    
                    # Create blind chops for this segment
                    chop_length_sec = min(upper_limit, temp_duration / 2)
                    if chop_length_sec * 2 > temp_duration and chop_length_sec > lower_limit * 2:
                        # If we'd only get 2 segments and they'd be larger than twice the lower limit,
                        # make the segments smaller
                        chop_length_sec = temp_duration / 3
                        
                    # Create the blind chops list
                    temp_sr = 16000  # Standard rate
                    sub_splits = []
                    for i in range(int(temp_duration / chop_length_sec) + 1):
                        chop_start_sec = i * chop_length_sec
                        chop_end_sec = min((i + 1) * chop_length_sec, temp_duration)
                        
                        # Only add if the segment is long enough
                        if chop_end_sec - chop_start_sec >= lower_limit:
                            chop_start_frame = sec_to_frame(chop_start_sec, temp_sr)
                            chop_end_frame = sec_to_frame(chop_end_sec, temp_sr)
                            sub_splits.append([chop_start_frame, chop_end_frame])
                    
                    logging.info(f"Created {len(sub_splits)} blind chop sub-segments")
                    
                    # Use the blind chops
                    for sub_start, sub_end in sub_splits:
                        sub_start_sec = frame_to_sec(sub_start, temp_sr)
                        sub_end_sec = frame_to_sec(sub_end, temp_sr)
                        sub_duration = sub_end_sec - sub_start_sec
                        
                        if sub_duration < lower_limit:
                            continue
                        
                        # Calculate absolute position
                        abs_sub_start_ms = abs_start_ms + int(sec_to_millis(sub_start_sec))
                        abs_sub_end_ms = abs_start_ms + int(sec_to_millis(sub_end_sec))
                        
                        # Extract and save
                        sub_segment = long_segment[
                            int(sec_to_millis(sub_start_sec)) : int(sec_to_millis(sub_end_sec))
                        ]
                        
                        new_segment_id = f"{segment_id}_{sub_counter:02d}"
                        output_filename = f"{original_prefix}_{new_segment_id}_{abs_sub_start_ms}_to_{abs_sub_end_ms}.wav"
                        output_path = os.path.join(output_folder, output_filename)
                        
                        sub_segment.export(output_path, format="wav", parameters=["-ac", "1", "-ar", "16000"])
                        sub_counter += 1
                        new_segments_count += 1
                        logging.debug(f"Created segment: {output_filename}")
                        
                        # Record in CSV
                        new_duration = len(sub_segment) / 1000
                        with open(csv_file_path, 'a', newline='') as csvfile:
                            csvwriter = csv.writer(csvfile)
                            csvwriter.writerow([wav_file, round(duration_sec, 2), output_filename, round(new_duration, 2)])
                    
                    # Clean up temporary file
                    if os.path.exists(temp_file):
                        os.remove(temp_file)
                else:
                    # Segment is within limits, save directly
                    segment = audio_segment[
                        int(sec_to_millis(rel_start_sec)) : int(sec_to_millis(rel_end_sec))
                    ]
                    
                    new_segment_id = f"{segment_id}_{sub_counter:02d}"
                    output_filename = f"{original_prefix}_{new_segment_id}_{abs_start_ms}_to_{abs_end_ms}.wav"
                    output_path = os.path.join(output_folder, output_filename)
                    
                    segment.export(output_path, format="wav", parameters=["-ac", "1", "-ar", "16000"])
                    sub_counter += 1
                    new_segments_count += 1
                    logging.debug(f"Created segment: {output_filename}")
                    
                    # Record in CSV
                    new_duration = len(segment) / 1000
                    with open(csv_file_path, 'a', newline='') as csvfile:
                        csvwriter = csv.writer(csvfile)
                        csvwriter.writerow([wav_file, round(duration_sec, 2), output_filename, round(new_duration, 2)])
    
    logging.info(f"Processing complete. Created {new_segments_count} new segments.")
    logging.info(f"Duration information saved to: {csv_file_path}")

if __name__ == "__main__":
    input_dir = "./data/speaker_segments/GR"
    output_dir = "./data/speaker_segments/GR_processed"
    process_gr_segments(input_dir, output_dir)
    
    # Let the user know where to find the log file and CSV
    print(f"\nProcessing complete. Check the logs directory in {output_dir} for detailed logs.")
    print(f"Audio duration information saved to {output_dir}/audio_durations_*.csv")
    
   