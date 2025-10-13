import os
import glob
import pandas as pd
import logging
from pathlib import Path
from diarize_and_identify import SpeakerDiarizationAndIdentification

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s',
    handlers=[
        logging.FileHandler("/workspace/stt-speaker-diarisation-split/speaker_diarization.log"),
        logging.StreamHandler()
    ]
)

def process_all_audio_files(audio_folder, auth_token, voice_print_path, speaker_name, base_output_dir):
    """
    Process all audio files in a folder
    
    Parameters:
    -----------
    audio_folder : str
        Path to folder containing audio files
    auth_token : str
        Hugging Face authentication token
    voice_print_path : str
        Path to the voice print audio file
    speaker_name : str
        Name of the speaker to identify
    base_output_dir : str
        Base directory for outputs
    """
    # Initialize the system
    logging.info("Initializing speaker diarization and identification system...")
    system = SpeakerDiarizationAndIdentification(auth_token, voice_print_path, speaker_name, base_output_dir)
    system.load_models()
    
    # Find all audio files in the folder (supporting common audio formats)
    audio_files = []
    for ext in ['*.wav', '*.mp3', '*.flac', '*.m4a', '*.aac']:
        audio_files.extend(glob.glob(os.path.join(audio_folder, ext)))
    
    logging.info(f"Found {len(audio_files)} audio files to process")
    
    # Create a summary dataframe to store results for all files
    summary_data = []
    
    # Process each audio file
    for i, audio_path in enumerate(audio_files):
        filename = os.path.basename(audio_path)
        logging.info(f"Processing file {i+1}/{len(audio_files)}: {filename}")
        
        try:
            # Process the audio file
            result_df = system.process_audio(audio_path)
            
            # Get file-specific paths
            audio_filename = Path(audio_path).stem
            
            # Check for both possible directory structures 
            # (from the error it seems the file is still going to audio_filename_segments)
            standard_output_dir = os.path.join(base_output_dir, audio_filename)
            legacy_output_dir = os.path.join(base_output_dir, f"{audio_filename}_segments")
            
            # Find the correct paths
            standard_csv_path = os.path.join(standard_output_dir, f"{audio_filename}_identified_speakers.csv")
            legacy_csv_path = os.path.join(legacy_output_dir, f"{audio_filename}_identified_speakers.csv")
            
            # Determine which path exists
            if os.path.exists(standard_csv_path):
                csv_path = standard_csv_path
                vis_path = os.path.join(standard_output_dir, f"{audio_filename}_diarization_visualization.png")
                output_dir = standard_output_dir
            elif os.path.exists(legacy_csv_path):
                csv_path = legacy_csv_path
                vis_path = os.path.join(legacy_output_dir, f"{audio_filename}_diarization_visualization.png")
                output_dir = legacy_output_dir
            else:
                raise FileNotFoundError(f"Could not find identified speakers CSV for {audio_filename}. Checked:\n"
                                       f"- {standard_csv_path}\n"
                                       f"- {legacy_csv_path}")
            
            logging.info(f"Using CSV file: {csv_path}")
            
            # Create visualization
            system.create_visualization(csv_path, vis_path)
            
            # Calculate statistics
            total_segments = len(result_df)
            unique_speakers = result_df['speaker'].nunique()
            target_speaker_segments = (result_df['identified_speaker'] == speaker_name).sum()
            
            if len(result_df) > 0:
                total_duration = result_df['end'].max() - result_df['start'].min()
                target_speaker_duration = 0
                
                # Calculate duration of target speaker segments
                target_segments = result_df[result_df['identified_speaker'] == speaker_name]
                if len(target_segments) > 0:
                    target_speaker_duration = sum(target_segments['end'] - target_segments['start'])
                
                # Calculate percentage of audio with target speaker
                percentage = (target_speaker_duration / total_duration) * 100 if total_duration > 0 else 0
            else:
                total_duration = 0
                target_speaker_duration = 0
                percentage = 0
            
            # Log results
            logging.info(f"File: {filename}")
            logging.info(f"Total segments: {total_segments}")
            logging.info(f"Unique speakers: {unique_speakers}")
            logging.info(f"Segments identified as {speaker_name}: {target_speaker_segments}")
            logging.info(f"Total duration: {total_duration:.2f} seconds")
            logging.info(f"Duration of {speaker_name}: {target_speaker_duration:.2f} seconds ({percentage:.1f}%)")
            logging.info(f"Results saved to: {output_dir}/")
            logging.info("-" * 50)
            
            # Add to summary
            summary_data.append({
                'file': filename,
                'total_segments': total_segments,
                'unique_speakers': unique_speakers,
                f'{speaker_name}_segments': target_speaker_segments,
                'total_duration_sec': round(total_duration, 2),
                f'{speaker_name}_duration_sec': round(target_speaker_duration, 2),
                f'{speaker_name}_percentage': round(percentage, 1),
                'output_dir': output_dir
            })
            
        except Exception as e:
            logging.error(f"Error processing {filename}: {str(e)}")
            logging.exception("Detailed error:")
    
    # Create and save summary dataframe
    if summary_data:
        summary_df = pd.DataFrame(summary_data)
        summary_path = os.path.join(base_output_dir, "diarization_summary.csv")
        summary_df.to_csv(summary_path, index=False)
        logging.info(f"Summary saved to: {summary_path}")
        
        # Print overall stats
        total_audio_duration = summary_df['total_duration_sec'].sum()
        total_speaker_duration = summary_df[f'{speaker_name}_duration_sec'].sum()
        overall_percentage = (total_speaker_duration / total_audio_duration) * 100 if total_audio_duration > 0 else 0
        
        logging.info(f"OVERALL STATISTICS:")
        logging.info(f"Total files processed: {len(summary_df)}")
        logging.info(f"Total audio duration: {total_audio_duration:.2f} seconds ({total_audio_duration/60:.2f} minutes)")
        logging.info(f"Total {speaker_name} duration: {total_speaker_duration:.2f} seconds ({total_speaker_duration/60:.2f} minutes)")
        logging.info(f"Overall {speaker_name} percentage: {overall_percentage:.1f}%")
        
        return summary_df
    else:
        logging.warning("No files were successfully processed")
        return None

if __name__ == "__main__":
    # Configuration
    audio_folder = "/home/gangagyatso/Desktop/work/stt-speaker-diarisation-split/data/full_audios"
    auth_token = "hf_token"  # Your Hugging Face token
    voice_print = "/home/gangagyatso/Desktop/work/stt-speaker-diarisation-split/data/voice_print/STT_GR_0001_0010_93600_to_106200.wav"
    speaker_name = "GR"
    base_output_dir = "/home/gangagyatso/Desktop/work/stt-speaker-diarisation-split/results"
    
    # Process all audio files
    summary_df = process_all_audio_files(audio_folder, auth_token, voice_print, speaker_name, base_output_dir)
    
    if summary_df is not None:
        print("\nSummary:")
        print(summary_df[['file', 'total_segments', 'unique_speakers', f'{speaker_name}_percentage']])
