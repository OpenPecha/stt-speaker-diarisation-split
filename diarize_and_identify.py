import pandas as pd
import numpy as np
import torch
import torchaudio
import os
from pathlib import Path
from pyannote.audio import Model, Pipeline, Inference
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

class SpeakerDiarizationAndIdentification:
    def __init__(self, auth_token, voice_print_path, speaker_name, base_output_dir="/workspace/stt-speaker-diarisation-split/results"):
        """
        Initialize the speaker diarization and identification system
        
        Parameters:
        -----------
        auth_token : str
            Hugging Face authentication token
        voice_print_path : str
            Path to the voice print audio file
        base_output_dir : str
            Base directory for all outputs
        """
        self.auth_token = auth_token
        self.voice_print_path = voice_print_path
        self.speaker_name = speaker_name
        self.base_output_dir = base_output_dir      
        
        # Create base output directory if it doesn't exist
        os.makedirs(base_output_dir, exist_ok=True)
        
        # Device setup
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
    def load_models(self):
        """Load diarization pipeline and speaker embedding model"""
        print("Loading diarization pipeline...")
        self.diarization_pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=self.auth_token
        )
        self.diarization_pipeline.to(self.device)
        
        print("Loading speaker embedding model...")
        self.embedding_model = Model.from_pretrained("pyannote/wespeaker-voxceleb-resnet34-LM")
        self.inference = Inference(self.embedding_model, window="whole")
        
        # Get voice print embedding
        print(f"Getting embedding for voice print: {self.voice_print_path}")
        self.voice_print_embedding = self.inference(self.voice_print_path)
        self.voice_print_embedding = np.atleast_2d(self.voice_print_embedding)
    
    def extract_audio_segment(self, audio_file, start, end, output_file=None):
        """Extract a segment from an audio file"""
        waveform, sample_rate = torchaudio.load(audio_file)
        start_frame = int(start * sample_rate)
        end_frame = int(end * sample_rate)
        
        # Extract segment
        segment = waveform[:, start_frame:end_frame]
        
        # Save if output file is specified
        if output_file:
            os.makedirs(os.path.dirname(output_file), exist_ok=True)
            torchaudio.save(output_file, segment, sample_rate)
        
        return segment, sample_rate
    
    def select_segments(self, diarization_df, n_segments=3):
        """Select n segments for each speaker"""
        segments_by_speaker = {}
        
        # Group by speaker
        for speaker in diarization_df['speaker'].unique():
            speaker_segments = diarization_df[diarization_df['speaker'] == speaker].copy()
            
            # Sort by duration (end - start)
            speaker_segments['duration'] = speaker_segments['end'] - speaker_segments['start']
            speaker_segments = speaker_segments.sort_values(by='duration', ascending=False)
            
            # Select top N segments by duration (these are typically cleaner)
            selected_segments = speaker_segments.head(n_segments)
            segments_by_speaker[speaker] = selected_segments
        
        return segments_by_speaker
    
    def diarize_audio(self, audio_path):
        """
        Perform speaker diarization on an audio file
        
        Parameters:
        -----------
        audio_path : str
            Path to the input audio file
            
        Returns:
        --------
        pandas.DataFrame
            DataFrame with diarization results
        """
        print(f"Processing audio file: {audio_path}")
        
        # Load the audio file
        waveform, sample_rate = torchaudio.load(audio_path)
        
        # Run the pipeline
        print("Running diarization...")
        diarization = self.diarization_pipeline({"waveform": waveform, "sample_rate": sample_rate})
        
        # Convert diarization output to DataFrame
        print("Converting to DataFrame...")
        data = []
        
        # Each turn corresponds to a different speaker segment
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            # Extract start time, end time, and speaker label
            start_time = turn.start
            end_time = turn.end
            
            # Add this segment to our data
            data.append({
                "file": os.path.basename(audio_path),
                "start": start_time,
                "end": end_time,
                "speaker": speaker
            })
        
        # Create DataFrame
        df = pd.DataFrame(data)
        return df
    
    def identify_speaker(self, diarization_df, full_audio_path, output_dir, threshold=0.60):
        """
        Identify which speaker matches the voice print
        
        Parameters:
        -----------
        diarization_df : pandas.DataFrame
            DataFrame with diarization results
        full_audio_path : str
            Path to the full audio file
        output_dir : str
            Directory to save extracted segments and results
        threshold : float
            Threshold for speaker identification (default: 0.60)
            
        Returns:
        --------
        tuple
            (best_match, speaker_mapping)
        """
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Select segments for each speaker
        segments_by_speaker = self.select_segments(diarization_df)
        
        # Process each speaker
        speaker_distances = {}
        
        for speaker, segments in segments_by_speaker.items():
            print(f"Processing speaker {speaker}...")
            segment_distances = []
            
            for idx, row in segments.iterrows():
                start = row['start']
                end = row['end']
                
                # Extract segment
                segment_file = os.path.join(output_dir, f"{speaker}_segment_{idx}.wav")
                segment, sample_rate = self.extract_audio_segment(full_audio_path, start, end, segment_file)
                
                try:
                    # Get embedding
                    segment_embedding = self.inference(segment_file)
                    segment_embedding = np.atleast_2d(segment_embedding)
                    
                    # Calculate distance
                    distance = cdist(segment_embedding, self.voice_print_embedding, metric="cosine")[0,0]
                    segment_distances.append(distance)
                    print(f"  Segment {start:.2f}-{end:.2f}s: distance = {distance:.4f}")
                except Exception as e:
                    print(f"  Error processing segment {start:.2f}-{end:.2f}s: {e}")
            
            # Calculate average distance for this speaker
            if segment_distances:
                avg_distance = np.mean(segment_distances)
                speaker_distances[speaker] = avg_distance
                print(f"Average distance for {speaker}: {avg_distance:.4f}")
        
        # Find the speaker with minimum distance (most similar to voice print)
        if speaker_distances:
            best_match = min(speaker_distances, key=speaker_distances.get)
            min_distance = speaker_distances[best_match]
            print(f"\nBest match: {best_match} (distance: {min_distance:.4f})")
            
            # Check if the distance is below threshold  
            if min_distance <= threshold:
                print(f"Speaker {best_match} is most likely {self.speaker_name}")
                
                # Create a mapping
                speaker_mapping = {speaker: self.speaker_name if speaker == best_match else f"Other Speaker {i}" 
                                  for i, speaker in enumerate(speaker_distances.keys())}
            else:
                print(f"No matching speaker found. All distances above threshold ({threshold})")
                
                # Create a mapping without identifying anyone as Garchen Rinpoche
                speaker_mapping = {speaker: f"Speaker {i}" 
                                  for i, speaker in enumerate(speaker_distances.keys())}
            
            # Apply mapping to the original dataframe
            diarization_df['identified_speaker'] = diarization_df['speaker'].map(speaker_mapping)
            
            return best_match, speaker_mapping
        else:
            print("Could not determine the best match.")
            return None, {}
    
    def create_visualization(self, csv_file, output_file=None, figsize=(15, 8)):
        """
        Create a visual representation of speaker diarization
        
        Parameters:
        -----------
        csv_file : str
            Path to the CSV file with identified speakers
        output_file : str, optional
            Path to save the visualization image
        figsize : tuple, optional
            Figure size (default: (15, 8))
        """
        # Load the CSV data
        df = pd.read_csv(csv_file)
        
        # Get unique speakers and assign colors
        speakers = df['identified_speaker'].unique()
        colors = plt.cm.tab10(np.linspace(0, 1, len(speakers)))
        speaker_colors = {speaker: color for speaker, color in zip(speakers, colors)}
        
        # Create the figure
        plt.figure(figsize=figsize)
        
        # Draw a line for each speaker segment
        for idx, row in df.iterrows():
            start = row['start']
            end = row['end']
            speaker = row['identified_speaker']
            
            plt.hlines(y=speaker, xmin=start, xmax=end, 
                      colors=speaker_colors[speaker], linewidth=8)
        
        # Add legend
        legend_patches = [mpatches.Patch(color=speaker_colors[s], label=s) for s in speakers]
        plt.legend(handles=legend_patches, loc='upper right')
        
        # Set labels and title
        plt.xlabel('Time (seconds)')
        plt.ylabel('Speaker')
        plt.title('Speaker Diarization Timeline')
        
        # Set y-axis ticks to show speaker IDs
        plt.yticks(speakers)
        
        # Show grid for better readability
        plt.grid(axis='x', linestyle='--', alpha=0.7)
        
        # Get the total duration for setting x-axis limits
        max_time = df['end'].max()
        plt.xlim(0, max_time)
        
        # Add time markers every minute
        minute_markers = np.arange(0, max_time, 60)
        for minute in minute_markers:
            plt.axvline(x=minute, color='gray', linestyle='--', alpha=0.5)
            plt.text(minute, -0.5, f"{int(minute//60)}:{int(minute%60):02d}", 
                    horizontalalignment='center', verticalalignment='top')
        
        plt.tight_layout()
        
        # Save if output file is specified
        if output_file:
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            print(f"Visualization saved to {output_file}")
        
        plt.show()
    
    def process_audio(self, audio_path, threshold=0.60):
        """
        Process an audio file: diarize and identify speakers
        
        Parameters:
        -----------
        audio_path : str
            Path to the audio file
        threshold : float
            Threshold for speaker identification (default: 0.60)
            
        Returns:
        --------
        pandas.DataFrame
            DataFrame with diarization and identification results
        """
        # Get audio file name without extension for naming outputs
        audio_filename = Path(audio_path).stem
        
        # Create a single output directory for this audio file
        audio_output_dir = os.path.join(self.base_output_dir, audio_filename)
        os.makedirs(audio_output_dir, exist_ok=True)
        
        # Diarize audio
        diarization_df = self.diarize_audio(audio_path)
        
        # Save diarization results
        diarization_csv_path = os.path.join(audio_output_dir, f"{audio_filename}_diarization.csv")
        diarization_df.to_csv(diarization_csv_path, index=False)
        print(f"Diarization results saved to {diarization_csv_path}")
        
        # Create segments subdirectory for extracted audio segments
        segments_dir = os.path.join(audio_output_dir, "segments")
        os.makedirs(segments_dir, exist_ok=True)
        
        # Identify speakers
        best_match, speaker_mapping = self.identify_speaker(
            diarization_df, audio_path, segments_dir, threshold
        )
        
        # Save identified speakers results
        identified_csv_path = os.path.join(audio_output_dir, f"{audio_filename}_identified_speakers.csv")
        diarization_df.to_csv(identified_csv_path, index=False)
        print(f"Identified speakers saved to {identified_csv_path}")
        
        print("\nSpeaker mapping:")
        for anonymous_id, real_name in speaker_mapping.items():
            print(f"{anonymous_id} -> {real_name}")
        
        return diarization_df


if __name__ == "__main__":
    # Configuration
    auth_token = "hf_token"  # Your Hugging Face token
    voice_print = "/home/gangagyatso/Desktop/work/stt-speaker-diarisation-split/data/voice_print/STT_GR_0001_0010_93600_to_106200.wav"
    base_output_dir = "/home/gangagyatso/Desktop/work/stt-speaker-diarisation-split/results"
    speaker_name = "GR"
    # Initialize the system
    system = SpeakerDiarizationAndIdentification(auth_token, voice_print, speaker_name, base_output_dir)
    system.load_models()
    
    # Process audio file
    audio_path = "/home/gangagyatso/Desktop/work/stt-speaker-diarisation-split/data/full_audios/STT_GR_0001.wav"
    result_df = system.process_audio(audio_path, threshold=0.60)
    
    # Display summary
    print("\nProcessing complete!")
    print(f"Total segments: {len(result_df)}")
    print(f"Unique speakers: {result_df['speaker'].nunique()}")
    print(f"Identified as {speaker_name}: {(result_df['identified_speaker'] == speaker_name).sum()} segments")
    
    # Create and save visualization
    audio_filename = Path(audio_path).stem
    audio_output_dir = os.path.join(base_output_dir, audio_filename)
    identified_csv_path = os.path.join(audio_output_dir, f"{audio_filename}_identified_speakers.csv")
    vis_output_path = os.path.join(audio_output_dir, f"{audio_filename}_diarization_visualization.png")
    system.create_visualization(identified_csv_path, vis_output_path)
