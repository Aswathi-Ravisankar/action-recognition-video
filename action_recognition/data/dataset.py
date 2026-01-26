import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import random
import pandas as pd

class ActionRecognitionDataset(Dataset):
    def __init__(self, root_dir, annotation_file=None, transform=None, num_frames=16, frame_height=112, frame_width=112, auto_label=False, train=True):
        """
        Args:
            root_dir (string): Root directory where dataset is extracted.
            annotation_file (string, optional): Path to a CSV file (clip_name, clip_path, label). 
            transform (callable, optional): Optional transform to be applied on a sample.
            num_frames (int): Number of frames to sample from each video.
            frame_height (int): Height to resize frames to.
            frame_width (int): Width to resize frames to.
            auto_label (bool): If True, ignores annotation_file and scans directory structure.
            train (bool): If True, applies training augmentations.
        """
        self.root_dir = root_dir
        self.transform = transform
        self.num_frames = num_frames
        self.frame_height = frame_height
        self.frame_width = frame_width
        self.train = train
        
        self.samples = [] 
        self.classes = []
        self.class_to_idx = {}

        if auto_label:
            self._load_from_directory()
        elif annotation_file:
            self._load_from_csv(annotation_file)
        else:
            # Fallback or error, let's try directory if nothing provided
            self._load_from_directory()
            
    def _load_from_csv(self, annotation_file):
        df = pd.read_csv(annotation_file)
        # Expected cols: clip_name, clip_path, label
        # Example clip_path: /train/Swing/v_Swing_g05_c02.avi
        
        # Get unique classes
        self.classes = sorted(df['label'].unique().tolist())
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        
        for idx, row in df.iterrows():
            rel_path = row['clip_path']
            label_str = row['label']
            
            # Remove leading slash if present to join correctly
            if rel_path.startswith('/') or rel_path.startswith('\\'):
                rel_path = rel_path[1:]
                
            full_path = os.path.join(self.root_dir, rel_path)
            
            # Verify file exists (optional, could be slow)
            # if not os.path.exists(full_path):
            #    print(f"Warning: {full_path} not found")
            #    continue
                
            self.samples.append((full_path, self.class_to_idx[label_str]))

    def _load_from_directory(self):
        if not os.path.exists(self.root_dir):
            print(f"Warning: Root directory {self.root_dir} does not exist.")
            return

        self.classes = sorted([d for d in os.listdir(self.root_dir) if os.path.isdir(os.path.join(self.root_dir, d))])
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        
        for cls_name in self.classes:
            cls_dir = os.path.join(self.root_dir, cls_name)
            for vid_name in os.listdir(cls_dir):
                if vid_name.lower().endswith(('.avi', '.mp4', '.mov', '.mkv')):
                    self.samples.append((os.path.join(cls_dir, vid_name), self.class_to_idx[cls_name]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        video_path, label = self.samples[idx]
        frames = self._load_video(video_path)
        
        # frames shape: (T, H, W, C) -> (T, C, H, W) -> (C, T, H, W) for R(2+1)D
        frames = torch.FloatTensor(frames) 
        frames = frames.permute(0, 3, 1, 2) # (T, C, H, W)
        frames = frames.permute(1, 0, 2, 3) # (C, T, H, W)
        
        frames = frames / 255.0
        
        # Basic Data Augmentation
        if self.train:
            # Random Horizontal Flip
            if random.random() > 0.5:
                frames = torch.flip(frames, [-1]) 

            # Color Jitter approximation
            if random.random() > 0.5:
                brightness_factor = random.uniform(0.8, 1.2)
                frames = frames * brightness_factor
                frames = torch.clamp(frames, 0, 1)

        return frames, label

    def _load_video(self, video_path):
        cap = cv2.VideoCapture(video_path)
        frames = []
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if total_frames <= 0:
            return np.zeros((self.num_frames, self.frame_height, self.frame_width, 3), dtype=np.uint8)

        indices = np.linspace(0, total_frames - 1, self.num_frames).astype(int)
        
        for i in range(total_frames):
            ret, frame = cap.read()
            if not ret:
                break
            if i in indices:
                frame = cv2.resize(frame, (self.frame_width, self.frame_height))
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)
        
        cap.release()
        
        frames = np.array(frames)
        
        current_count = len(frames)
        if current_count < self.num_frames:
            if current_count == 0:
                 return np.zeros((self.num_frames, self.frame_height, self.frame_width, 3), dtype=np.uint8)
            padding = np.array([frames[-1]] * (self.num_frames - current_count))
            frames = np.concatenate((frames, padding), axis=0)
            
        frames = frames[:self.num_frames]
        return frames
