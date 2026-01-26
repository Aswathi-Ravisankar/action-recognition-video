import torch
import torch.nn as nn
import torchvision.models.video as models

class R2Plus1DClassifier(nn.Module):
    def __init__(self, num_classes, pretrained=True):
        super(R2Plus1DClassifier, self).__init__()
        
        # Load pre-trained R(2+1)D model
        self.model = models.r2plus1d_18(pretrained=pretrained)
        
        # Replace the final fully connected layer
        # The original model's fc layer is at self.model.fc
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)
        
    def forward(self, x):
        # x shape: (Batch, Channels, Time, Height, Width)
        # Note: torchvision video models expect (B, C, T, H, W)
        return self.model(x)
