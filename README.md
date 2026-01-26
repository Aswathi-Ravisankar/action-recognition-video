# Action Recognition with PyTorch

A deep learning project to classify human actions in videos using a CNN+LSTM architecture.

## Structure

- `action_recognition/`: Package containing data loaders, models, and utils.
- `train.py`: Script to train the model.
- `inference.py`: Script to run inference on a video.
- `requirements.txt`: Python dependencies.
- `create_dummy_data.py`: Script to generate synthetic data for testing.

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Dataset

You can use the UCF101 dataset or any dataset with the following structure:
```
dataset_root/
    class_1/
        video_1.avi
        video_2.avi
        ...
    class_2/
        video_1.avi
        ...
```

To create a dummy dataset for testing:
```bash
python create_dummy_data.py
```

## Training

Train the model on your dataset:

```bash
python train.py --data_path dummy_dataset --epochs 5 --batch_size 2
```

## Inference

Run the model on a single video:

```bash
python inference.py --video_path dummy_dataset/walking/video_0.avi --model_path checkpoints/checkpoint_epoch_5.pth.tar
```

The output video `output.avi` will have the predicted action overlaid.
