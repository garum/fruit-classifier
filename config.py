import torch

# Dataset paths
TRAIN_PATH = "./data/train_apple_banana_ginger_orange"
TEST_PATH = "./data/test_apple_banana_ginger_orange"

# Training parameters
BATCH_SIZE = 32
NUM_EPOCHS = 10
LEARNING_RATE = 0.001

# Image parameters
IMAGE_SIZE = 224
NUM_CLASSES = 4

# Device
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Classes
CLASS_NAMES = ["apple", "banana", "orange", "ginger"]