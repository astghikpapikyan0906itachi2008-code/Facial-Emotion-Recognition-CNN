import os

# Data 
DATASET_PATH = "Data"
LABELS       = ["happy", "sad", "neutral"]
IMG_SIZE     = (64, 64)

# Split
TEST_SIZE    = 0.2
VAL_SIZE     = 0.5
RANDOM_STATE = 42

# Training 
BATCH_SIZE    = 32
EPOCHS        = 50
LEARNING_RATE = 1e-3

# Callbacks
EARLY_STOPPING_PATIENCE = 10
REDUCE_LR_PATIENCE      = 4
REDUCE_LR_FACTOR        = 0.5
MIN_LR                  = 1e-6

# Paths
WEIGHTS_PATH = os.path.join("models", "emotion_weights.weights.h5")
X_TEST_PATH  = "x_test.npy"
Y_TEST_PATH  = "y_test.npy"