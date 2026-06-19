"""Project paths and training defaults for the malaria diagnosis dataset."""

from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "malaria" / "cell_images"


PARASITIZED_PATH = DATASET_PATH / "Parasitized"
UNINFECTED_PATH = DATASET_PATH / "Uninfected"

MODEL_PATH = BASE_DIR / "malaria_resnet_model.keras"
PLOT_PATH = BASE_DIR / "training_plot.png"

# derive the training, validation, and testing directories
TRAIN_PATH = os.path.sep.join([str(BASE_DIR), "training"])
VAL_PATH = os.path.sep.join([str(BASE_DIR), "validation"])
TEST_PATH = os.path.sep.join([str(BASE_DIR), "testing"])




TRAIN_SPLIT = 0.8


VAL_SPLIT = 0.1



# IMAGE_DIMS = (64, 64, 3)
# NUM_CLASSES = 2
# TEST_SIZE = 0.25
# RANDOM_STATE = 42

# INIT_LR = 1e-3
# EPOCHS = 25
# BATCH_SIZE = 32

