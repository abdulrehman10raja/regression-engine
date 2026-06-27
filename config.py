LEARNING_RATE = 0.01
ITERATIONS = 1000
NORMALIZE = True
TEST_SIZE = 0.2
RANDOM_SEED = 42
SAVE_PLOTS = True
LOG_INTERVAL = 100

DATASETS = {
    "synthetic": "datasets/synthetic/housing.csv",
    "real": "datasets/real/student_scores.csv",
}

OUTPUT_DIRS = {
    "models": "outputs/models",
    "plots": "outputs/plots",
    "predictions": "outputs/predictions",
}

LEARNING_RATES_TO_COMPARE = [0.001, 0.01, 0.1]
