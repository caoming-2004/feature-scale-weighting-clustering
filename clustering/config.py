"""Fixed protocol of the paper. No parameter search is performed."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REFERENCE = ROOT / "results" / "paper.csv"

# Dataset -> (samples, features, K). K is fixed before model fitting.
DATASETS = {
    "Flame": (240, 2, 2),
    "Iris": (150, 4, 3),
    "Seeds": (210, 7, 3),
    "Wine": (178, 13, 3),
    "WDBC": (569, 30, 2),
    "MNIST": (1200, 784, 10),
}
METHODS = ("Raw", "Log1p", "Rank", "PCA", "Corr")
SEEDS = (17, 43, 89)
STARTS = 6
MAX_ITER = 300
TOL = 1e-4
MIN_PTS = 5
QUANTILE = 0.50
