"""The five app pages, in sidebar order: (key, icon, title, class)."""
from .dashboard import DashboardPage
from .evaluation import EvaluationPage
from .exploration import ExplorationPage
from .predict import PredictPage
from .tuning import TuningPage

PAGES = (
    ("predict", "predict", "Position Prediction", PredictPage),
    ("dashboard", "dashboard", "Dashboard", DashboardPage),
    ("exploration", "explore", "Data Exploration", ExplorationPage),
    ("tuning", "tuning", "Hyperparameter Tuning", TuningPage),
    ("evaluation", "evaluation", "Model Evaluation", EvaluationPage),
)
