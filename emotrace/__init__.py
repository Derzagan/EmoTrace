"""EmoTrace — кто был в кадре и какие эмоции выражал, по видео."""
from .config import load_config
from .pipeline import EmoTrace
from .report import VideoReport

__version__ = "0.1.0"
__all__ = ["EmoTrace", "VideoReport", "load_config"]
