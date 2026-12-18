
import sys
from pathlib import Path
from loguru import logger

# Create logs directory
Path("logs").mkdir(parents=True, exist_ok=True)

# Remove default logger
logger.remove()

# Console logging
logger.add(sys.stdout, level="INFO")

# File logging
logger.add("logs/application.log", level="DEBUG")
