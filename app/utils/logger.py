import logging

import os


# ==========================================
# CREATE LOG DIRECTORY
# ==========================================

LOG_DIR = "logs"

os.makedirs(LOG_DIR, exist_ok=True)


# ==========================================
# LOGGER CONFIG
# ==========================================

logger = logging.getLogger(
    "enterprise_rag"
)

logger.setLevel(logging.INFO)


# Prevent duplicate logs
logger.propagate = False


# ==========================================
# FORMATTER
# ==========================================

formatter = logging.Formatter(
    fmt=(
        "%(asctime)s.%(msecs)03d | "
        "%(levelname)s | "
        "%(message)s"
    ),
    datefmt="%Y-%m-%d %H:%M:%S"
)


# ==========================================
# FILE HANDLER
# ==========================================

file_handler = logging.FileHandler(
    "logs/app.log"
)

file_handler.setFormatter(formatter)


# ==========================================
# CONSOLE HANDLER
# ==========================================

console_handler = logging.StreamHandler()

console_handler.setFormatter(formatter)


# ==========================================
# ADD HANDLERS
# ==========================================

if not logger.handlers:

    logger.addHandler(file_handler)

    logger.addHandler(console_handler)