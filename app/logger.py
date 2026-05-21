import logging
import os
import sys

def setup_logger(name="StrokeGuard"):
    """
    Creates a centralized, structured logger outputting to both the console
    and an app.log file. Ensures consistent formatting and log levels across
    all modules in the application.
    """
    logger = logging.getLogger(name)
    
    # Only configure handlers if they haven't been added yet
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter(
            '%(asctime)s | %(levelname)-8s | %(module)-14s | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )

        # 1. Console handler
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(formatter)
        logger.addHandler(ch)

        # 2. File handler (at the project root)
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        log_file = os.path.join(project_root, 'app.log')
        fh = logging.FileHandler(log_file, encoding='utf-8')
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return logger

# Global singleton logger instance for the app to import
logger = setup_logger()
