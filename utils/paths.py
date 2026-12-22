import os

from config import config

GRAPHS_DIR = os.path.join(config.BASE_DIR, 'static', 'graphs')


def ensure_graphs_dir():
    os.makedirs(GRAPHS_DIR, exist_ok=True)
