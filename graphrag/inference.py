"""Run the graphrag pipeline through the shared FCP2 implementation."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline_inference import main

if __name__ == '__main__':
    main('graphrag')
