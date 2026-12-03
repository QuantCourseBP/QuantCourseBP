import sys
import importlib.util
from pathlib import Path

hw_dir = Path(__file__).resolve().parent
root_dir = hw_dir.parents[2]
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import src

spec = importlib.util.spec_from_file_location('src.pricer', hw_dir / 'pricer.py')
hw9_pricer = importlib.util.module_from_spec(spec)
sys.modules['src.pricer'] = hw9_pricer
spec.loader.exec_module(hw9_pricer)
src.pricer = hw9_pricer
