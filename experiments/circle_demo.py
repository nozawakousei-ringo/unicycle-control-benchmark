import numpy as np
from pathlib import Path
from simulator import UnicycleSimulator
from reference_path import ReferencePath

if __name__ == '__main__':
    # Open-loop circle: a model/rendering smoke test, not a tracking controller.
    radius = 2.0
    a = np.linspace(0, 2*np.pi, 250)
    reference = np.column_stack([radius*np.sin(a), radius*(1-np.cos(a))]).tolist()
    sim = UnicycleSimulator(h=0.1)
    for _ in range(round(2*np.pi/0.5/sim.h)):
        sim.step([1., .5])
    path = ReferencePath(reference)
    output = Path(__file__).resolve().parents[1] / 'results' / 'trajectory.gif'
    output.parent.mkdir(exist_ok=True)
    sim.render(path, output, fps=10)
