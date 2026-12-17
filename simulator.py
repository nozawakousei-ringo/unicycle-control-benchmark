from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Polygon


from models.unicycle import transition
from reference_path import ReferencePath

class UnicycleSimulator:
    def __init__(self, initial_state=(0.,0.,0.), h=0.05, method='exact'):
        self._h = float(h)
        self._method = method
        self.reset(initial_state)

    @property
    def h(self): return self._h

    @property
    def method(self): return self._method

    @property
    def state(self): return self._states[-1].copy()

    @property
    def states(self): return np.array(self._states)

    @property
    def controls(self): return np.array(self._controls).reshape(-1,2)

    @property
    def times(self): return np.arange(len(self._states))*self.h

    @property
    def time(self): return len(self._controls)*self.h

    def reset(self, initial_state=None):
        x = np.asarray(initial_state if initial_state is not None else self._initial_state, dtype=float)
        if x.shape != (3,): raise ValueError('initial_state must have shape (3,)')
        transition(x, [0,0], self.h, self.method)
        self._initial_state = x.copy()
        self._states = [x.copy()]
        self._controls = []
        return self.state

    def step(self, control):
        u = np.asarray(control, dtype=float)
        if u.shape != (2,): raise ValueError('control must have shape (2,)')
        x = transition(self.state, u, self.h, self.method)
        if not np.all(np.isfinite(x)): raise ValueError('Nonfinite next state')
        self._states.append(x)
        self._controls.append(u.copy())
        return self.state

    def render(self, reference_path, filename='trajectory.gif', *, fps=20, robot_length=0.25):
        """Save a GIF; playback duration approximates simulation duration."""
        ref = reference_path.points if isinstance(reference_path, ReferencePath) else np.asarray(reference_path, dtype=float)
        if ref.ndim != 2 or ref.shape[1] != 2 or len(ref) == 0 or not np.all(np.isfinite(ref)):
            raise ValueError('reference_path must be a nonempty finite (N,2) array')
        if not np.isfinite(fps) or fps <= 0 or not np.isfinite(robot_length) or robot_length <= 0:
            raise ValueError('fps and robot_length must be positive and finite')
        states = self.states
        times = self.times
        frame_times = np.linspace(0, times[-1], max(1, int(np.ceil(times[-1]*fps))+1))
        # Interpolate by the same transition within each held-input interval.
        frames = []
        for t in frame_times:
            k = min(int(t/self.h), len(states)-1)
            dt = t-times[k]
            frames.append(transition(states[k], self._controls[k], dt, self.method) if k < len(states)-1 and dt > 1e-12 else states[k])
        frames = np.array(frames)
        fig, ax = plt.subplots(figsize=(6,6))
        ax.plot(ref[:,0], ref[:,1], '--', color='0.5', label='Reference path')
        trail, = ax.plot([], [], color='tab:blue', label='Robot trajectory')
        ax.plot(*states[0,:2], 'o', color='tab:green', label='Start')
        body = Polygon(np.zeros((3,2)), closed=True, color='tab:blue')
        ax.add_patch(body)
        label = ax.text(.02,.98,'', transform=ax.transAxes, va='top')
        points = np.vstack([ref, states[:,:2], frames[:,:2]])
        pad = max(robot_length, .08*np.ptp(points,axis=0).max(), .1)
        ax.set_xlim(points[:,0].min()-pad, points[:,0].max()+pad)
        ax.set_ylim(points[:,1].min()-pad, points[:,1].max()+pad)
        ax.set_aspect('equal'); ax.set_xlabel('x [m]'); ax.set_ylabel('y [m]')
        ax.grid(alpha=.25); ax.legend(loc='lower right')
        local = robot_length*np.array([[.65,0],[-.45,.35],[-.45,-.35]])
        def update(i):
            x,y,theta = frames[i]
            k = np.searchsorted(times, frame_times[i], side='right')
            path = np.vstack([states[:k,:2], frames[i,:2]])
            trail.set_data(path[:,0],path[:,1])
            c,s = np.cos(theta),np.sin(theta)
            body.set_xy(local @ np.array([[c,s],[-s,c]]) + [x,y])
            label.set_text(f't = {frame_times[i]:.2f} s')
            return trail,body,label
        try:
            animation = FuncAnimation(fig, update, frames=len(frames), interval=1000/fps, blit=True)
            animation.save(str(filename), writer=PillowWriter(fps=fps))
        finally:
            plt.close(fig)
        return Path(filename)


