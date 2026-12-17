import numpy as np

def dynamics(state, control):
    """
        unicycleモデルの連続時間ダイナミクスを計算する。
    
        角度を実数全体で扱い、角度の折り返し（ラップアラウンド）を
        行わない状態表現に基づいて、状態の時間微分を計算する。
    
        Parameters
        ----------
        state : array_like, shape (3,)
            状態ベクトル [x, y, theta]。
            x, y は位置、theta は向きを表す角度 [rad]。
    
        control : array_like, shape (2,)
            制御入力 [v, w]。
            v は並進速度、w は角速度 [rad/s]。
    
        Returns
        -------
        numpy.ndarray, shape (3,)
            状態の時間微分 [dx/dt, dy/dt, dtheta/dt]。
        """
    _, _, theta = state
    v, w = control
    return np.array([v*np.cos(theta), v*np.sin(theta), w])


def transition(state, control, h, method='exact'):
    """
        unicycleモデルの離散時間状態遷移を計算する。
    
        連続時間ダイナミクスを時間刻み h で離散化し、次時刻の状態を求める。
        離散化手法として、厳密離散化またはオイラー法を選択できる。
    
        角度は実数全体で扱い、角度の折り返し（ラップアラウンド）は行わない。
        また、状態と制御入力の先頭次元についてNumPyのブロードキャストに対応する。
    
        Parameters
        ----------
        state : array_like, shape (..., 3)
            現在の状態ベクトル [x, y, theta]。
            x, y は位置、theta は向きを表す角度 [rad]。
    
        control : array_like, shape (..., 2)
            制御入力 [v, w]。
            v は並進速度、w は角速度 [rad/s]。
            state と control の先頭次元はブロードキャスト可能である必要がある。
    
        h : float
            時間刻み [s]。有限かつ正の値でなければならない。
    
        method : {'exact', 'euler'}, optional
            離散化手法。
            'exact' の場合は厳密離散化を使用する（デフォルト）。
            'euler' の場合は前進オイラー法を使用する。
    
        Returns
        -------
        numpy.ndarray, shape (..., 3)
            次時刻の状態ベクトル [x_next, y_next, theta_next]。
            state と control のブロードキャスト後の形状に対応する。
    
        Raises
        ------
        ValueError
            state または control の最終次元がそれぞれ3または2でない場合、
            入力に有限でない値が含まれる場合、h が有限かつ正でない場合、
            または未対応の離散化手法が指定された場合。
        """
    x = np.asarray(state, dtype=float)
    u = np.asarray(control, dtype=float)
    if x.ndim == 0 or u.ndim == 0 or x.shape[-1] != 3 or u.shape[-1] != 2:
        raise ValueError('Expected (...,3) state and (...,2) control')
    if not np.isfinite(h) or h <= 0 or not np.all(np.isfinite(x)) or not np.all(np.isfinite(u)):
        raise ValueError('Expected finite state/control and positive finite h')
    theta = x[..., 2]
    v, w = u[..., 0], u[..., 1]
    d = h*w/2
    if method == 'exact':
        distance = h*v*np.sinc(d/np.pi)
        angle = theta+d
    elif method == 'euler':
        distance, angle = h*v, theta
    else:
        raise ValueError('method must be exact or euler')
    dx, dy, dt = np.broadcast_arrays(distance*np.cos(angle), distance*np.sin(angle), h*w)
    return x + np.stack([dx, dy, dt], axis=-1)


