"""順序付き折れ線経路の弧長パラメータ表示と幾何学的演算。"""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Projection:
    """折れ線経路への最近点射影の結果を格納する。

    Attributes
    ----------
    s : float
        射影点の始点からの弧長 [m]。
    point : numpy.ndarray, shape (2,)
        射影点の座標 [x, y] [m]。
    distance : float
        入力点と射影点のユークリッド距離 [m]。
    segment_index : int
        射影先の線分番号（0 始まり）。
    fraction : float
        線分内の位置を表す無次元の比率。0 は始点、1 は終点。

    Notes
    -----
    frozen=True により属性の再代入は禁止されるが、point の配列要素は
    変更可能である。
    """
    s: float
    point: np.ndarray
    distance: float
    segment_index: int
    fraction: float

class ReferencePath:
    """順序付き点列から構成される折れ線経路を弧長で管理する。

    Parameters
    ----------
    points : array_like, shape (M, 2)
        経路の頂点座標 [x, y] [m]。M >= 2 とし、全要素は有限値、
        隣接頂点は相異なるものとする。

    Attributes
    ----------
    points : numpy.ndarray, shape (M, 2)
        頂点座標のコピー。
    arc_lengths : numpy.ndarray, shape (M,)
        各頂点の累積弧長 [m]。
    length : float
        経路の全長 [m]。

    Notes
    -----
    頂点間を線分で補間し、弧長 s を [0, length] に制限する。
    自己交差や始点と終点の一致は許容するが、周期的な弧長処理は行わない。
    頂点で方向が変化する場合、古典的な接線は存在しない。
    方向の取得には進行方向側の線分を使用し、終点では最終線分を使用する。
    経路追従の進捗や制御器の状態は保持しない。

    Examples
    --------
    >>> path = ReferencePath([[0, 0], [2, 0], [2, 3]])
    >>> path.length
    5.0
    >>> path.position(3.0)
    array([2., 1.])
    """
    def __init__(self, points):
        """頂点座標から線分長、累積弧長および単位方向ベクトルを計算する。

        Parameters
        ----------
        points : array_like, shape (M, 2)
            有限な頂点座標 [m]。M >= 2。入力はコピーして保持する。

        Raises
        ------
        ValueError
            形状が不正、座標が非有限、または累積弧長が有限かつ狭義単調増加
            にならない場合（隣接重複点や浮動小数点の表現限界を含む）。
        """
        p = np.array(points, dtype=float, copy=True)
        if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or not np.isfinite(p).all():
            raise ValueError('Expected finite (M, 2) points, M >= 2')
        d = np.diff(p, axis=0)
        lengths = np.hypot(d[:, 0], d[:, 1])
        s = np.r_[0., np.cumsum(lengths)]
        if not np.isfinite(s).all() or np.any(np.diff(s) <= 0):
            raise ValueError('Segments must have positive representable lengths')
        self._points, self._lengths, self._s = p, lengths, s
        self._tangent = d / lengths[:, None]

    @property
    def points(self):
        """経路の頂点座標を返す。

        Returns
        -------
        numpy.ndarray, shape (M, 2)
            頂点座標 [m] のコピー。変更しても内部の経路には影響しない。
        """
        return self._points.copy()

    @property
    def arc_lengths(self):
        """各頂点の始点からの累積弧長を返す。

        Returns
        -------
        numpy.ndarray, shape (M,)
            累積弧長 [m] のコピー。先頭は 0、末尾は length である。
        """
        return self._s.copy()

    @property
    def length(self):
        """経路を構成する全線分の長さの総和を返す。

        Returns
        -------
        float
            経路の全長 [m]。
        """
        return float(self._s[-1])

    def _locate(self, s):
        """弧長を検証し、対応する線分番号を特定する内部メソッド。

        Parameters
        ----------
        s : float or array_like, shape (...,)
            弧長 [m]。全要素が有限で [0, length] に属すること。

        Returns
        -------
        s : numpy.ndarray, shape (...,)
            float 型に変換した弧長。スカラー入力では 0 次元配列。
        i : numpy.integer or numpy.ndarray, shape (...,)
            各弧長に対応する 0 始まりの線分番号。

        Raises
        ------
        ValueError
            弧長が非有限または定義域外の場合。

        Notes
        -----
        二分探索を用いる。内部頂点では後続線分、終点では最終線分を選ぶ。
        """
        s = np.asarray(s, dtype=float)
        if not np.isfinite(s).all() or np.any((s < 0) | (s > self.length)):
            raise ValueError('s must belong to [0, length]')
        i = np.minimum(np.searchsorted(self._s, s, side='right') - 1, len(self._lengths)-1)
        return s, i

    def position(self, s):
        """指定した弧長に対応する経路上の座標を返す。

        Parameters
        ----------
        s : float or array_like, shape (...,)
            弧長 [m]。有限かつ [0, length] の範囲内。

        Returns
        -------
        numpy.ndarray, shape (..., 2)
            区分線形補間による座標 [x, y] [m]。
            スカラー入力では shape (2,)、shape (N,) の入力では (N, 2)。

        Raises
        ------
        ValueError
            弧長が非有限または定義域外の場合。

        Notes
        -----
        線分 i 上では p_i + (s - s_i) * t_i を計算する。
        t_i は線分 i の単位方向ベクトルである。
        """
        s, i = self._locate(s)
        return self._points[i] + (s-self._s[i])[..., None]*self._tangent[i]

    def tangent(self, s):
        """指定した弧長における線分の単位方向ベクトルを返す。

        Parameters
        ----------
        s : float or array_like, shape (...,)
            弧長 [m]。有限かつ [0, length] の範囲内。

        Returns
        -------
        numpy.ndarray, shape (..., 2)
            無次元の単位方向ベクトル [t_x, t_y]。スカラー入力では (2,)。

        Raises
        ------
        ValueError
            弧長が非有限または定義域外の場合。

        Notes
        -----
        線分内部では弧長パラメータ表示の微分に一致する。
        内部頂点では後続線分、終点では最終線分の方向を返す。
        方向が変化する頂点で微分が存在することを意味しない。
        """
        _, i = self._locate(s)
        return self._tangent[i].copy()

    def heading(self, s):
        """指定した弧長における経路の進行方向角を返す。

        Parameters
        ----------
        s : float or array_like, shape (...,)
            弧長 [m]。有限かつ [0, length] の範囲内。

        Returns
        -------
        numpy.floating or numpy.ndarray, shape (...,)
            atan2(t_y, t_x) による方向角 [rad]。値域は [-pi, pi]。
            スカラー入力ではスカラーを返す。

        Raises
        ------
        ValueError
            弧長が非有限または定義域外の場合。

        Notes
        -----
        x 軸正方向を 0、反時計回りを正とする。
        角度のアンラップは行わない。頂点での方向は tangent の規約に従う。
        """
        t = self.tangent(s)
        return np.arctan2(t[..., 1], t[..., 0])

    def pose(self, s):
        """指定した弧長に対応する位置と進行方向角を返す。

        Parameters
        ----------
        s : float or array_like, shape (...,)
            弧長 [m]。有限かつ [0, length] の範囲内。

        Returns
        -------
        numpy.ndarray, shape (..., 3)
            目標状態 [x, y, theta]。位置は [m]、角度は [rad]。
            スカラー入力では (3,)、shape (N,) の入力では (N, 3)。

        Raises
        ------
        ValueError
            弧長が非有限または定義域外の場合。

        Notes
        -----
        position と heading の結果を結合する。時刻や目標速度は含まない。
        """
        return np.concatenate([self.position(s), self.heading(s)[..., None]], axis=-1)

    def project(self, point, *, s_min=0., s_max=None):
        """指定点から弧長区間内の折れ線への最近点射影を求める。

        Parameters
        ----------
        point : array_like, shape (2,)
            射影元の有限な座標 [x, y] [m]。バッチ入力には対応しない。
        s_min : float, optional
            探索区間の下端 [m]。既定値は 0。
        s_max : float or None, optional
            探索区間の上端 [m]。None の場合は経路の全長。

        Returns
        -------
        Projection
            射影点の弧長、座標、距離、線分番号および線分内比率。

        Raises
        ------
        ValueError
            point の形状が不正または非有限の場合、あるいは
            0 <= s_min <= s_max <= length が成立しない場合。

        Notes
        -----
        閉区間 [s_min, s_max] 上で入力点とのユークリッド距離を最小化する。
        各線分への直交射影を探索区間との共通部分に制限し、距離を比較する。
        探索区間の両端が一致する場合も許容する。
        数値計算上の距離が同値の場合は最初の線分を選ぶ。
        自己交差経路では最近点の弧長が一意とは限らない。
        頂点で返される segment_index は tangent(s) が選ぶ線分と異なり得る。
        前回の射影結果は保持しない。

        Examples
        --------
        >>> path = ReferencePath([[0, 0], [2, 0], [2, 3]])
        >>> result = path.project([1, 0.2])
        >>> result.s
        1.0
        >>> result.distance
        0.2
        """
        q = np.asarray(point, dtype=float)
        if q.shape != (2,) or not np.isfinite(q).all():
            raise ValueError('Expected finite (2,) point')
        lo, hi = float(s_min), self.length if s_max is None else float(s_max)
        if not 0 <= lo <= hi <= self.length:
            raise ValueError('Expected 0 <= s_min <= s_max <= length')
        idx = np.flatnonzero((self._s[:-1] <= hi) & (self._s[1:] >= lo))
        start = self._s[idx]
        lower = np.maximum(0., lo-start)
        upper = np.minimum(self._lengths[idx], hi-start)
        offset = np.clip(np.sum((q-self._points[idx])*self._tangent[idx], axis=1), lower, upper)
        r = self._points[idx] + offset[:, None]*self._tangent[idx]
        dist = np.hypot(*(r-q).T)
        j = int(np.argmin(dist)); i = int(idx[j])
        return Projection(float(np.clip(start[j]+offset[j], lo, hi)), r[j].copy(), float(dist[j]), i, float(offset[j]/self._lengths[i]))

    def sample(self, spacing):
        """折れ線上の点を一定の弧長間隔でサンプリングする。

        始点から指定された弧長間隔 spacing ごとにサンプル点を生成する。
        終点も必ずサンプル点に含める。

        ただし、折れ線の全長が spacing の整数倍でない場合、
        最後のサンプル区間は spacing より短くなる（丸め誤差を除く）。

        Parameters
        ----------
        spacing : float
            サンプル点間の弧長間隔 [m]。有限かつ正の値でなければならない。

        Returns
        -------
        s : numpy.ndarray, shape (N,)
            各サンプル点の始点からの弧長 [m]。
        positions : numpy.ndarray, shape (N, 2)
            各サンプル点の2次元座標 [x, y] [m]。
            s の各要素に対応する折れ線上の位置を表す。

        Raises
        ------
        ValueError
            spacing が有限かつ正の値でない場合。

        Notes
        -----
        元の頂点がすべてサンプル点に含まれるとは限らない。
        サンプル点を直線で再接続すると元の折れ線と異なる場合がある。
        """
        if not np.isfinite(spacing) or spacing <= 0:
            raise ValueError('spacing must be positive and finite')
        s = np.arange(0., self.length, spacing)
        s = np.r_[s[s < self.length], self.length]
        return s, self.position(s)
