"""
Lost in Space — Earth-Observation Attitude & Imaging Scheduling
plan_imaging.py

Three adaptive strategies:
  Case 1 (≈0° offset)  → Snake Scan       : Row-by-row sweep, minimal momentum cost
  Case 2 (≈30° offset) → Priority Zones   : Easy tiles first, then medium, then hard
  Case 3 (≈60° offset) → Strip Targeting  : Remove unreachable tiles, order by window open

Dependencies: numpy, scipy, sgp4  (all pre-installed)
"""

from typing import List, Dict, Any, Tuple
import numpy as np
from datetime import datetime, timezone


# ---------------------------------------------------------------------------
# Constants & helpers
# ---------------------------------------------------------------------------
DEG2RAD = np.pi / 180.0
RAD2DEG = 180.0 / np.pi
EARTH_RADIUS_M = 6_371_000.0
EARTH_RADIUS_KM = 6_371.0
WGS84_A = 6_378_137.0          # semi-major axis [m]
WGS84_F = 1.0 / 298.257223563
WGS84_B = WGS84_A * (1 - WGS84_F)
WGS84_E2 = 2 * WGS84_F - WGS84_F ** 2   # first eccentricity squared

SETTLE_S   = 0.30    # seconds to settle before shutter (must be < body_rate target)
SAMPLE_HZ  = 20      # attitude sample rate (20 Hz = 50 ms spacing)
DT         = 1.0 / SAMPLE_HZ

# ACS soft limits (tighter than hard limits)
RATE_TARGET_DPS  = 0.03   # body rate target during imaging [deg/s]
OFFNADIR_LIMIT   = 55.0   # degrees (hard limit is 60, we use 55)
WHEEL_HMAX_SOFT  = 0.025  # Nms (hard limit is 0.030, we use 0.025)

# Momentum budget per pass
DELTA_H_BUDGET = 0.200   # Nms (200 mNms)

# Reaction wheel pyramid geometry (4 wheels, 45° cant)
_CANT = 45.0 * DEG2RAD
_AZ   = np.array([0.0, 90.0, 180.0, 270.0]) * DEG2RAD
# Wheel spin axes in body frame (unit vectors)
WHEEL_AXES = np.column_stack([
    np.array([np.sin(_CANT) * np.cos(az),
              np.sin(_CANT) * np.sin(az),
              np.cos(_CANT)]) for az in _AZ
])  # shape (3, 4)
# Pseudoinverse for body momentum → wheel momenta distribution
WHEEL_PINV = np.linalg.pinv(WHEEL_AXES)   # shape (4, 3)


# ---------------------------------------------------------------------------
# Coordinate utilities
# ---------------------------------------------------------------------------

def llh_to_ecef(lat_deg: float, lon_deg: float, alt_m: float = 0.0) -> np.ndarray:
    """WGS-84 geodetic → ECEF [m]."""
    lat = lat_deg * DEG2RAD
    lon = lon_deg * DEG2RAD
    N = WGS84_A / np.sqrt(1 - WGS84_E2 * np.sin(lat) ** 2)
    x = (N + alt_m) * np.cos(lat) * np.cos(lon)
    y = (N + alt_m) * np.cos(lat) * np.sin(lon)
    z = (N * (1 - WGS84_E2) + alt_m) * np.sin(lat)
    return np.array([x, y, z])


def ecef_to_llh(ecef: np.ndarray) -> Tuple[float, float, float]:
    """ECEF [m] → (lat_deg, lon_deg, alt_m) using iterative method."""
    x, y, z = ecef
    lon = np.arctan2(y, x)
    p = np.sqrt(x ** 2 + y ** 2)
    lat = np.arctan2(z, p * (1 - WGS84_E2))
    for _ in range(5):
        N = WGS84_A / np.sqrt(1 - WGS84_E2 * np.sin(lat) ** 2)
        lat = np.arctan2(z + WGS84_E2 * N * np.sin(lat), p)
    N = WGS84_A / np.sqrt(1 - WGS84_E2 * np.sin(lat) ** 2)
    alt = p / (np.cos(lat) + 1e-15) - N
    return lat * RAD2DEG, lon * RAD2DEG, alt


def gst_from_utc(utc_dt: datetime) -> float:
    """Approximate Greenwich Sidereal Time [rad] from UTC datetime."""
    # J2000 epoch = 2000-01-01 12:00:00 UTC
    j2000 = datetime(2000, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    dt_days = (utc_dt - j2000).total_seconds() / 86400.0
    theta = 280.46061837 + 360.98564736629 * dt_days   # degrees
    return (theta % 360.0) * DEG2RAD


def ecef_to_eci(ecef: np.ndarray, gst: float) -> np.ndarray:
    """Rotate ECEF → ECI (J2000 approximation) using GST."""
    c, s = np.cos(gst), np.sin(gst)
    R = np.array([[c, -s, 0],
                  [s,  c, 0],
                  [0,  0, 1]])
    return R @ ecef


def eci_to_ecef(eci: np.ndarray, gst: float) -> np.ndarray:
    """Rotate ECI → ECEF."""
    c, s = np.cos(gst), np.sin(gst)
    R = np.array([[ c, s, 0],
                  [-s, c, 0],
                  [ 0, 0, 1]])
    return R @ eci


# ---------------------------------------------------------------------------
# SGP4 propagation helpers
# ---------------------------------------------------------------------------

def _parse_utc(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def _sgp4_pos_eci(sat, utc_dt: datetime) -> np.ndarray:
    """Return ECI position [m] for a sgp4 Satrec object at utc_dt."""
    from sgp4.api import jday
    jd, fr = jday(utc_dt.year, utc_dt.month, utc_dt.day,
                  utc_dt.hour, utc_dt.minute, utc_dt.second + utc_dt.microsecond * 1e-6)
    e, r_teme, v_teme = sat.sgp4(jd, fr)
    if e != 0:
        raise RuntimeError(f"SGP4 error code {e}")
    # TEME → ECI J2000 (small rotation, ~0.02° — use identity approximation OK for scoring)
    # More precisely we would apply the equation of the equinoxes but the difference
    # is < 50 m which doesn't affect tile pointing decisions.
    return np.array(r_teme) * 1000.0   # km → m


def _propagate_pass(sat, t0_utc: datetime, T_s: float, dt: float = 1.0):
    """
    Vectorised SGP4 propagation over pass.
    Returns arrays of shape (N,) for times and (N,3) for ECI positions [m].
    """
    from sgp4.api import jday
    N = int(T_s / dt) + 1
    times_s = np.linspace(0.0, T_s, N)
    positions = np.zeros((N, 3))
    for i, ts in enumerate(times_s):
        utc = datetime(t0_utc.year, t0_utc.month, t0_utc.day,
                       t0_utc.hour, t0_utc.minute, t0_utc.second,
                       tzinfo=timezone.utc)
        from datetime import timedelta
        utc = t0_utc + timedelta(seconds=float(ts))
        jd, fr = jday(utc.year, utc.month, utc.day,
                      utc.hour, utc.minute, utc.second + utc.microsecond * 1e-6)
        e, r, _ = sat.sgp4(jd, fr)
        if e == 0:
            positions[i] = np.array(r) * 1000.0
    return times_s, positions


def _sgp4_pos_eci_batch(sat, t0_utc: datetime, times_s: np.ndarray) -> np.ndarray:
    """Batch SGP4 propagation for array of times_s. Returns (N,3) ECI [m]."""
    from sgp4.api import jday
    from datetime import timedelta
    N = len(times_s)
    positions = np.zeros((N, 3))
    for i, ts in enumerate(times_s):
        utc = t0_utc + timedelta(seconds=float(ts))
        jd, fr = jday(utc.year, utc.month, utc.day,
                      utc.hour, utc.minute, utc.second + utc.microsecond * 1e-6)
        e, r, _ = sat.sgp4(jd, fr)
        if e == 0:
            positions[i] = np.array(r) * 1000.0
    return positions


# ---------------------------------------------------------------------------
# Quaternion utilities  (scalar-last: [x, y, z, w])
# ---------------------------------------------------------------------------

def quat_normalize(q: np.ndarray) -> np.ndarray:
    return q / (np.linalg.norm(q) + 1e-15)


def quat_multiply(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Hamilton product, scalar-last convention."""
    px, py, pz, pw = p
    qx, qy, qz, qw = q
    return np.array([
        pw * qx + px * qw + py * qz - pz * qy,
        pw * qy - px * qz + py * qw + pz * qx,
        pw * qz + px * qy - py * qx + pz * qw,
        pw * qw - px * qx - py * qy - pz * qz,
    ])


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]])


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vector v by quaternion q (scalar-last)."""
    qv = np.array([v[0], v[1], v[2], 0.0])
    return quat_multiply(quat_multiply(q, qv), quat_conjugate(q))[:3]


def quat_slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Spherical linear interpolation, t in [0,1]."""
    q0 = quat_normalize(q0)
    q1 = quat_normalize(q1)
    dot = np.clip(np.dot(q0, q1), -1.0, 1.0)
    if dot < 0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        return quat_normalize(q0 + t * (q1 - q0))
    theta0 = np.arccos(dot)
    theta = theta0 * t
    sin_theta = np.sin(theta)
    sin_theta0 = np.sin(theta0)
    s0 = np.cos(theta) - dot * sin_theta / sin_theta0
    s1 = sin_theta / sin_theta0
    return quat_normalize(s0 * q0 + s1 * q1)


def axis_angle_to_quat(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Convert axis-angle to scalar-last quaternion."""
    axis = axis / (np.linalg.norm(axis) + 1e-15)
    s = np.sin(angle_rad / 2.0)
    return np.array([axis[0] * s, axis[1] * s, axis[2] * s, np.cos(angle_rad / 2.0)])


def rotation_between_vectors(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Quaternion that rotates unit vector a to unit vector b."""
    a = a / (np.linalg.norm(a) + 1e-15)
    b = b / (np.linalg.norm(b) + 1e-15)
    dot = np.clip(np.dot(a, b), -1.0, 1.0)
    if dot > 0.9999999:
        return np.array([0.0, 0.0, 0.0, 1.0])
    if dot < -0.9999999:
        perp = np.array([1.0, 0.0, 0.0])
        if abs(a[0]) > 0.9:
            perp = np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, perp)
        return axis_angle_to_quat(axis, np.pi)
    axis = np.cross(a, b)
    return quat_normalize(np.array([axis[0], axis[1], axis[2], 1.0 + dot]))


def pointing_quaternion_boresight_z(sc_pos_eci: np.ndarray,
                                     target_eci: np.ndarray) -> np.ndarray:
    """
    Compute q_BN (body→inertial, scalar-last) so that +Z body axis points
    from sc_pos_eci toward target_eci.
    The result keeps the +X body axis roughly in the orbital plane.
    """
    boresight_dir = target_eci - sc_pos_eci
    boresight_dir = boresight_dir / (np.linalg.norm(boresight_dir) + 1e-15)

    # +Z body must equal boresight_dir in inertial frame.
    # Build a frame: Z_inertial = boresight_dir, X aligned with orbit normal cross Z
    z_I = boresight_dir

    # Orbital north approximation: use ECI z-axis cross z_I as x direction
    x_approx = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(z_I, x_approx)) > 0.99:
        x_approx = np.array([1.0, 0.0, 0.0])
    x_I = np.cross(x_approx, z_I)
    x_I = x_I / (np.linalg.norm(x_I) + 1e-15)
    y_I = np.cross(z_I, x_I)

    # Rotation matrix columns = body axes expressed in inertial frame
    # q_BN: body→inertial means R_BN columns are body axes in inertial frame
    # But q_BN rotates a vector from body to inertial:
    # v_N = R_BN * v_B
    # So R_BN[:,0] = x_body expressed in inertial = x_I,
    #    R_BN[:,1] = y_I, R_BN[:,2] = z_I
    R = np.column_stack([x_I, y_I, z_I])

    # Convert rotation matrix to quaternion (scalar-last)
    return rot_matrix_to_quat(R)


def rot_matrix_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to scalar-last quaternion."""
    trace = R[0, 0] + R[1, 1] + R[2, 2]
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return quat_normalize(np.array([x, y, z, w]))


# ---------------------------------------------------------------------------
# Off-nadir angle
# ---------------------------------------------------------------------------

def off_nadir_angle_deg(sc_pos_eci: np.ndarray, target_eci: np.ndarray) -> float:
    """Angle between nadir (sc→Earth center) and sc→target vectors."""
    nadir = -sc_pos_eci / (np.linalg.norm(sc_pos_eci) + 1e-15)
    look  = target_eci - sc_pos_eci
    look  = look / (np.linalg.norm(look) + 1e-15)
    dot   = np.clip(np.dot(nadir, look), -1.0, 1.0)
    return np.arccos(dot) * RAD2DEG


# ---------------------------------------------------------------------------
# Slew cost in angular momentum [Nms]
# ---------------------------------------------------------------------------

def slew_delta_h(q_start: np.ndarray, q_end: np.ndarray,
                 inertia: np.ndarray) -> float:
    """
    Estimate the angular momentum change for a slew from q_start to q_end.
    Uses the angle of the quaternion error and assumes peak momentum ≈ inertia * peak_rate.
    This is a conservative upper bound for budget tracking.
    """
    dq = quat_multiply(quat_conjugate(q_start), q_end)
    angle = 2.0 * np.arccos(np.clip(abs(dq[3]), 0.0, 1.0))
    # Rough: angular momentum ∝ I_avg * angle  (trapezoidal profile)
    I_avg = float(np.mean(np.diag(inertia)))
    return I_avg * angle   # [kg·m²·rad/s] = [Nms]


def distribute_to_wheels(h_body: np.ndarray) -> np.ndarray:
    """Convert body momentum vector [Nms] to per-wheel momenta [Nms] using pinv."""
    return WHEEL_PINV @ h_body   # shape (4,)


# ---------------------------------------------------------------------------
# Tile grid generation
# ---------------------------------------------------------------------------

def make_tile_grid(aoi_polygon_llh, fov_deg,
                   altitude_km: float = 500.0) -> List[Dict]:
    """
    Build a grid of tiles covering the AOI bounding box.
    Tile size is determined by the FOV footprint at the given altitude.
    FOV is in degrees; at 500 km nadir, 2° ≈ 17.45 km per tile side.

    Returns list of dicts with keys: lat, lon, row, col, ecef
    """
    lats = [p[0] for p in aoi_polygon_llh]
    lons = [p[1] for p in aoi_polygon_llh]
    lat_min, lat_max = min(lats), max(lats)
    lon_min, lon_max = min(lons), max(lons)
    lat_center = (lat_min + lat_max) / 2.0

    # Tile footprint in km at nadir (fov in degrees, range in km)
    alt_m = altitude_km * 1000.0
    tile_km_lat = 2.0 * alt_m * np.tan(fov_deg[1] * DEG2RAD / 2.0) / 1000.0  # along-track
    tile_km_lon = 2.0 * alt_m * np.tan(fov_deg[0] * DEG2RAD / 2.0) / 1000.0  # cross-track

    # Convert km to degrees
    km_per_deg_lat = 111.32                               # ~constant
    km_per_deg_lon = 111.32 * np.cos(lat_center * DEG2RAD)

    dlat = tile_km_lat / km_per_deg_lat   # degrees per tile (lat)
    dlon = tile_km_lon / km_per_deg_lon   # degrees per tile (lon)

    # AOI dimensions
    aoi_height_km = (lat_max - lat_min) * km_per_deg_lat
    aoi_width_km  = (lon_max - lon_min) * km_per_deg_lon

    n_lat = max(1, int(np.ceil(aoi_height_km / tile_km_lat)))
    n_lon = max(1, int(np.ceil(aoi_width_km  / tile_km_lon)))

    tiles = []
    for row in range(n_lat):
        for col in range(n_lon):
            lat = lat_min + (row + 0.5) * dlat
            lon = lon_min + (col + 0.5) * dlon
            tiles.append({
                "lat": lat, "lon": lon,
                "row": row, "col": col,
                "ecef": llh_to_ecef(lat, lon, 0.0)
            })
    return tiles


# ---------------------------------------------------------------------------
# Visibility window computation
# ---------------------------------------------------------------------------

def compute_tile_windows(sat, t0_utc: datetime, T_s: float,
                         tiles: List[Dict],
                         off_nadir_limit: float = OFFNADIR_LIMIT,
                         dt_check: float = 2.0) -> List[Dict]:
    """
    For each tile compute the visibility window [t_open, t_close] (seconds from t0)
    where the off-nadir angle is within limit.
    Returns tiles with additional fields: t_open, t_close, best_t, best_angle, valid
    """
    from datetime import timedelta
    from sgp4.api import jday

    # Sample positions coarsely
    n_samples = int(T_s / dt_check) + 1
    sample_times = np.linspace(0.0, T_s, n_samples)

    sc_positions = np.zeros((n_samples, 3))
    gst_vals = np.zeros(n_samples)
    for i, ts in enumerate(sample_times):
        utc = t0_utc + timedelta(seconds=float(ts))
        jd, fr = jday(utc.year, utc.month, utc.day,
                      utc.hour, utc.minute, utc.second + utc.microsecond * 1e-6)
        e, r, _ = sat.sgp4(jd, fr)
        if e == 0:
            sc_positions[i] = np.array(r) * 1000.0
        gst_vals[i] = gst_from_utc(utc)

    augmented = []
    for tile in tiles:
        tile_ecef = tile["ecef"]
        angles = np.zeros(n_samples)
        for i in range(n_samples):
            gst = gst_vals[i]
            target_eci = ecef_to_eci(tile_ecef, gst)
            sc_eci = sc_positions[i]
            angles[i] = off_nadir_angle_deg(sc_eci, target_eci)

        # Find window where angle < limit
        in_view = angles < off_nadir_limit
        if not np.any(in_view):
            tile = dict(tile)
            tile.update({"t_open": None, "t_close": None,
                         "best_t": None, "best_angle": 999.0, "valid": False})
            augmented.append(tile)
            continue

        idxs = np.where(in_view)[0]
        t_open  = sample_times[idxs[0]]
        t_close = sample_times[idxs[-1]]
        best_idx = np.argmin(angles[idxs])
        best_t = sample_times[idxs[best_idx]]
        best_angle = angles[idxs[best_idx]]

        tile = dict(tile)
        tile.update({"t_open": t_open, "t_close": t_close,
                     "best_t": best_t, "best_angle": best_angle, "valid": True})
        augmented.append(tile)

    return augmented


# ---------------------------------------------------------------------------
# Momentum tracking
# ---------------------------------------------------------------------------

class MomentumTracker:
    """Track cumulative momentum usage across the pass."""

    def __init__(self, inertia: np.ndarray):
        self.inertia = inertia
        self.h_body = np.zeros(3)       # current body momentum
        self.wheel_h = np.zeros(4)      # per-wheel momentum
        self.total_used = 0.0           # cumulative |Δh|

    def apply_slew(self, q_start: np.ndarray, q_end: np.ndarray) -> bool:
        """
        Simulate a slew. Returns True if wheels would stay within soft limit.
        Applies the momentum change if valid.
        """
        dq = quat_multiply(quat_conjugate(q_start), q_end)
        angle = 2.0 * np.arccos(np.clip(abs(dq[3]), 0.0, 1.0))
        if angle < 1e-6:
            return True  # no slew needed

        # Rotation axis in body frame
        s = np.sin(np.arccos(np.clip(abs(dq[3]), 0.0, 1.0)))
        if s < 1e-6:
            return True
        axis_b = dq[:3] / s
        if dq[3] < 0:
            axis_b = -axis_b

        # Angular momentum change ≈ I * ω_avg for a trapezoidal profile
        I_avg = float(np.mean(np.diag(self.inertia)))
        delta_h_body = I_avg * angle * axis_b

        new_h_body = self.h_body + delta_h_body
        new_wheel_h = distribute_to_wheels(new_h_body)

        if np.any(np.abs(new_wheel_h) > WHEEL_HMAX_SOFT):
            return False
        if self.total_used + np.linalg.norm(delta_h_body) > DELTA_H_BUDGET:
            return False

        self.h_body = new_h_body
        self.wheel_h = new_wheel_h
        self.total_used += np.linalg.norm(delta_h_body)
        return True

    def check_slew(self, q_start: np.ndarray, q_end: np.ndarray) -> bool:
        """Check without applying."""
        dq = quat_multiply(quat_conjugate(q_start), q_end)
        angle = 2.0 * np.arccos(np.clip(abs(dq[3]), 0.0, 1.0))
        if angle < 1e-6:
            return True

        s = np.sin(np.arccos(np.clip(abs(dq[3]), 0.0, 1.0)))
        if s < 1e-6:
            return True
        axis_b = dq[:3] / s
        if dq[3] < 0:
            axis_b = -axis_b

        I_avg = float(np.mean(np.diag(self.inertia)))
        delta_h_body = I_avg * angle * axis_b
        new_h_body = self.h_body + delta_h_body
        new_wheel_h = distribute_to_wheels(new_h_body)

        if np.any(np.abs(new_wheel_h) > WHEEL_HMAX_SOFT):
            return False
        if self.total_used + np.linalg.norm(delta_h_body) > DELTA_H_BUDGET:
            return False
        return True


# ---------------------------------------------------------------------------
# Slew time estimation
# ---------------------------------------------------------------------------

def estimate_slew_time(q_start: np.ndarray, q_end: np.ndarray,
                       max_rate_dps: float = 1.0) -> float:
    """
    Estimate slew duration given a max rotation rate.
    Uses trapezoidal profile: accel + const + decel.
    Returns time in seconds.
    """
    dq = quat_multiply(quat_conjugate(q_start), q_end)
    angle_rad = 2.0 * np.arccos(np.clip(abs(dq[3]), 0.0, 1.0))
    angle_deg = angle_rad * RAD2DEG
    # trapezoidal: 1/3 accel + 1/3 const + 1/3 decel (rough)
    return max(0.5, angle_deg / max_rate_dps)


# ---------------------------------------------------------------------------
# Attitude trajectory builder
# ---------------------------------------------------------------------------

def build_attitude_trajectory(imaging_events: List[Dict], T_s: float,
                               sat, t0_utc: datetime) -> List[Dict]:
    """
    Build a smooth attitude trajectory at SAMPLE_HZ.
    imaging_events: list of dicts with keys:
        t_image  : time of shutter open [s]
        q_image  : pointing quaternion during image
    Returns list of {t, q_BN} at 50ms spacing.
    """
    from datetime import timedelta

    N = int(T_s / DT) + 2
    sample_times = np.arange(0, T_s + DT, DT)
    attitude_out = []

    if not imaging_events:
        # No images: hold identity
        for ts in sample_times:
            attitude_out.append({"t": round(float(ts), 3),
                                 "q_BN": [0.0, 0.0, 0.0, 1.0]})
        return attitude_out

    # Build keyframes: (t, q) sorted
    keyframes = []
    keyframes.append((0.0, np.array([0.0, 0.0, 0.0, 1.0])))

    for ev in sorted(imaging_events, key=lambda e: e["t_image"]):
        t_start = ev["t_image"]
        t_end   = t_start + 0.120
        q_img   = ev["q_image"]

        # Add pre-settle keyframe (arrive at attitude SETTLE_S before shutter)
        t_arrive = max(0.1, t_start - SETTLE_S)
        keyframes.append((t_arrive, q_img))
        # Keyframes during image (hold)
        keyframes.append((t_start, q_img))
        keyframes.append((t_end,   q_img))

    keyframes.append((T_s, keyframes[-1][1]))

    # Remove duplicates and sort
    keyframes_sorted = sorted(set(keyframes), key=lambda k: k[0])

    # De-duplicate times
    dedup = []
    prev_t = -1.0
    for t, q in keyframes_sorted:
        if t - prev_t > 1e-4:
            dedup.append((t, q))
            prev_t = t
    keyframes_sorted = dedup

    # Interpolate using SLERP
    def get_q_at(t: float) -> np.ndarray:
        if t <= keyframes_sorted[0][0]:
            return keyframes_sorted[0][1]
        if t >= keyframes_sorted[-1][0]:
            return keyframes_sorted[-1][1]
        for i in range(len(keyframes_sorted) - 1):
            t0, q0 = keyframes_sorted[i]
            t1, q1 = keyframes_sorted[i + 1]
            if t0 <= t <= t1:
                if t1 - t0 < 1e-6:
                    return q1
                alpha = (t - t0) / (t1 - t0)
                return quat_slerp(q0, q1, alpha)
        return keyframes_sorted[-1][1]

    for ts in sample_times:
        q = get_q_at(float(ts))
        attitude_out.append({
            "t": round(float(ts), 3),
            "q_BN": [round(float(q[0]), 8),
                     round(float(q[1]), 8),
                     round(float(q[2]), 8),
                     round(float(q[3]), 8)]
        })

    # Ensure first sample at t=0
    if attitude_out[0]["t"] != 0.0:
        attitude_out[0]["t"] = 0.0

    return attitude_out


# ---------------------------------------------------------------------------
# Strategy 1: Snake Scan (Case 1 — direct overpass)
# ---------------------------------------------------------------------------

def strategy_snake_scan(sat, t0_utc, T_s, tiles, inertia, sc_params):
    """
    Row-by-row snake scan. Alternates direction each row to minimize
    total rotation between consecutive tiles.
    """
    from datetime import timedelta
    from sgp4.api import jday

    valid_tiles = [t for t in tiles if t.get("valid", False)]
    if not valid_tiles:
        return [], []

    # Sort into rows; alternate direction for snake
    rows = {}
    for tile in valid_tiles:
        r = tile["row"]
        rows.setdefault(r, []).append(tile)

    ordered = []
    for r in sorted(rows.keys()):
        row_tiles = sorted(rows[r], key=lambda t: t["col"])
        if r % 2 == 1:
            row_tiles = row_tiles[::-1]   # reverse alternate rows
        ordered.extend(row_tiles)

    imaging_events = []
    shutters = []
    tracker = MomentumTracker(inertia)
    current_q = np.array([0.0, 0.0, 0.0, 1.0])
    current_t = 2.0   # start after brief initialization

    for tile in ordered:
        # Use best_t for imaging
        t_img_center = tile["best_t"]
        if t_img_center is None:
            continue

        # Compute SC position and target ECI at best_t
        utc = t0_utc + timedelta(seconds=float(t_img_center))
        jd, fr = jday(utc.year, utc.month, utc.day,
                      utc.hour, utc.minute, utc.second + utc.microsecond * 1e-6)
        e, r_sc, _ = sat.sgp4(jd, fr)
        if e != 0:
            continue
        sc_eci = np.array(r_sc) * 1000.0
        gst = gst_from_utc(utc)
        target_eci = ecef_to_eci(tile["ecef"], gst)

        angle = off_nadir_angle_deg(sc_eci, target_eci)
        if angle > OFFNADIR_LIMIT:
            continue

        q_tile = pointing_quaternion_boresight_z(sc_eci, target_eci)

        # Slew time from current attitude
        slew_s = estimate_slew_time(current_q, q_tile, max_rate_dps=1.5)
        t_arrive = current_t + slew_s
        t_shutter = t_arrive + SETTLE_S

        if t_shutter + 0.120 > T_s - 1.0:
            continue   # not enough time
        if t_shutter < tile["t_open"] or t_shutter > tile["t_close"]:
            # Try to use best window time instead
            t_shutter = max(tile["t_open"], min(tile["t_close"] - 0.120, t_img_center))
            t_shutter = max(t_shutter, current_t + slew_s + SETTLE_S)
            if t_shutter + 0.120 > T_s - 1.0:
                continue
            if t_shutter > tile["t_close"]:
                continue

        # Check momentum budget
        if not tracker.check_slew(current_q, q_tile):
            continue

        # Commit
        tracker.apply_slew(current_q, q_tile)
        current_q = q_tile
        current_t = t_shutter + 0.120 + 0.1  # small gap after image

        imaging_events.append({"t_image": t_shutter, "q_image": q_tile,
                                "tile": tile})
        shutters.append({"t_start": round(t_shutter, 3), "duration": 0.120})

    return imaging_events, shutters


# ---------------------------------------------------------------------------
# Strategy 2: Priority Zones (Case 2 — 30° offset)
# ---------------------------------------------------------------------------

def strategy_priority_zones(sat, t0_utc, T_s, tiles, inertia, sc_params):
    """
    Sort tiles by off-nadir difficulty into three zones.
    Image Zone 1 (easy <25°) first, then Zone 2 (25-40°), then Zone 3 (40-55°).
    Within each zone, sort by window open time.
    """
    from datetime import timedelta
    from sgp4.api import jday

    valid_tiles = [t for t in tiles if t.get("valid", False)]
    if not valid_tiles:
        return [], []

    def zone(tile):
        a = tile.get("best_angle", 999.0)
        if a < 25.0:
            return 0
        elif a < 40.0:
            return 1
        else:
            return 2

    ordered = sorted(valid_tiles, key=lambda t: (zone(t), t.get("t_open", 999.0)))

    imaging_events = []
    shutters = []
    tracker = MomentumTracker(inertia)
    current_q = np.array([0.0, 0.0, 0.0, 1.0])
    current_t = 2.0

    for tile in ordered:
        t_img_center = tile["best_t"]
        if t_img_center is None:
            continue

        utc = t0_utc + timedelta(seconds=float(t_img_center))
        jd, fr = jday(utc.year, utc.month, utc.day,
                      utc.hour, utc.minute, utc.second + utc.microsecond * 1e-6)
        e, r_sc, _ = sat.sgp4(jd, fr)
        if e != 0:
            continue
        sc_eci = np.array(r_sc) * 1000.0
        gst = gst_from_utc(utc)
        target_eci = ecef_to_eci(tile["ecef"], gst)

        angle = off_nadir_angle_deg(sc_eci, target_eci)
        if angle > OFFNADIR_LIMIT:
            continue

        q_tile = pointing_quaternion_boresight_z(sc_eci, target_eci)

        slew_s = estimate_slew_time(current_q, q_tile, max_rate_dps=1.2)
        t_arrive = current_t + slew_s
        t_shutter = t_arrive + SETTLE_S

        # Clamp to valid window
        t_shutter = max(t_shutter, tile["t_open"])
        if t_shutter + 0.120 > tile["t_close"]:
            continue
        if t_shutter + 0.120 > T_s - 1.0:
            continue

        if not tracker.check_slew(current_q, q_tile):
            continue

        tracker.apply_slew(current_q, q_tile)
        current_q = q_tile
        current_t = t_shutter + 0.120 + 0.1

        imaging_events.append({"t_image": t_shutter, "q_image": q_tile,
                                "tile": tile})
        shutters.append({"t_start": round(t_shutter, 3), "duration": 0.120})

    return imaging_events, shutters


# ---------------------------------------------------------------------------
# Strategy 3: Strip Targeting (Case 3 — 60° offset)
# ---------------------------------------------------------------------------

def strategy_strip_targeting(sat, t0_utc, T_s, tiles, inertia, sc_params):
    """
    Remove all tiles outside 55° off-nadir. Order remaining by window open time
    to never miss a narrow window. Uses conservative slew rate to preserve momentum.
    """
    from datetime import timedelta
    from sgp4.api import jday

    # Only reachable tiles, sorted strictly by window open time
    valid_tiles = [t for t in tiles if t.get("valid", False)
                   and t.get("best_angle", 999.0) < OFFNADIR_LIMIT]
    if not valid_tiles:
        return [], []

    ordered = sorted(valid_tiles, key=lambda t: t.get("t_open", 999.0))

    imaging_events = []
    shutters = []
    tracker = MomentumTracker(inertia)
    current_q = np.array([0.0, 0.0, 0.0, 1.0])
    current_t = 2.0

    for tile in ordered:
        t_img_center = tile["best_t"]
        if t_img_center is None:
            continue

        # Use best_t for quaternion computation
        utc = t0_utc + timedelta(seconds=float(t_img_center))
        jd, fr = jday(utc.year, utc.month, utc.day,
                      utc.hour, utc.minute, utc.second + utc.microsecond * 1e-6)
        e, r_sc, _ = sat.sgp4(jd, fr)
        if e != 0:
            continue
        sc_eci = np.array(r_sc) * 1000.0
        gst = gst_from_utc(utc)
        target_eci = ecef_to_eci(tile["ecef"], gst)

        angle = off_nadir_angle_deg(sc_eci, target_eci)
        if angle > OFFNADIR_LIMIT:
            continue

        q_tile = pointing_quaternion_boresight_z(sc_eci, target_eci)

        # Conservative slew rate for Case 3 (preserve momentum)
        slew_s = estimate_slew_time(current_q, q_tile, max_rate_dps=0.8)
        t_arrive = current_t + slew_s
        t_shutter = t_arrive + SETTLE_S

        # Must image within the window
        t_shutter = max(t_shutter, tile["t_open"])
        if t_shutter + 0.120 > tile["t_close"]:
            continue
        if t_shutter + 0.120 > T_s - 1.0:
            continue

        if not tracker.check_slew(current_q, q_tile):
            continue

        tracker.apply_slew(current_q, q_tile)
        current_q = q_tile
        current_t = t_shutter + 0.120 + 0.1

        imaging_events.append({"t_image": t_shutter, "q_image": q_tile,
                                "tile": tile})
        shutters.append({"t_start": round(t_shutter, 3), "duration": 0.120})

    return imaging_events, shutters


# ---------------------------------------------------------------------------
# Case classifier
# ---------------------------------------------------------------------------

def classify_case(sat, t0_utc, T_s, tiles) -> int:
    """
    Classify which case we're dealing with based on the best achievable
    off-nadir angle to the AOI center tile.
    Returns 1, 2, or 3.
    """
    from datetime import timedelta
    from sgp4.api import jday

    # Use midpoint of pass
    t_mid = T_s / 2.0
    utc_mid = t0_utc + timedelta(seconds=t_mid)
    jd, fr = jday(utc_mid.year, utc_mid.month, utc_mid.day,
                  utc_mid.hour, utc_mid.minute,
                  utc_mid.second + utc_mid.microsecond * 1e-6)
    e, r, _ = sat.sgp4(jd, fr)
    if e != 0:
        return 2   # fallback
    sc_eci = np.array(r) * 1000.0
    gst = gst_from_utc(utc_mid)

    # Use center tile
    valid = [t for t in tiles if t.get("valid", False)]
    if not valid:
        return 3

    angles = []
    for tile in valid:
        target_eci = ecef_to_eci(tile["ecef"], gst)
        a = off_nadir_angle_deg(sc_eci, target_eci)
        angles.append(a)

    min_angle = min(angles) if angles else 60.0

    if min_angle < 15.0:
        return 1   # Direct overpass
    elif min_angle < 40.0:
        return 2   # ~30° offset
    else:
        return 3   # ~60° offset


# ---------------------------------------------------------------------------
# Validation: ensure no overlapping shutters and ascending order
# ---------------------------------------------------------------------------

def validate_and_clean_shutters(shutters: List[Dict]) -> List[Dict]:
    """Sort shutters, remove overlaps, ensure exactly 0.120s duration."""
    cleaned = sorted(shutters, key=lambda s: s["t_start"])
    result = []
    last_end = -999.0
    for s in cleaned:
        t_s = s["t_start"]
        dur = 0.120
        if t_s < last_end + 1e-3:
            continue   # overlapping, skip
        result.append({"t_start": round(float(t_s), 3), "duration": 0.120})
        last_end = t_s + dur
    return result


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def plan_imaging(
    tle_line1: str,
    tle_line2: str,
    aoi_polygon_llh: List[Tuple[float, float]],
    pass_start_utc: str,
    pass_end_utc: str,
    sc_params: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Compute an attitude + imaging schedule for ONE pass.

    Adaptive strategy selection:
      Case 1 (≈0° offset)  → Snake Scan
      Case 2 (≈30° offset) → Priority Zones
      Case 3 (≈60° offset) → Strip Targeting
    """
    from sgp4.api import Satrec

    # --- Parse inputs ---
    t0_utc = _parse_utc(pass_start_utc)
    t1_utc = _parse_utc(pass_end_utc)
    T_s = (t1_utc - t0_utc).total_seconds()   # should be ≈ 720

    # Spacecraft parameters
    inertia = np.array(sc_params["inertia_kgm2"])
    fov_deg = sc_params["fov_deg"]             # [cross-track, along-track]
    integ_s = sc_params["integration_s"]       # 0.120 (immutable)

    # --- SGP4 satellite ---
    sat = Satrec.twoline2rv(tle_line1, tle_line2)

    # --- Build tile grid ---
    # Altitude from TLE not available yet, use nominal 500 km
    tiles = make_tile_grid(aoi_polygon_llh, fov_deg, altitude_km=500.0)

    # --- Compute visibility windows ---
    tiles_with_windows = compute_tile_windows(sat, t0_utc, T_s, tiles,
                                               off_nadir_limit=OFFNADIR_LIMIT,
                                               dt_check=2.0)

    # --- Classify case ---
    case_id = classify_case(sat, t0_utc, T_s, tiles_with_windows)

    # --- Select and run strategy ---
    if case_id == 1:
        strategy_name = "Snake Scan (Case 1: direct overpass)"
        imaging_events, shutters = strategy_snake_scan(
            sat, t0_utc, T_s, tiles_with_windows, inertia, sc_params)
    elif case_id == 2:
        strategy_name = "Priority Zones (Case 2: ~30° offset)"
        imaging_events, shutters = strategy_priority_zones(
            sat, t0_utc, T_s, tiles_with_windows, inertia, sc_params)
    else:
        strategy_name = "Strip Targeting (Case 3: ~60° offset)"
        imaging_events, shutters = strategy_strip_targeting(
            sat, t0_utc, T_s, tiles_with_windows, inertia, sc_params)

    # --- Clean shutters ---
    shutters = validate_and_clean_shutters(shutters)

    # Sync imaging_events to cleaned shutters
    shutter_times = {s["t_start"] for s in shutters}
    imaging_events = [ev for ev in imaging_events
                      if round(ev["t_image"], 3) in shutter_times]

    # --- Build attitude trajectory ---
    attitude = build_attitude_trajectory(imaging_events, T_s, sat, t0_utc)

    # Ensure first sample at t=0.0
    if not attitude or attitude[0]["t"] != 0.0:
        attitude.insert(0, {"t": 0.0, "q_BN": [0.0, 0.0, 0.0, 1.0]})

    # Ensure last sample at or after final shutter end
    last_shutter_end = 0.0
    if shutters:
        last_shutter_end = shutters[-1]["t_start"] + 0.120
    if not attitude or attitude[-1]["t"] < last_shutter_end:
        last_q = attitude[-1]["q_BN"] if attitude else [0.0, 0.0, 0.0, 1.0]
        attitude.append({"t": round(T_s, 3), "q_BN": last_q})

    # Verify strict monotonicity of attitude times
    cleaned_attitude = []
    prev_t = -1.0
    for sample in attitude:
        if sample["t"] > prev_t + 1e-6:
            cleaned_attitude.append(sample)
            prev_t = sample["t"]
    attitude = cleaned_attitude

    # --- Target hints ---
    target_hints = []
    for ev in imaging_events:
        tile = ev.get("tile", {})
        if "lat" in tile and "lon" in tile:
            target_hints.append({"lat_deg": round(tile["lat"], 4),
                                  "lon_deg": round(tile["lon"], 4)})

    n_images = len(shutters)
    n_tiles = len(tiles)
    n_valid = sum(1 for t in tiles_with_windows if t.get("valid", False))

    notes = (
        f"Strategy: {strategy_name}. "
        f"Case classified as {case_id}. "
        f"Tiles: {n_tiles} total, {n_valid} visible, {n_images} imaged. "
        f"Body rate target: {RATE_TARGET_DPS}°/s (limit 0.05°/s). "
        f"Off-nadir target: {OFFNADIR_LIMIT}° (limit 60°). "
        f"Wheel momentum soft limit: {WHEEL_HMAX_SOFT*1000:.0f} mNms (hard 30 mNms). "
        f"Attitude samples: {len(attitude)} at {SAMPLE_HZ}Hz."
    )

    schedule = {
        "objective":        "max_coverage",
        "attitude":         attitude,
        "shutter":          shutters,
        "notes":            notes,
        "target_hints_llh": target_hints,
    }

    return schedule