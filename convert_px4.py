import glob
import os
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R, Slerp

PX4_DIR = r"D:\px4_logs"
OUT_BASE = r"D:\euroc_extra"
TARGET_HZ = 200.0
MIN_DURATION_SEC = 60.0

# Фиксированная матрица поворота из NED (North, East, Down) в ENU (East, North, Up)
T_NED_TO_ENU = np.array([
    [0.0, 1.0,  0.0],
    [1.0, 0.0,  0.0],
    [0.0, 0.0, -1.0]
])

def ned_to_enu_vec(v):
    return v @ T_NED_TO_ENU.T

def ned_to_enu_quat(q_wxyz):
    """Перевод кватернионов [w, x, y, z] из NED в ENU."""
    # SciPy использует [x, y, z, w]
    q_xyzw = np.column_stack([q_wxyz[:, 1:], q_wxyz[:, 0]])
    rot_ned = R.from_quat(q_xyzw)
    # R_enu = T * R_ned * T^T
    rot_enu = R.from_matrix(T_NED_TO_ENU @ rot_ned.as_matrix() @ T_NED_TO_ENU.T)
    res_xyzw = rot_enu.as_quat()
    return np.column_stack([res_xyzw[:, 3], res_xyzw[:, :3]])

def convert_flight(log_id):
    imu_f = os.path.join(PX4_DIR, f"{log_id}_sensor_combined_0.csv")
    loc_f = os.path.join(PX4_DIR, f"{log_id}_vehicle_local_position_0.csv")
    att_f = os.path.join(PX4_DIR, f"{log_id}_vehicle_attitude_0.csv")

    if not (os.path.exists(imu_f) and os.path.exists(loc_f) and os.path.exists(att_f)):
        print(f"[ПРОПУСК] {log_id}: не хватает одного из CSV (проверьте vehicle_attitude)")
        return

    df_imu = pd.read_csv(imu_f)
    df_loc = pd.read_csv(loc_f)
    df_att = pd.read_csv(att_f)

    # Проверка нативной частоты IMU (отсекаем лог с низкой частотой 43 Гц)
    t_imu = df_imu["timestamp"].values * 1e-6
    dt_med = np.median(np.diff(t_imu))
    if dt_med > 0.01:
        print(f"[ПРОПУСК] {log_id}: низкая частота IMU ({1.0/dt_med:.1f} Гц)")
        return

    t_loc = df_loc["timestamp"].values * 1e-6
    t_att = df_att["timestamp"].values * 1e-6

    t_start = max(t_imu[0], t_loc[0], t_att[0])
    t_end = min(t_imu[-1], t_loc[-1], t_att[-1])
    if (t_end - t_start) < MIN_DURATION_SEC:
        print(f"[ПРОПУСК] {log_id}: короткий полёт ({t_end - t_start:.1f} с)")
        return

    # Сетка 200 Гц (шаг 5_000_000 нс)
    dt_ns = int(round(1e9 / TARGET_HZ))
    n_steps = int((t_end - t_start) * TARGET_HZ)
    t_grid_ns = np.arange(n_steps, dtype=np.int64) * dt_ns
    t_grid_s = t_start + t_grid_ns * 1e-9

    # 1. IMU (NED -> ENU)
    gyro_enu = ned_to_enu_vec(df_imu[["gyro_rad[0]", "gyro_rad[1]", "gyro_rad[2]"]].values)
    acc_enu = ned_to_enu_vec(df_imu[["accelerometer_m_s2[0]", "accelerometer_m_s2[1]", "accelerometer_m_s2[2]"]].values)

    gyro_200 = np.column_stack([np.interp(t_grid_s, t_imu, gyro_enu[:, i]) for i in range(3)])
    acc_200 = np.column_stack([np.interp(t_grid_s, t_imu, acc_enu[:, i]) for i in range(3)])

    # 2. Положение и скорость (NED -> ENU)
    pos_enu = ned_to_enu_vec(df_loc[["x", "y", "z"]].values)
    vel_enu = ned_to_enu_vec(df_loc[["vx", "vy", "vz"]].values)

    pos_200 = np.column_stack([np.interp(t_grid_s, t_loc, pos_enu[:, i]) for i in range(3)])
    vel_200 = np.column_stack([np.interp(t_grid_s, t_loc, vel_enu[:, i]) for i in range(3)])

    # 3. Кватернион ориентации (SLERP интерполяция + NED -> ENU)
    q_px4 = df_att[["q[0]", "q[1]", "q[2]", "q[3]"]].values  # [w, x, y, z]
    # Убираем возможные дубликаты меток времени для Slerp
    _, unique_idx = np.unique(t_att, return_index=True)
    t_att_u = t_att[unique_idx]
    q_px4_u = q_px4[unique_idx]

    q_xyzw_u = np.column_stack([q_px4_u[:, 1:], q_px4_u[:, 0]])
    slerp = Slerp(t_att_u, R.from_quat(q_xyzw_u))
    q_interp_xyzw = slerp(t_grid_s).as_quat()
    q_interp_wxyz = np.column_stack([q_interp_xyzw[:, 3], q_interp_xyzw[:, :3]])
    q_enu_200 = ned_to_enu_quat(q_interp_wxyz)

    # Сохранение в точную структуру папок EuRoC
    seq_name = f"px4_{log_id[:8]}"
    imu_dir = os.path.join(OUT_BASE, seq_name, "mav0", "imu0")
    gt_dir = os.path.join(OUT_BASE, seq_name, "mav0", "state_groundtruth_estimate0")
    os.makedirs(imu_dir, exist_ok=True)
    os.makedirs(gt_dir, exist_ok=True)

    # Запись imu0/data.csv
    df_imu_out = pd.DataFrame({
        "#timestamp [ns]": t_grid_ns,
        "w_RS_S_x [rad s^-1]": gyro_200[:, 0], "w_RS_S_y [rad s^-1]": gyro_200[:, 1],
        "w_RS_S_z [rad s^-1]": gyro_200[:, 2],
        "a_RS_S_x [m s^-2]": acc_200[:, 0],
        "a_RS_S_y [m s^-2]": acc_200[:, 1],
        "a_RS_S_z [m s^-2]": acc_200[:, 2],
    })
    df_imu_out.to_csv(os.path.join(imu_dir, "data.csv"), index=False)

    # Запись state_groundtruth_estimate0/data.csv (смещения = 0)
    zeros = np.zeros(n_steps)
    df_gt_out = pd.DataFrame({
        "#timestamp": t_grid_ns,
        " p_RS_R_x [m]": pos_200[:, 0],
        " p_RS_R_y [m]": pos_200[:, 1],
        " p_RS_R_z [m]": pos_200[:, 2],
        " q_RS_w []": q_enu_200[:, 0],
        " q_RS_x []": q_enu_200[:, 1],
        " q_RS_y []": q_enu_200[:, 2],
        " q_RS_z []": q_enu_200[:, 3],
        " v_RS_R_x [m s^-1]": vel_200[:, 0],
        " v_RS_R_y [m s^-1]": vel_200[:, 1],
        " v_RS_R_z [m s^-1]": vel_200[:, 2],
        " b_w_RS_S_x [rad s^-1]": zeros,
        " b_w_RS_S_y [rad s^-1]": zeros,
        " b_w_RS_S_z [rad s^-1]": zeros,
        " b_a_RS_S_x [m s^-2]": zeros,
        " b_a_RS_S_y [m s^-2]": zeros,
        " b_a_RS_S_z [m s^-2]": zeros,
    })
    df_gt_out.to_csv(os.path.join(gt_dir, "data.csv"), index=False)
    print(f"[ГОТОВО] {seq_name}: {n_steps/TARGET_HZ:.1f} с, mean(az)={np.mean(acc_200[:, 2]):.2f} м/с² -> {os.path.join(OUT_BASE, seq_name)}")

if __name__ == "__main__":
    for f in glob.glob(os.path.join(PX4_DIR, "*_sensor_combined_0.csv")):
        lid = os.path.basename(f).replace("_sensor_combined_0.csv", "")
        convert_flight(lid)
