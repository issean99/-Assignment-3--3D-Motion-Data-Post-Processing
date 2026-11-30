import os
import numpy as np
import pandas as pd
from glob import glob
import os, sys
from scipy.signal import butter, filtfilt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import PoseViser

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")

os.makedirs(OUT_DIR, exist_ok=True)

FPS = 30
SPIKE_K = 6
CUTOFF_HZ = 6


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])

    pts_seq = []

    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x","y","z"]].values  # (33,3)
        pts_seq.append(pts)

    return np.array(pts_seq, dtype=float)   # (T,33,3)


def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """

    seq = raw_seq.copy()

    # BlazePose foot joints
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 모든 프레임에서 발의 y값 중 최소값 → ground level
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])

    # reshape to (T,1) → broadcast to (T,33)
    frame_ground = foot_y[:, None]

    # 전체 시퀀스를 ground=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq


def remove_spikes(seq, k=SPIKE_K):
    seq = seq.copy()
    T = len(seq)
    move = np.linalg.norm(np.diff(seq, axis=0), axis=2)
    n_fixed = 0

    for j in range(seq.shape[1]):
        med = np.median(move[:, j])
        mad = 1.4826 * np.median(np.abs(move[:, j] - med)) + 1e-9
        bad = np.where(move[:, j] > med + k * mad)[0] + 1
        if len(bad) == 0:
            continue

        good = np.setdiff1d(np.arange(T), bad)
        for c in range(3):
            seq[:, j, c] = np.interp(np.arange(T), good, seq[good, j, c])
        n_fixed += len(bad)

    return seq, n_fixed


def smooth_butterworth(seq, cutoff=CUTOFF_HZ, fps=FPS, order=4):
    b, a = butter(order, cutoff / (fps / 2))
    return filtfilt(b, a, seq, axis=0)


def compute_metrics(seq, raw_seq=None):
    acc = np.linalg.norm(np.diff(seq, 2, axis=0), axis=2) * FPS**2
    forearm = np.linalg.norm(seq[:, 14] - seq[:, 16], axis=1)

    m = {
        "jitter": acc.mean(),
        "forearm_cv": forearm.std() / forearm.mean() * 100,
    }
    if raw_seq is not None:
        m["dev_raw"] = np.linalg.norm(seq - raw_seq, axis=2).mean() * 100
    return m


def count_clamped(seq):
    foot_y = np.minimum(seq[:, 31, 1], seq[:, 32, 1])
    return int((seq[:, :, 1] - foot_y[:, None] < 0).sum())


def print_metrics(name, m):
    s = f"{name:22s} jitter {m['jitter']:6.2f}  forearm_cv {m['forearm_cv']:5.1f}%"
    if "dev_raw" in m:
        s += f"  dev_raw {m['dev_raw']:5.2f}cm"
    print(s)


def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """

    T, n_landmarks, _ = motion.shape

    rows = []

    for t in range(T):
        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]

            rows.append([
                t,
                landmark,
                float(x),
                float(y),
                float(z),
                1.0
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    # 문자열 경로 처리
    output_path = os.path.abspath(output_path)

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_path}")
    print(f"Frames: {T}")
    print(f"Landmarks: {n_landmarks}")
    print(f"Total rows: {len(df)}")


def process_sequence(raw_seq):
    despiked, n_fixed = remove_spikes(raw_seq)
    smoothed = smooth_butterworth(despiked)
    target = create_height_corrected_target(smoothed)
    return target, smoothed, n_fixed


def main():
    paths = glob(f"{RAW_KEYPOINTS_DIR}/*.npz")
    print(f"Found {len(paths)} raw keypoint files")

    for path in paths:
        base = os.path.basename(path).replace(".npz", "")

        # -------------------------------
        # 1) Load raw BlazePose sequence
        # -------------------------------
        raw_seq = load_raw_keypoints(path)      # (T,33,3)
        raw_out_path = os.path.join(OUT_DIR, f"{base}_raw.npy")
        np.save(raw_out_path, raw_seq)
        print(f"Saved raw → {raw_out_path}")

        # ---------------------------------------
        # 2) Create height-corrected target (GT)
        # ---------------------------------------
        target_seq = create_height_corrected_target(raw_seq)
        target_out_path = os.path.join(OUT_DIR, f"{base}_target.npy")
        np.save(target_out_path, target_seq)
        print(f"Saved target → {target_out_path}")

        OUTPUT_PATH = (
                os.path.join(OUT_DIR,
                f"{base}_target.csv")
            )
        export_unity_csv(target_seq,OUTPUT_PATH)

        smooth_target, smoothed, n_fixed = process_sequence(raw_seq)
        smooth_out_path = os.path.join(OUT_DIR, f"{base}_smooth.npy")
        np.save(smooth_out_path, smooth_target)
        print(f"Saved smooth → {smooth_out_path}")
        export_unity_csv(smooth_target, os.path.join(OUT_DIR, f"{base}_smooth.csv"))

        print(f"\n[{base}] frames: {len(raw_seq)}, spike로 고친 점: {n_fixed}")
        print_metrics("raw", compute_metrics(raw_seq))
        print_metrics("height only (제공)", compute_metrics(target_seq))
        print_metrics("spike+smooth+height", compute_metrics(smooth_target, target_seq))
        print(f"clamp 된 값 개수: height only {count_clamped(raw_seq)}"
              f" → spike+smooth+height {count_clamped(smoothed)}")

    print("\nDone processing all keypoint files.")

    # IF you want to visualize the output
    if "--no-vis" not in sys.argv:
        vis = PoseViser(fps=FPS)
        print(target_seq.shape)
        vis.play_two_sequences(target_seq, smooth_target, offset=1.5)


if __name__ == "__main__":
    main()
