import os, sys
from glob import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.p1_2_post_processing import (
    RAW_KEYPOINTS_DIR, FPS, load_raw_keypoints, create_height_corrected_target,
    remove_spikes, smooth_butterworth, compute_metrics, count_clamped,
)

FIG_DIR = os.path.join(ROOT, "results")
os.makedirs(FIG_DIR, exist_ok=True)

R_WRIST = 16
CUTOFFS = [2, 3, 4, 6, 8, 10]
ZOOM = (480, 600)


def plot_wrist(raw, smoothed, base):
    t = np.arange(len(raw))
    fig, axes = plt.subplots(2, 1, figsize=(10, 6))

    for ax, (s, e) in zip(axes, [(0, len(raw)), ZOOM]):
        ax.plot(t[s:e], raw[s:e, R_WRIST, 1], label="raw", alpha=0.7)
        ax.plot(t[s:e], smoothed[s:e, R_WRIST, 1], label="spike + butterworth 6Hz")
        ax.set_xlabel("frame")
        ax.set_ylabel("right wrist y (m)")
        ax.legend()
    axes[0].set_title("Right wrist height: raw vs smoothed")
    axes[1].set_title(f"zoom: frame {ZOOM[0]}-{ZOOM[1]}")

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"{base}_wrist.png"), dpi=150)
    plt.close(fig)


def cutoff_sweep(raw, despiked, base):
    print("\n[cutoff 비교] (spike 제거 후 butterworth → 높이 보정)")
    print(" cutoff | jitter | dev_raw(cm) | clamp")
    m0 = compute_metrics(create_height_corrected_target(raw), raw)
    print(f"  raw   | {m0['jitter']:6.2f} | {0:11.2f} | {count_clamped(raw)}")

    jit, dev = [], []
    for fc in CUTOFFS:
        sm = smooth_butterworth(despiked, cutoff=fc)
        m = compute_metrics(create_height_corrected_target(sm), raw)
        jit.append(m["jitter"])
        dev.append(compute_metrics(sm, raw)["dev_raw"])
        print(f"  {fc:2d}Hz  | {m['jitter']:6.2f} | {dev[-1]:11.2f} | {count_clamped(sm)}")

    fig, ax1 = plt.subplots(figsize=(6, 4))
    ax1.plot(CUTOFFS, jit, "o-", color="tab:blue", label="jitter")
    ax1.axhline(m0["jitter"], color="tab:blue", ls="--", alpha=0.5, label="raw jitter")
    ax1.set_xlabel("cutoff (Hz)")
    ax1.set_ylabel("jitter (mean acc, m/s^2)", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(CUTOFFS, dev, "s-", color="tab:orange", label="dev from raw")
    ax2.set_ylabel("deviation from raw (cm)", color="tab:orange")
    ax1.set_title("Butterworth cutoff: smoothness vs fidelity")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"{base}_cutoff.png"), dpi=150)
    plt.close(fig)


def plot_problems(raw, base):
    t = np.arange(len(raw))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))

    s, e = 505, 536
    axes[0].plot(t[s:e], raw[s:e, R_WRIST, 1], "o-", ms=3)
    axes[0].set_title("(a) right wrist y, frame 505-535")
    axes[0].set_xlabel("frame"); axes[0].set_ylabel("m")

    forearm = np.linalg.norm(raw[:, 14] - raw[:, 16], axis=1) * 100
    axes[1].plot(t, forearm, lw=1)
    axes[1].axhline(forearm.mean(), color="gray", ls="--")
    axes[1].set_title(f"(b) right forearm length (CV {forearm.std() / forearm.mean() * 100:.0f}%)")
    axes[1].set_xlabel("frame"); axes[1].set_ylabel("cm")

    foot = np.minimum(raw[:, 31, 1], raw[:, 32, 1]) * 100
    axes[2].plot(t, foot, lw=1)
    axes[2].set_title("(c) lower foot y (ground reference)")
    axes[2].set_xlabel("frame"); axes[2].set_ylabel("cm")

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"{base}_problems.png"), dpi=150)
    plt.close(fig)


POSE_CONNECTIONS = [
    (11, 12), (12, 14), (14, 16), (11, 13), (13, 15),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (27, 29), (29, 31), (28, 30), (30, 32),
]


def plot_skeleton(target, smooth_target, base, frames=(518, 519, 520, 521)):
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 4.4), sharey=True)
    colors = plt.cm.viridis(np.linspace(0, 0.85, len(frames)))

    for ax, seq, title in [(axes[0], target, "height correction only"),
                           (axes[1], smooth_target, "spike + smooth + height")]:
        for f, c in zip(frames, colors):
            p = seq[f]
            for a, b in POSE_CONNECTIONS:
                ax.plot([p[a, 0], p[b, 0]], [p[a, 1], p[b, 1]], color=c, lw=2)
            ax.plot([], [], color=c, label=f"frame {f}")
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
    axes[0].set_ylabel("y (m)")
    axes[1].legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"{base}_skeleton.png"), dpi=150)
    plt.close(fig)


def order_check(despiked):
    a = create_height_corrected_target(smooth_butterworth(despiked))
    b = smooth_butterworth(create_height_corrected_target(despiked))
    print(f"바닥 아래 값 개수: smooth→height {(a[:, :, 1] < 0).sum()}, "
          f"height→smooth {(b[:, :, 1] < 0).sum()} (최저 {b[:, :, 1].min() * 100:.2f}cm)")


def frequency_check(raw):
    y = raw[:, R_WRIST, 1] - raw[:, R_WRIST, 1].mean()
    f = np.fft.rfftfreq(len(y), 1 / FPS)
    p = np.abs(np.fft.rfft(y)) ** 2
    c = np.cumsum(p) / p.sum()
    print(f"\n오른손목 y 에너지 95%가 {f[np.searchsorted(c, 0.95)]:.2f}Hz 이하에 있음")


def main():
    for path in glob(f"{RAW_KEYPOINTS_DIR}/*.npz"):
        base = os.path.basename(path).replace(".npz", "")
        raw = load_raw_keypoints(path)
        despiked, n_fixed = remove_spikes(raw)
        smoothed = smooth_butterworth(despiked)

        target = create_height_corrected_target(raw)
        smooth_target = create_height_corrected_target(smoothed)

        print(f"===== {base} (frames {len(raw)}, spike 수정 {n_fixed}) =====")
        frequency_check(raw)
        order_check(despiked)
        cutoff_sweep(raw, despiked, base)
        plot_wrist(raw, smoothed, base)
        plot_problems(raw, base)
        plot_skeleton(target, smooth_target, base)
        print(f"\n그래프 저장: {FIG_DIR}")


if __name__ == "__main__":
    main()
