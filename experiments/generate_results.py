
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# PLASMACORE-01 | RESEARCH RESULTS VISUALISATION
# Reads existing experiment CSVs. Does not rerun simulations.
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
CSV_DIR = ROOT / "output" / "csv"
FIG_DIR = ROOT / "output" / "figures" / "experiments"

FIG_DIR.mkdir(parents=True, exist_ok=True)

density = pd.read_csv(CSV_DIR / "density_sensitivity.csv")
robustness = pd.read_csv(CSV_DIR / "sensor_robustness.csv")

# Convert expected columns to numeric and validate.
for column in density.columns:
    density[column] = pd.to_numeric(density[column], errors="raise")

for column in robustness.columns:
    robustness[column] = pd.to_numeric(robustness[column], errors="raise")

required_density = {
    "input_density_m3",
    "recovered_density_m3",
    "relative_error_percent",
    "continuous_resonance_GHz",
    "detected_resonance_GHz",
    "quality_factor",
}

required_robustness = {
    "input_density_m3",
    "noise_std_db",
    "collision_multiplier",
    "repeats",
    "std_recovered_density_m3",
    "mean_error_percent",
    "repeatability_cv_percent",
    "resonance_std_Hz",
}

if not required_density.issubset(density.columns):
    raise ValueError("Density CSV is missing required columns.")

if not required_robustness.issubset(robustness.columns):
    raise ValueError("Robustness CSV is missing required columns.")

if (robustness["repeats"] < 2).any():
    raise ValueError("At least two repetitions are required for confidence intervals.")

# Consistent research-figure formatting.
plt.rcParams.update({
    "figure.figsize": (9, 6),
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 120,
    "savefig.dpi": 300,
})


def save_plot(filename):
    path = FIG_DIR / filename
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path.name}")


def density_axis_values(data):
    return data["input_density_m3"].to_numpy() / 1e16


# ============================================================
# EXPERIMENT 01: DENSITY SENSITIVITY
# ============================================================

density = density.sort_values("input_density_m3")
x = density_axis_values(density)

# Frequency resolution from the current default configuration:
# (5.0 GHz - 0.1 GHz) / (1601 - 1) = 3.0625 MHz.
frequency_step_MHz = (5.0 - 0.1) * 1000 / (1601 - 1)

# E01-01: Resonance frequency versus density.
fig, ax = plt.subplots()

ax.plot(
    x,
    density["continuous_resonance_GHz"],
    marker="o",
    label="Continuous model resonance",
)

ax.scatter(
    x,
    density["detected_resonance_GHz"],
    marker="x",
    s=70,
    label="Frequency-grid detected resonance",
)

ax.set_xlabel("Input electron density (10^16 m^-3)")
ax.set_ylabel("Resonance frequency (GHz)")
ax.set_title("Experiment 01: Resonance Frequency vs Electron Density")
ax.legend()

ax.text(
    0.03,
    0.97,
    f"Frequency-grid spacing: {frequency_step_MHz:.4f} MHz",
    transform=ax.transAxes,
    va="top",
    bbox={"boxstyle": "round", "alpha": 0.15},
)

save_plot("E01_resonance_vs_density.png")


# E01-02: Quality factor versus density.
fig, ax = plt.subplots()

ax.plot(x, density["quality_factor"], marker="o")

ax.set_xlabel("Input electron density (10^16 m^-3)")
ax.set_ylabel("Quality factor (Q)")
ax.set_title("Experiment 01: Quality Factor vs Electron Density")

save_plot("E01_quality_factor_vs_density.png")


# E01-03: Input versus recovered density.
fig, ax = plt.subplots()

ax.loglog(
    density["input_density_m3"],
    density["recovered_density_m3"],
    "o-",
    label="Recovered density",
)

limits = [
    density["input_density_m3"].min() * 0.8,
    density["input_density_m3"].max() * 1.2,
]

ax.plot(limits, limits, "--", label="Ideal agreement")

ax.set_xlabel("Input electron density (m^-3)")
ax.set_ylabel("Recovered electron density (m^-3)")
ax.set_title("Experiment 01: Density Reconstruction")
ax.legend()

save_plot("E01_density_reconstruction.png")


# E01-04: Reconstruction error.
fig, ax = plt.subplots()

error = np.maximum(
    np.abs(density["relative_error_percent"].to_numpy()),
    1e-12,
)

ax.semilogy(x, error, marker="o")

ax.set_xlabel("Input electron density (10^16 m^-3)")
ax.set_ylabel("Absolute relative reconstruction error (%)")
ax.set_title("Experiment 01: Density Reconstruction Error")

save_plot("E01_reconstruction_error.png")


# ============================================================
# EXPERIMENT 02: ROBUSTNESS
# Preserve each collision multiplier independently.
# ============================================================

# Calculate confidence interval for the mean signed density error.
# The standard deviation is in density units; convert its standard
# error to a percentage of the known input density.
#
# A two-sided 95% Student-t critical value for n=20 is 2.093.
# For other repeat counts, use the corresponding approximate
# critical value from scipy when available.

try:
    from scipy.stats import t as student_t

    robustness["t_critical_95"] = [
        student_t.ppf(0.975, int(n) - 1)
        for n in robustness["repeats"]
    ]
except ImportError:
    robustness["t_critical_95"] = [
        2.093 if int(n) == 20 else 1.96
        for n in robustness["repeats"]
    ]

robustness["mean_error_abs_percent"] = np.abs(
    robustness["mean_error_percent"]
)

robustness["standard_error_percent"] = (
    robustness["std_recovered_density_m3"]
    / np.sqrt(robustness["repeats"])
    / robustness["input_density_m3"]
    * 100
)

robustness["ci95_half_width_percent"] = (
    robustness["t_critical_95"]
    * robustness["standard_error_percent"]
)

robustness["ci95_lower_percent"] = (
    robustness["mean_error_percent"]
    - robustness["ci95_half_width_percent"]
)

robustness["ci95_upper_percent"] = (
    robustness["mean_error_percent"]
    + robustness["ci95_half_width_percent"]
)

# Preserve one row per density/noise/collision condition.
robustness.to_csv(
    CSV_DIR / "sensor_robustness_with_ci.csv",
    index=False,
)

density_levels = sorted(robustness["input_density_m3"].unique())
noise_levels = sorted(robustness["noise_std_db"].unique())
collision_levels = sorted(robustness["collision_multiplier"].unique())

# Aggregation is only across repetitions within each original
# condition. It does not combine different collision multipliers.
grouped = (
    robustness
    .groupby(
        ["collision_multiplier", "input_density_m3", "noise_std_db"],
        as_index=False,
    )
    .agg(
        mean_error_percent=("mean_error_percent", "mean"),
        mean_error_abs_percent=("mean_error_abs_percent", "mean"),
        ci95_half_width_percent=("ci95_half_width_percent", "mean"),
        repeatability_cv_percent=("repeatability_cv_percent", "mean"),
        resonance_std_Hz=("resonance_std_Hz", "mean"),
        repeats=("repeats", "sum"),
    )
)

grouped.to_csv(
    CSV_DIR / "sensor_robustness_condition_summary.csv",
    index=False,
)


def plot_robustness_metric(
    filename,
    title,
    ylabel,
    column,
    use_ci=False,
    convert_to_MHz=False,
):
    fig, axes = plt.subplots(
        1,
        len(collision_levels),
        figsize=(18, 5.5),
        sharey=True,
    )

    if len(collision_levels) == 1:
        axes = [axes]

    for ax, multiplier in zip(axes, collision_levels):
        subset_collision = grouped[
            grouped["collision_multiplier"] == multiplier
        ]

        for d in density_levels:
            subset = subset_collision[
                subset_collision["input_density_m3"] == d
            ].sort_values("noise_std_db")

            y = subset[column].to_numpy()

            if convert_to_MHz:
                y = y / 1e6

            if use_ci:
                ci = subset["ci95_half_width_percent"].to_numpy()

                ax.errorbar(
                    subset["noise_std_db"],
                    y,
                    yerr=ci,
                    marker="o",
                    capsize=3,
                    label=f"{d:.1e}",
                )
            else:
                ax.plot(
                    subset["noise_std_db"],
                    y,
                    marker="o",
                    label=f"{d:.1e}",
                )

        ax.set_title(f"Collision rate = {multiplier:g}x")
        ax.set_xlabel("Measurement noise (dB)")
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel(ylabel)
    axes[-1].legend(
        title="Input density (m^-3)",
        bbox_to_anchor=(1.03, 1),
        loc="upper left",
    )

    fig.suptitle(title, fontsize=15)
    fig.tight_layout()

    path = FIG_DIR / filename
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {path.name}")


# E02-01: Signed mean error with 95% confidence intervals.
plot_robustness_metric(
    "E02_signed_error_with_CI.png",
    "Experiment 02: Mean Signed Density Error with 95% CI",
    "Mean signed density error (%)",
    "mean_error_percent",
    use_ci=True,
)

# E02-02: Absolute error of the mean recovered-density estimate.
plot_robustness_metric(
    "E02_absolute_mean_estimate_error.png",
    "Experiment 02: Absolute Error of Mean Density Estimate",
    "Absolute mean-estimate error (%)",
    "mean_error_abs_percent",
)

# E02-03: Repeatability coefficient of variation.
plot_robustness_metric(
    "E02_repeatability_CV.png",
    "Experiment 02: Density Repeatability vs Measurement Noise",
    "Repeatability CV (%)",
    "repeatability_cv_percent",
)

# E02-04: Resonance-frequency standard deviation.
plot_robustness_metric(
    "E02_resonance_uncertainty.png",
    "Experiment 02: Resonance Uncertainty vs Measurement Noise",
    "Resonance standard deviation (MHz)",
    "resonance_std_Hz",
    convert_to_MHz=True,
)


# ============================================================
# NUMERICAL RESULTS REPORT
# ============================================================

report_lines = [
    "PLASMACORE-01 | IMPROVED SIMULATION RESULTS",
    "=" * 72,
    "",
    "EXPERIMENT 01: DENSITY SENSITIVITY",
    "-" * 72,
    f"Number of density points: {len(density)}",
    f"Test range: {density['input_density_m3'].min():.3e} "
    f"to {density['input_density_m3'].max():.3e} m^-3",
    f"Continuous resonance range: "
    f"{density['continuous_resonance_GHz'].min():.6f} "
    f"to {density['continuous_resonance_GHz'].max():.6f} GHz",
    f"Resonance movement: "
    f"{(density['continuous_resonance_GHz'].max() - density['continuous_resonance_GHz'].min()) * 1000:.4f} MHz",
    f"Quality factor range: "
    f"{density['quality_factor'].min():.3f} "
    f"to {density['quality_factor'].max():.3f}",
    f"Frequency-grid spacing: {frequency_step_MHz:.4f} MHz",
    "",
]

for _, row in density.iterrows():
    report_lines.append(
        f"Density={row['input_density_m3']:.3e} m^-3 | "
        f"Recovered={row['recovered_density_m3']:.3e} m^-3 | "
        f"Error={row['relative_error_percent']:.7g}% | "
        f"Resonance={row['continuous_resonance_GHz']:.6f} GHz | "
        f"Q={row['quality_factor']:.3f}"
    )

report_lines.extend([
    "",
    "EXPERIMENT 02: SENSOR ROBUSTNESS",
    "-" * 72,
    f"Original conditions: {len(robustness)}",
    f"Density levels: {len(density_levels)}",
    f"Noise levels: {len(noise_levels)}",
    f"Collision multipliers: {collision_levels}",
    f"Repetitions per original condition: "
    f"{sorted(robustness['repeats'].unique().tolist())}",
    "",
])

for multiplier in collision_levels:
    report_lines.append(f"COLLISION MULTIPLIER: {multiplier:g}x")
    report_lines.append("-" * 50)

    subset_collision = grouped[
        grouped["collision_multiplier"] == multiplier
    ]

    for _, row in subset_collision.iterrows():
        report_lines.append(
            f"Density={row['input_density_m3']:.3e} m^-3 | "
            f"Noise={row['noise_std_db']:.2f} dB | "
            f"Signed error={row['mean_error_percent']:.3f}% | "
            f"Absolute mean-estimate error="
            f"{row['mean_error_abs_percent']:.3f}% | "
            f"95% CI half-width={row['ci95_half_width_percent']:.3f}% | "
            f"CV={row['repeatability_cv_percent']:.3f}% | "
            f"Resonance SD={row['resonance_std_Hz'] / 1e6:.4f} MHz"
        )

    report_lines.append("")

report_lines.extend([
    "SCIENTIFIC INTERPRETATION AND LIMITATIONS",
    "-" * 72,
    "1. These are reduced-order numerical simulation results.",
    "2. They are not experimental or laboratory measurements.",
    "3. Experiment 01 inversion uses known model parameters.",
    "4. Experiment 02 inversion is supplied with the simulated "
    "collision frequency and sheath factor.",
    "5. The confidence intervals describe the mean signed density "
    "error, using the recorded repeat standard deviation.",
    "6. The absolute error plotted is the absolute error of the "
    "mean recovered-density estimate, not the mean absolute error "
    "of individual repetitions.",
    "7. Collision multipliers are displayed separately; they are "
    "not averaged together.",
    "8. Twenty repetitions per condition provide preliminary "
    "statistics, not definitive reliability evidence.",
    "9. The frequency-grid spacing is based on the default "
    "configuration of 1601 points from 0.1 to 5.0 GHz.",
    "10. No experimental accuracy, detection limit, or calibration "
    "claim is established by these simulations.",
])

report_path = ROOT / "output" / "PLASMACORE_improved_results.txt"
report_path.write_text("\n".join(report_lines), encoding="utf-8")


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 65)
print("PLASMACORE-01 | IMPROVED RESULTS GENERATION COMPLETE")
print("=" * 65)
print(f"Experiment 01 data points: {len(density)}")
print(f"Experiment 02 conditions: {len(robustness)}")
print(f"Collision multipliers: {collision_levels}")
print(f"Generated figures: {4 + 4}")
print(f"Figures: {FIG_DIR}")
print(f"Report: {report_path}")
print(f"Confidence data: {CSV_DIR / 'sensor_robustness_with_ci.csv'}")
print(f"Condition summary: {CSV_DIR / 'sensor_robustness_condition_summary.csv'}")
