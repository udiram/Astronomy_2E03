"""
ASTRON 2E03 Assignment 1 — Bonus Question (Kepler's 3rd Law)
Produces:
  (a) Solar System log-log scatter: P (days) vs a (AU)
  (b) Overlay Kepler's 3rd Law line for 1 Msun
  (c) Exoplanet version using NASA Exoplanet Archive (TAP query)
  (d) Quantitative estimate of host-star mass range from scatter (Ms/Msun)
  (e) Histogram of host-star masses

Requirements:
  pip install numpy pandas matplotlib requests

Run:
  python bonus_kepler.py
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import requests


# Base directory for this script and where to save outputs
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(BASE_DIR, "plots")


# ----------------------------
# Solar System data (approx.)
# ----------------------------
# Source: NASA Planetary Fact Sheet (typical values)
# a in AU, P in days (sidereal)
SOLAR_SYSTEM = pd.DataFrame(
    {
        "planet": ["Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"],
        "a_AU":   [0.387,     0.723,   1.000,   1.524,  5.203,    9.537,    19.191,   30.07],
        "P_days": [87.969,    224.701, 365.256, 686.980, 4332.589, 10759.22,  30685.4,  60189.0],
    }
)


# ----------------------------
# Kepler line (1 Msun) in AU/days
# ----------------------------
# Using the convenient normalization:
#   (P / 1 yr)^2 = (a / 1 AU)^3   for M_star = 1 Msun
# where 1 yr = 365.256 days (sidereal)
P_EARTH_DAYS = 365.256

def kepler_a_AU_for_1Msun(P_days: np.ndarray) -> np.ndarray:
    """Return a (AU) for given P (days) assuming M_star = 1 Msun."""
    return (P_days / P_EARTH_DAYS) ** (2.0 / 3.0)


def host_mass_ratio_from_aP(a_AU: np.ndarray, P_days: np.ndarray) -> np.ndarray:
    """
    Compute M_star / M_sun from a (AU) and P (days), using:
      P^2 = a^3 / M_star   in units where P in years, a in AU, M in Msun
    => M_star/Msun = (a^3) / (P_years^2)
    """
    P_years = P_days / P_EARTH_DAYS
    return (a_AU ** 3) / (P_years ** 2)


# ----------------------------
# Exoplanet Archive TAP query
# ----------------------------
@dataclass
class ExoQueryConfig:
    cache_csv: str = os.path.join(BASE_DIR, "exoplanets_confirmed_cache.csv")
    timeout_s: int = 60
    max_rows: int = 300000  # confirmed planets is large; this is a safe upper bound


def fetch_exoplanets_confirmed(cfg: ExoQueryConfig) -> pd.DataFrame:
    """
    Fetch confirmed exoplanets from NASA Exoplanet Archive (TAP).
    Returns DataFrame with columns:
      pl_name, pl_orbper (days), pl_orbsmax (AU), st_mass (Msun)
    Uses caching to avoid repeated downloads.
    """
    if os.path.exists(cfg.cache_csv):
        df = pd.read_csv(cfg.cache_csv)
        return df

    # TAP endpoint
    tap_url = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

    # Use pscomppars table which commonly includes the needed fields
    # Keep only rows with period and semi-major axis; st_mass can be null (we'll compute anyway from a,P)
    query = f"""
    SELECT TOP {cfg.max_rows}
      pl_name, pl_orbper, pl_orbsmax, st_mass
    FROM pscomppars
    WHERE pl_orbper IS NOT NULL
      AND pl_orbsmax IS NOT NULL
    """

    params = {
        "query": query,
        "format": "csv",
        "lang": "adql",
    }

    print("Downloading exoplanet data from NASA Exoplanet Archive...")
    resp = requests.get(tap_url, params=params, timeout=cfg.timeout_s)
    resp.raise_for_status()

    with open(cfg.cache_csv, "wb") as f:
        f.write(resp.content)

    df = pd.read_csv(cfg.cache_csv)
    return df


# ----------------------------
# Plotting helpers
# ----------------------------
def setup_loglog_axes(ax, xlabel: str, ylabel: str):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, which="both", alpha=0.3)


def plot_solar_system():
    df = SOLAR_SYSTEM.copy()

    fig, ax = plt.subplots()
    ax.scatter(df["P_days"], df["a_AU"])

    # label points (optional but nice)
    for _, r in df.iterrows():
        ax.annotate(r["planet"], (r["P_days"], r["a_AU"]), textcoords="offset points", xytext=(6, 3), fontsize=9)

    setup_loglog_axes(ax, "Orbital Period P (days)", "Semi-major Axis a (AU)")
    ax.set_title("Solar System: P vs a (log–log)")

    os.makedirs(PLOTS_DIR, exist_ok=True)
    outfile = os.path.join(PLOTS_DIR, "solar_system_P_vs_a.png")
    plt.tight_layout()
    fig.savefig(outfile, dpi=200)
    plt.close(fig)


def plot_solar_system_with_kepler_line():
    df = SOLAR_SYSTEM.copy()

    fig, ax = plt.subplots()
    ax.scatter(df["P_days"], df["a_AU"], label="Planets")

    # Kepler line across the plotted period range
    P_line = np.logspace(np.log10(df["P_days"].min() * 0.7), np.log10(df["P_days"].max() * 1.3), 300)
    a_line = kepler_a_AU_for_1Msun(P_line)
    ax.plot(P_line, a_line, label="Kepler 3rd Law (1 M☉)")

    setup_loglog_axes(ax, "Orbital Period P (days)", "Semi-major Axis a (AU)")
    ax.set_title("Solar System + Kepler’s 3rd Law")
    ax.legend()

    os.makedirs(PLOTS_DIR, exist_ok=True)
    outfile = os.path.join(PLOTS_DIR, "solar_system_with_kepler_line.png")
    plt.tight_layout()
    fig.savefig(outfile, dpi=200)
    plt.close(fig)


def plot_exoplanets_with_kepler_line(df_exo: pd.DataFrame, sample_n: Optional[int] = 50000):
    """
    Plot P vs a for exoplanets, log-log. Optionally downsample for speed/clarity.
    """
    df = df_exo.copy()
    df = df.dropna(subset=["pl_orbper", "pl_orbsmax"])
    df = df[(df["pl_orbper"] > 0) & (df["pl_orbsmax"] > 0)]

    if sample_n is not None and len(df) > sample_n:
        df = df.sample(sample_n, random_state=0)

    fig, ax = plt.subplots()
    ax.scatter(df["pl_orbper"], df["pl_orbsmax"], s=6, alpha=0.35)

    # Kepler line for 1 Msun
    Pmin = max(df["pl_orbper"].min(), 0.2)
    Pmax = df["pl_orbper"].max()
    P_line = np.logspace(np.log10(Pmin), np.log10(Pmax), 400)
    a_line = kepler_a_AU_for_1Msun(P_line)
    ax.plot(P_line, a_line)

    setup_loglog_axes(ax, "Orbital Period P (days)", "Semi-major Axis a (AU)")
    ax.set_title("Confirmed Exoplanets: P vs a (log–log) + 1 M☉ Kepler line")

    os.makedirs(PLOTS_DIR, exist_ok=True)
    outfile = os.path.join(PLOTS_DIR, "exoplanets_P_vs_a_with_kepler_line.png")
    plt.tight_layout()
    fig.savefig(outfile, dpi=200)
    plt.close(fig)


def estimate_mass_range_from_scatter(df_exo: pd.DataFrame) -> Tuple[float, float, pd.Series]:
    """
    Compute M_star/Msun for all exoplanets using a and P only, then return (min, max, series).
    Use robust trimming to avoid crazy outliers (bad fits / extreme uncertainties).
    """
    df = df_exo.dropna(subset=["pl_orbper", "pl_orbsmax"]).copy()
    df = df[(df["pl_orbper"] > 0) & (df["pl_orbsmax"] > 0)]

    mratio = host_mass_ratio_from_aP(df["pl_orbsmax"].to_numpy(), df["pl_orbper"].to_numpy())
    mratio = pd.Series(mratio, index=df.index, name="Mstar_over_Msun_from_aP")

    # Robust filter: keep a plausible range to remove pathological values
    # (You can loosen/tighten; this is just to keep plots sane.)
    mratio_clean = mratio[(mratio > 0.02) & (mratio < 20.0)].dropna()

    # Use quantiles as "scatter envelope" estimator (more stable than absolute min/max)
    q_low = float(mratio_clean.quantile(0.01))
    q_high = float(mratio_clean.quantile(0.99))

    return q_low, q_high, mratio_clean


def build_assignment_paragraph_for_part_d(df_exo: pd.DataFrame) -> str:
    """
    Construct the assignment-style paragraph for part (d), using the actual
    exoplanet P–a scatter to pick a representative period band and the
    lower/upper a envelopes, then converting to stellar mass via Kepler's law.
    """
    df = df_exo.dropna(subset=["pl_orbper", "pl_orbsmax"]).copy()
    df = df[(df["pl_orbper"] > 0) & (df["pl_orbsmax"] > 0)]

    if len(df) == 0:
        return "No valid exoplanet data with both period and semi-major axis; cannot estimate mass range."

    # Start with a reasonable reference period (in days). We'll refine based on the data.
    P_ref_days = 100.0
    width_factor = 1.3  # selects planets with P in [P_ref/1.3, P_ref*1.3]

    sel = df[(df["pl_orbper"] >= P_ref_days / width_factor) & (df["pl_orbper"] <= P_ref_days * width_factor)]

    # If too few planets in that band, fall back to using the median period of the sample.
    if len(sel) < 30:
        P_ref_days = float(df["pl_orbper"].median())
        sel = df[(df["pl_orbper"] >= P_ref_days / width_factor) & (df["pl_orbper"] <= P_ref_days * width_factor)]

    # If still very small, just use the whole cleaned sample.
    if len(sel) < 10:
        sel = df
        P_ref_days = float(df["pl_orbper"].median())

    # Use the median period in the selected band as our "approximately P ≈ ..." value.
    P_used_days = float(sel["pl_orbper"].median())

    # Lower/upper envelopes of a at that period band, using quantiles to avoid outliers.
    a_low = float(sel["pl_orbsmax"].quantile(0.05))
    a_high = float(sel["pl_orbsmax"].quantile(0.95))

    # Convert to stellar masses using Kepler's 3rd law in astronomy units.
    P_yr = P_used_days / P_EARTH_DAYS
    M_low = (a_low ** 3) / (P_yr ** 2)
    M_high = (a_high ** 3) / (P_yr ** 2)

    if M_low <= 0 or M_high <= 0:
        return "Could not obtain a sensible positive stellar-mass range from the scatter."

    factor = M_high / M_low

    paragraph = (
        f"From the exoplanet P–a scatter plot, at approximately P ≈ {P_used_days:.1f} days:\n"
        f"lower envelope: a ≈ {a_low:.3f} AU\n"
        f"upper envelope: a ≈ {a_high:.3f} AU\n"
        "Convert P to years using P_yr = P_days / 365.256, then compute\n"
        "M★/M☉ = a^3 / P_yr^2.\n"
        "This gives an estimated range:\n"
        f"(M★/M☉)_min ≈ {M_low:.2f},\n"
        f"(M★/M☉)_max ≈ {M_high:.2f}.\n"
        f"Therefore, the host-star mass among confirmed exoplanet systems varies by roughly a factor of {factor:.1f} (max/min), "
        "spanning from low-mass stars to a few-solar-mass stars."
    )

    return paragraph


def build_assignment_paragraph_for_part_e(
    mmin_scatter: float,
    mmax_scatter: float,
    st_mass_clean: pd.Series,
) -> str:
    """
    Construct the assignment-style paragraph for part (e), comparing the
    histogram-based stellar-mass range from the archive to the scatter-based
    estimate from part (d).
    """
    if len(st_mass_clean) == 0:
        return "No valid catalogued stellar-mass values (st_mass), so cannot compare histogram to the scatter-based estimate."

    # Use 1%–99% range as the "about down to / up to" limits.
    hist_low = float(st_mass_clean.quantile(0.01))
    hist_high = float(st_mass_clean.quantile(0.99))

    if hist_low <= 0 or hist_high <= 0 or mmin_scatter <= 0 or mmax_scatter <= 0:
        return "Could not obtain sensible positive mass ranges to compare histogram and scatter-based estimates."

    # Compare how wide the ranges are, in terms of multiplicative factor.
    factor_hist = hist_high / hist_low
    factor_scatter = mmax_scatter / mmin_scatter
    ratio = factor_scatter / factor_hist

    if 0.8 <= ratio <= 1.25:
        comparison_word = "very close"
    elif ratio < 0.8:
        comparison_word = "a bit narrower"
    else:
        comparison_word = "a bit wider"

    paragraph = (
        "In the NASA Exoplanet Archive Histogram view for stellar mass, the distribution shows a broad spread "
        "with most host stars clustering near ∼1 M☉, but extending down to about "
        f"{hist_low:.2f} M☉ and up to about {hist_high:.2f} M☉ "
        "(exact limits depend on whether you include outliers and measurement uncertainties). "
        "This histogram range is "
        f"{comparison_word} compared to the estimate from part (d): my scatter-based estimate of "
        f"{mmin_scatter:.2f} to {mmax_scatter:.2f} M☉ is {comparison_word}, which is expected because the "
        "scatter plot method depends on reading the envelope by eye (and can be affected by outliers), "
        "while the histogram uses the catalogued stellar-mass values across the full sample."
    )

    return paragraph


def plot_mass_histogram(mratio: pd.Series):
    fig, ax = plt.subplots()
    ax.hist(mratio.values, bins=60)
    ax.set_xlabel("Estimated Host-star Mass (M★ / M☉) from a,P")
    ax.set_ylabel("Count")
    ax.set_title("Exoplanet Host-star Mass Distribution (from scatter)")

    ax.grid(True, alpha=0.3)
    os.makedirs(PLOTS_DIR, exist_ok=True)
    outfile = os.path.join(PLOTS_DIR, "host_star_mass_histogram.png")
    plt.tight_layout()
    fig.savefig(outfile, dpi=200)
    plt.close(fig)


def main():
    # (a)
    plot_solar_system()

    # (b)
    plot_solar_system_with_kepler_line()

    # (c) Fetch + plot exoplanets
    cfg = ExoQueryConfig()
    df_exo = fetch_exoplanets_confirmed(cfg)
    plot_exoplanets_with_kepler_line(df_exo, sample_n=60000)

    # (d) Estimate stellar mass range from scatter (a,P)
    mmin, mmax, mratio = estimate_mass_range_from_scatter(df_exo)
    print("\n(d) Stellar-mass range estimate from scatter (using 1%–99% envelope):")
    print(f"    M★/M☉ ~ {mmin:.2f} to {mmax:.2f}")

    # Assignment-style written paragraph for part (d)
    print("\n(d) Assignment-style explanation:")
    print(build_assignment_paragraph_for_part_d(df_exo))

    # (Optional) Compare to catalog st_mass if present
    df_mass = df_exo.dropna(subset=["st_mass"]).copy()
    if len(df_mass) > 0:
        st_mass_clean = df_mass["st_mass"]
        st_mass_clean = st_mass_clean[(st_mass_clean > 0.02) & (st_mass_clean < 20.0)]
        if len(st_mass_clean) > 0:
            print("\n(Optional) Archive st_mass range (1%–99%):")
            print(f"    st_mass (M☉ units) ~ {st_mass_clean.quantile(0.01):.2f} to {st_mass_clean.quantile(0.99):.2f}")
            # (e) Assignment-style written comparison for histogram vs scatter
            print("\n(e) Assignment-style explanation:")
            print(build_assignment_paragraph_for_part_e(mmin, mmax, st_mass_clean))

    # (e) Histogram
    plot_mass_histogram(mratio)


if __name__ == "__main__":
    main()
