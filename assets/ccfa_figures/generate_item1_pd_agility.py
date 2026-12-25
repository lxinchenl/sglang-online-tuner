#!/usr/bin/env python3
"""
Generate standalone CCF-A / ACL figures for Item 1:
  - fig9_pd_goodput_pareto.{pdf,png}: Effective Goodput vs. Decode ITL P99 Pareto Frontier (0.6B & 4B)
  - fig10_pd_quantile_profile.{pdf,png}: Split Prefill (TTFT) & Decode (TPOT) Quantile Profile (p50/p90/p95/p99)
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

CCFA_PY = Path(
    r"C:\Users\29026\.gemini\antigravity\brain\981fd598-072a-4399-ad04-cb6770690a2a\scratch\CCFA-Skills\ccf-visual-composer\resources\python"
)
sys.path.insert(0, str(CCFA_PY))
from ccfa_analysis_panels import (  # noqa: E402
    INK,
    clean_axes,
    finish_paper_style,
    new_figure,
    paired_edge,
    paper_style,
)

DATA_DIR = Path(r"e:\infra\sglang-main\experiments\paper_experiment_p0\results\v4_opt_verify")
OUT_DIR = Path(r"e:\infra\sglang-main\experiments\paper_experiment_p0\results\ccfa_figures")
BRAIN_DIR = Path(r"C:\Users\29026\.gemini\antigravity\brain\981fd598-072a-4399-ad04-cb6770690a2a")
PD_JSON = json.loads((DATA_DIR / "pd_agility_audit.json").read_text(encoding="utf-8"))

COLORS = {
    "GuardTune (DS-Flash)": "#0072B2",
    "GuardTune (GPT-6.2-Sol)": "#009E73",
    "GuardTune": "#0072B2",
    "Fixed HRRN": "#7E8A97",
    "Multi-Knob Rule": "#D55E00",
    "Contextual Bandit": "#E69F00",
    "GPTuner": "#CC79A7",
    "Online BO": "#7570B3",
    "Naive LLM": "#A6611A",
}

MARKERS = {
    "GuardTune (DS-Flash)": "*",
    "GuardTune (GPT-6.2-Sol)": "P",
    "GuardTune": "*",
    "Fixed HRRN": "s",
    "Multi-Knob Rule": "^",
    "Contextual Bandit": "D",
    "GPTuner": "v",
    "Online BO": "o",
    "Naive LLM": "X",
}

WHITE_PILL = dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.88)


def tag_bold(t):
    t._ccfa_preserve_weight = True
    t.set_fontweight("bold")
    return t


def tag_regular(t):
    t._ccfa_preserve_weight = True
    t.set_fontweight("normal")
    return t


def save_both(fig, stem: str):
    finish_paper_style(fig)
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_path, dpi=300)
    fig.savefig(png_path, dpi=300)
    shutil.copy2(png_path, BRAIN_DIR / f"{stem}.png")
    plt.close(fig)
    print(f"Saved {stem}.pdf and {stem}.png")


def make_fig9_pareto():
    d06 = PD_JSON["pd_06b_toolagent"]
    d4b = PD_JSON["pd_4b_toolagent"]

    with paper_style(font="serif", font_size=8.6):
        fig = new_figure(width_mm=183, height_mm=84)
        gs = GridSpec(1, 2, figure=fig, wspace=0.25)
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])

        # ---- Panel (a): Qwen3-0.6B (same-card 8-way) ----
        keys_06 = [
            "GuardTune (DS-Flash)",
            "GuardTune (GPT-6.2-Sol)",
            "Fixed HRRN",
            "Multi-Knob Rule",
            "Contextual Bandit",
            "GPTuner",
            "Online BO",
            "Naive LLM",
        ]
        # Manual clean label offsets (dx_pts, dy_pts, ha, va)
        off_06 = {
            "GuardTune (DS-Flash)": (0, 12, "center", "bottom"),
            "GuardTune (GPT-6.2-Sol)": (12, -14, "left", "top"),
            "Fixed HRRN": (-2, 10, "center", "bottom"),
            "Multi-Knob Rule": (10, 4, "left", "bottom"),
            "Contextual Bandit": (10, -3, "left", "center"),
            "GPTuner": (-10, -10, "right", "top"),
            "Online BO": (10, -11, "left", "top"),
            "Naive LLM": (10, 2, "left", "center"),
        }
        ax1.axvline(100.0, color="#64748B", ls="--", lw=0.95, zorder=1)
        t_slo = ax1.text(101.8, 1.08, "100 ms SLO", fontsize=6.9, color="#475569", ha="left", va="bottom", bbox=WHITE_PILL)
        tag_regular(t_slo)

        # Pareto frontier line (Naive -> Rule -> GuardTune DS-Flash)
        pf_06 = ["Naive LLM", "Multi-Knob Rule", "GuardTune (DS-Flash)"]
        ax1.plot(
            [d06[k]["itl_ms"]["p99"] for k in pf_06],
            [d06[k]["goodput_rps"] for k in pf_06],
            color="#94A3B8", ls=":", lw=1.1, zorder=2, label="Empirical Pareto frontier",
        )

        for k in keys_06:
            r = d06[k]
            x, y = r["itl_ms"]["p99"], r["goodput_rps"]
            is_hero = k.startswith("GuardTune")
            sz = 130 if k == "GuardTune (DS-Flash)" else (82 if is_hero else 58)
            col = COLORS[k]
            ax1.scatter(
                x, y, s=sz, marker=MARKERS[k], facecolor=col,
                edgecolor=paired_edge(col) if not is_hero else "#0F172A",
                linewidths=0.95 if is_hero else 0.8, zorder=5 if is_hero else 4,
            )
            dx, dy, ha, va = off_06[k]
            lbl = k
            if k == "GuardTune (DS-Flash)":
                lbl = f"GuardTune (DS-Flash)\n{y:.2f} req/s (#1)"
            elif k == "GuardTune (GPT-6.2-Sol)":
                lbl = f"GuardTune (GPT-6.2)\n{y:.2f} req/s"
            elif k == "Fixed HRRN":
                lbl = f"Fixed HRRN\n({y:.2f} req/s)"
            t = ax1.annotate(
                lbl, xy=(x, y), xytext=(dx, dy), textcoords="offset points",
                ha=ha, va=va, fontsize=7.0 if not is_hero else 7.3,
                color=paired_edge(col) if is_hero else INK,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.7, alpha=0.82),
                zorder=6,
            )
            tag_bold(t) if is_hero else tag_regular(t)

        # "Better" upper-left cue (kept strictly left of 100 ms line)
        ax1.annotate(
            "Better\n(Higher Goodput,\nLower ITL)",
            xy=(72, 3.30), xytext=(72, 2.78),
            arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.15),
            fontsize=6.7, color="#0072B2", ha="left", va="top",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85),
        )

        ax1.set_xlim(68, 178)
        ax1.set_ylim(0.95, 3.48)
        ax1.set_xlabel("Decode Tail Latency: ITL P99 (ms ↓)")
        ax1.set_ylabel("Effective Goodput (SLO-Compliant req/s ↑)")
        clean_axes(ax1, "both")
        ax1.set_title("(a)  Qwen3-0.6B: Goodput–ITL Pareto (8-Way)", loc="left", pad=6, fontweight="bold", color=INK)

        # ---- Panel (b): Qwen3-4B (same-card 7-way) ----
        keys_4b = [
            "GuardTune",
            "Multi-Knob Rule",
            "Contextual Bandit",
            "Naive LLM",
            "Online BO",
            "GPTuner",
            "Fixed HRRN",
        ]
        off_4b = {
            "GuardTune": (10, 5, "left", "bottom"),
            "Multi-Knob Rule": (11, 2, "left", "center"),
            "Contextual Bandit": (0, -13, "center", "top"),
            "Naive LLM": (10, -4, "left", "top"),
            "Online BO": (10, -5, "left", "top"),
            "GPTuner": (9, -8, "left", "top"),
            "Fixed HRRN": (-8, 9, "right", "bottom"),
        }
        ax2.set_xscale("log")
        ax2.axvline(100.0, color="#64748B", ls="--", lw=0.95, zorder=1)
        t_slo2 = ax2.text(104.0, 0.22, "100 ms SLO", fontsize=6.9, color="#475569", ha="left", va="bottom", bbox=WHITE_PILL)
        tag_regular(t_slo2)

        for k in keys_4b:
            r = d4b[k]
            x, y = r["itl_ms"]["p99"], r["goodput_rps"]
            is_hero = k == "GuardTune"
            sz = 140 if is_hero else 58
            col = COLORS[k]
            ax2.scatter(
                x, y, s=sz, marker=MARKERS[k], facecolor=col,
                edgecolor="#0F172A" if is_hero else paired_edge(col),
                linewidths=1.0 if is_hero else 0.8, zorder=5 if is_hero else 4,
            )
            dx, dy, ha, va = off_4b[k]
            lbl = f"GuardTune (Strictly Dominant)\n{y:.3f} req/s (2.37× HRRN)" if is_hero else k
            if k == "Fixed HRRN":
                lbl = f"Fixed HRRN\n(776 ms, {y:.3f} req/s)"
            t = ax2.annotate(
                lbl, xy=(x, y), xytext=(dx, dy), textcoords="offset points",
                ha=ha, va=va, fontsize=7.0 if not is_hero else 7.3,
                color=paired_edge(col) if is_hero else INK,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.7, alpha=0.82),
                zorder=6,
            )
            tag_bold(t) if is_hero else tag_regular(t)

        # Highlight strict dominance box from GuardTune
        gx, gy = d4b["GuardTune"]["itl_ms"]["p99"], d4b["GuardTune"]["goodput_rps"]
        ax2.axhline(gy, color=COLORS["GuardTune"], ls=":", lw=0.85, alpha=0.55, zorder=1)
        ax2.axvline(gx, color=COLORS["GuardTune"], ls=":", lw=0.85, alpha=0.55, zorder=1)

        ax2.set_xlim(92, 950)
        ax2.set_xticks([100, 150, 200, 300, 500, 800])
        ax2.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
        ax2.set_ylim(0.20, 0.74)
        ax2.set_xlabel("Decode Tail Latency: ITL P99 (ms ↓, log scale)")
        ax2.set_ylabel("Effective Goodput (SLO-Compliant req/s ↑)")
        clean_axes(ax2, "both")
        ax2.set_title("(b)  Qwen3-4B: Strict Pareto Dominance (7-Way)", loc="left", pad=6, fontweight="bold", color=INK)

        fig.subplots_adjust(left=0.075, right=0.985, top=0.89, bottom=0.155)
        save_both(fig, "fig9_pd_goodput_pareto")


def make_fig10_pd_quantiles():
    d06 = PD_JSON["pd_06b_toolagent"]
    order = [
        "Naive LLM",
        "Online BO",
        "GPTuner",
        "Contextual Bandit",
        "Multi-Knob Rule",
        "Fixed HRRN",
        "GuardTune (GPT-6.2-Sol)",
        "GuardTune (DS-Flash)",
    ]
    labels = [
        "Naive LLM",
        "Online BO",
        "GPTuner",
        "Contextual Bandit",
        "Multi-Knob Rule",
        "Fixed HRRN",
        "GuardTune (GPT-6.2)",
        "GuardTune (DS-Flash)",
    ]
    y = np.arange(len(order))

    with paper_style(font="serif", font_size=8.5):
        fig = new_figure(width_mm=183, height_mm=84)
        gs = GridSpec(1, 2, figure=fig, wspace=0.10)
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)

        # ---- Panel (a): Prefill TTFT Quantiles (s, log scale) ----
        for i, k in enumerate(order):
            tt = d06[k]["ttft_ms"]
            p50, p90, p95, p99 = tt["p50"]/1000.0, tt["p90"]/1000.0, tt["p95"]/1000.0, tt["p99"]/1000.0
            col = COLORS[k]
            edge = paired_edge(col)
            lw = 2.6 if k.startswith("GuardTune") else 2.0
            ax1.hlines(i, p50, p99, color=col, lw=lw, alpha=0.85, zorder=3)
            ax1.scatter(p50, i, s=28, color="white", edgecolor=edge, lw=1.2, zorder=4)
            ax1.scatter(p90, i, s=26, marker="|", color=edge, lw=1.4, zorder=4)
            ax1.scatter(p95, i, s=26, marker="s", color=col, edgecolor=edge, lw=0.7, zorder=4)
            ax1.scatter(p99, i, s=34, marker="D", color=edge, edgecolor="white", lw=0.5, zorder=5)
            t = ax1.text(p99 * 1.12, i, f"{p99:.1f}s", va="center", ha="left", fontsize=7.1,
                         color=edge if k.startswith("GuardTune") else INK)
            tag_bold(t) if k.startswith("GuardTune") else tag_regular(t)

        ax1.set_xscale("log")
        ax1.set_xlim(0.45, 115)
        ax1.set_xticks([0.5, 1, 2, 5, 10, 20, 50])
        ax1.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
        ax1.set_yticks(y, labels)
        ax1.set_xlabel("Prefill Latency: TTFT Quantiles p50 → p99 (s ↓, log)")
        clean_axes(ax1, "x")
        ax1.set_title("(a)  Prefill Side (TTFT Distribution)", loc="left", pad=6, fontweight="bold", color=INK)

        # ---- Panel (b): Decode TPOT Quantiles (ms, log scale) ----
        ax2.axvline(100.0, color="#64748B", ls="--", lw=0.95, zorder=2)
        t_slo = ax2.text(105.0, 0.35, "100 ms\nSLO", fontsize=6.8, color="#475569", ha="left", va="center", bbox=WHITE_PILL)
        tag_regular(t_slo)

        for i, k in enumerate(order):
            tp = d06[k]["tpot_ms"]
            p50, p90, p95, p99 = max(1.0, tp["p50"]), tp["p90"], tp["p95"], tp["p99"]
            col = COLORS[k]
            edge = paired_edge(col)
            lw = 2.6 if k.startswith("GuardTune") else 2.0
            ax2.hlines(i, p50, p99, color=col, lw=lw, alpha=0.85, zorder=3)
            ax2.scatter(p50, i, s=28, color="white", edgecolor=edge, lw=1.2, zorder=4)
            ax2.scatter(p90, i, s=26, marker="|", color=edge, lw=1.4, zorder=4)
            ax2.scatter(p95, i, s=26, marker="s", color=col, edgecolor=edge, lw=0.7, zorder=4)
            ax2.scatter(p99, i, s=34, marker="D", color=edge, edgecolor="white", lw=0.5, zorder=5)
            t = ax2.text(p99 * 1.10, i, f"{p99:.0f} ms", va="center", ha="left", fontsize=7.1,
                         color=edge if k.startswith("GuardTune") else INK)
            tag_bold(t) if k.startswith("GuardTune") else tag_regular(t)

        ax2.set_xscale("log")
        ax2.set_xlim(10, 950)
        ax2.set_xticks([15, 30, 60, 100, 200, 400, 600])
        ax2.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
        ax2.set_xlabel("Decode Latency: TPOT Quantiles p50 → p99 (ms ↓, log)")
        clean_axes(ax2, "x")
        plt.setp(ax2.get_yticklabels(), visible=False)
        ax2.tick_params(axis="y", length=0)
        ax2.set_title("(b)  Decode Side (TPOT Distribution)", loc="left", pad=6, fontweight="bold", color=INK)

        for tick, k in zip(ax1.get_yticklabels(), order):
            if k.startswith("GuardTune"):
                tick.set_color(paired_edge(COLORS[k]))

        handles = [
            Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=INK, markersize=5.2, label="p50"),
            Line2D([0], [0], marker="|", color="none", markeredgecolor=INK, markersize=7.0, markeredgewidth=1.4, label="p90"),
            Line2D([0], [0], marker="s", color="none", markerfacecolor=INK, markeredgecolor=INK, markersize=4.8, label="p95"),
            Line2D([0], [0], marker="D", color="none", markerfacecolor=INK, markeredgecolor="white", markersize=5.4, label="p99"),
        ]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.60, 0.995), ncol=4, frameon=False, fontsize=7.8)

        fig.subplots_adjust(left=0.225, right=0.985, top=0.84, bottom=0.16)
        save_both(fig, "fig10_pd_quantile_profile")


if __name__ == "__main__":
    make_fig9_pareto()
    make_fig10_pd_quantiles()
