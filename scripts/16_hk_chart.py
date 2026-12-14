#!/usr/bin/env python3
"""Singapore Hokkien TTS comparison chart (Indic-Tiny-TTS style).

Systems on the same 125-sentence bench (MERaLiON card eval-25 + 100 held-out):
  * OmniVoice teacher (MERaLiON-OmniVoice-Hokkien-TTS, cloned native ref)
  * Kokoro-Hokkien teacher (kikiri StyleTTS2 fine-tune of Kokoro-82M, 8,287 utts)
  * Paradee-Hokkien student (8.1 MB int8 ONNX distill of the Kokoro teacher)
Judge: MERaLiON-3-3B-ASR (character error rate, lower is better).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DIR = ROOT / "comparison_hokkien"


def main() -> None:
    systems = [
        ("OmniVoice teacher\n(MERaLiON, cloned ref)", "results_omnivoice_clone.json", "#9e9e9e"),
        ("Kokoro-Hokkien teacher\n(kikiri StyleTTS2, 8.3k utts)", "results_kokoro_teacher.json", "#bdbdbd"),
        ("Paradee-Hokkien student\n(ours, 8.1 MB int8 ONNX)", "results_paradee_student.json", "#1565c0"),
    ]
    rows = []
    for label, fn, color in systems:
        d = json.loads((DIR / fn).read_text())
        short = label.split("\n")[0].replace(" teacher", "\nteacher").replace(" student", "\nstudent")
        rows.append({"label": label, "short": short, "color": color,
                     "eval25": d["eval25_cer"], "held100": d["held100_cer"], "overall": d["overall_cer"]})
    rows.sort(key=lambda r: r["overall"])
    labels = [r["label"] for r in rows]
    overall = [r["overall"] for r in rows]
    eval25 = [r["eval25"] for r in rows]
    held = [r["held100"] for r in rows]
    colors = [r["color"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    y = np.arange(len(rows))
    bars = ax.barh(y, overall, color=colors, height=0.62)
    for i, v in enumerate(overall):
        ax.text(v + 0.006, i, f"{v:.3f}", va="center", fontsize=10.5,
                color="#1565c0" if i == 0 else "#333", fontweight="bold" if i == 0 else "normal")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.set_xlim(0, max(overall) + 0.08)
    ax.set_xlabel("Character error rate (lower is better)", fontsize=10)
    ax.set_title("Hokkien TTS on the same 125-sentence bench", fontsize=12, loc="left", fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    ax2 = axes[1]
    x = np.arange(len(rows))
    w = 0.36
    ax2.bar(x - w / 2, eval25, width=w, color=colors, alpha=0.95, label="MERaLiON card eval (25)")
    ax2.bar(x + w / 2, held, width=w, color=colors, alpha=0.55, hatch="//", edgecolor="white", label="held-out corpus (100)")
    for i in range(len(rows)):
        ax2.text(x[i] - w / 2, eval25[i] + 0.008, f"{eval25[i]:.2f}", ha="center", fontsize=8.5)
        ax2.text(x[i] + w / 2, held[i] + 0.008, f"{held[i]:.2f}", ha="center", fontsize=8.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels([r["short"] for r in rows], fontsize=9)
    ax2.set_ylim(0, max(eval25) + 0.14)
    ax2.set_ylabel("CER", fontsize=10)
    ax2.set_title("In-distribution vs card eval split", fontsize=12, loc="left", fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=8.5, frameon=False, loc="upper left")
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)

    fig.text(0.01, 0.01,
             "Judge: MERaLiON-3-3B-ASR (character error rate). "
             "Bench: MERaLiON Hokkien card eval sentences + 100 held-out corpus sentences. "
             "Student: 8.1 MB int8 ONNX, distilled from the Kokoro-Hokkien teacher.",
             fontsize=7.8, color="#555")
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    out = ROOT / "comparison" / "bench_hokkien.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170)
    print("wrote", out)

    md = ["# Singapore Hokkien TTS — bench comparison", "",
          "Bench: MERaLiON Hokkien card eval (25 sentences) + 100 held-out corpus sentences.",
          "Judge: MERaLiON-3-3B-ASR (character error rate, lower is better).", "",
          "| System | eval25 CER | held100 CER | overall CER |", "|---|---:|---:|---:|"]
    for r in rows:
        md.append(f"| {r['label'].replace(chr(10), ' ')} | {r['eval25']:.4f} | {r['held100']:.4f} | {r['overall']:.4f} |")
    md += ["", "Per-sentence details: `comparison_hokkien/results_*.json`."]
    (DIR / "bench_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote", DIR / "bench_table.md")


if __name__ == "__main__":
    main()
