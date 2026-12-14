# Singapore Hokkien TTS — bench comparison

Bench: MERaLiON Hokkien card eval (25 sentences) + 100 held-out corpus sentences.
Judge: MERaLiON-3-3B-ASR (character error rate, lower is better).

| System | eval25 CER | held100 CER | overall CER |
|---|---:|---:|---:|
| OmniVoice teacher (MERaLiON, cloned ref) | 0.2889 | 0.1995 | 0.2174 |
| Paradee-Hokkien student (ours, 8.1 MB int8 ONNX) | 0.3727 | 0.1997 | 0.2343 |
| Kokoro-Hokkien teacher (kikiri StyleTTS2, 8.3k utts) | 0.5968 | 0.3886 | 0.4303 |

Per-sentence details: `comparison_hokkien/results_*.json`.
