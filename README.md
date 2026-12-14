# Paradee-Hokkien — 8 MB Singapore Hokkien TTS (Paradee port)

Code, docs, bench and samples for the Singapore Hokkien port of
[Paradee](https://github.com/sahilmahendrakar/paradee), distilled from a
Kokoro-Hokkien teacher trained on
[MERaLiON/MERaLiON-OmniVoice-Hokkien-TTS](https://huggingface.co/MERaLiON/MERaLiON-OmniVoice-Hokkien-TTS)
outputs.

**Model weights + samples live on Hugging Face:**
https://huggingface.co/sivasub987/paradee-hokkien-tts

## Result (125-sentence bench, MERaLiON-3-3B-ASR judge, CER ↓)

| System | eval-25 | held-100 | overall |
|---|---:|---:|---:|
| OmniVoice teacher (cloned native ref) | 0.2889 | 0.1995 | 0.2174 |
| **Paradee-Hokkien student (8.1 MB int8 ONNX)** | 0.3727 | 0.1997 | **0.2343** |
| Kokoro-Hokkien teacher (kikiri, 8.3k utts) | 0.5968 | 0.3886 | 0.4303 |

![bench](bench/bench_hokkien.png)

## What is here

- **[HOKKIEN_PLAN.md](HOKKIEN_PLAN.md)** — full plan + phonology space + execution log + post-mortems
- **`release_hk/`** layout (mirrored here): `inference.py` (ONNX CPU example), `hokkien_g2p.py`
  (Hanzi→POJ→IPA+tone, tone-before-nucleus, no eSpeak), `config_hokkien.json` (178+13 vocab),
  `lexicon/` (MoE Minnan dictionaries, CC BY-SA 4.0), `samples/`, `bench/`
- **`scripts/`** — `hokkien_g2p.py`, `15_gen_teacher_hokkien.py` (teacher dump),
  `16_hk_chart.py` (bench chart), `11_regen_gpu.py`, `07_renderer_probe.py`
- **`modal_app.py`** + **`modal_support/patch_paradee_hk.py`** — the full Modal pipeline
  (teacher POC, sandhi clips, corpus gen, ASR QC, kikiri fine-tune, dump, regen, MV
  expansion, export, release dump)
- **`bench/`** — chart, table, per-sentence results (`results_*.json`)

## Reproduce (Modal, volume `paradee-tamil-data`)

```bash
modal run modal_app.py --stage hokkien_poc            # G0 teacher POC
modal run modal_app.py --stage hokkien_gen            # 8,349 sents -> audio
modal run modal_app.py --stage hokkien_qc             # MERaLiON-ASR QC
modal run modal_app.py --stage hokkien_precompute     # kikiri prep + mel cache
modal run modal_app.py --stage kikiri_hokkien --epochs1 3 --epochs2 5
modal run modal_app.py --stage hokkien_extract --voice epoch_2nd_00002.pth
modal run modal_app.py --stage hk_gen_dump
modal run modal_app.py --stage regen_gpu --teacher-dir /data/teacher_hk
modal run modal_app.py --stage normalize_shards --teacher-dir /data/teacher_hk
modal run modal_app.py --stage hk_train_text --steps 8000
modal run modal_app.py --stage hk_train_decoder1 --steps 50000
modal run modal_app.py --stage hk_train_decoder_gan10 --steps 5000
modal run modal_app.py --stage hk_train_decoder_gan3 --steps 5000
modal run modal_app.py --stage hk_train_vhead --steps 40000
modal run modal_app.py --stage hk_train_vhead_gan --steps 15000
modal run modal_app.py --stage hk_export
modal run modal_app.py --stage hk_student_bench && modal run modal_app.py --stage hk_student_judge
# multi-voice: hk_design_gen (female/male) -> hk_design_finetune -> hk_design_dump
# -> hk_design_regen -> normalize_shards -> hk_mv3_prepare -> hk_expand_mv3
# -> hk_train_text_mv3 -> hk_train_vhead_mv3 -> hk_train_vhead_gan_mv3
# -> hk_export_mv3 -> hk_mv3_bench -> hk_mv3_judge
```

## Licence

Model weights: **CC BY-NC 4.0** (non-commercial; inherited from OmniVoice
outputs via MERaLiON). Code: Apache-2.0. Lexicon data: CC BY-SA 4.0 (MoE,
via g0v/moedict-data-twblg). See `NOTICE` and the Hugging Face model card.
