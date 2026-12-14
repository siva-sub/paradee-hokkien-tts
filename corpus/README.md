# Hokkien training corpus (texts + manifests)

- `corpus_texts.jsonl` — 8,349 training sentences for the reference voice (`hk_ref`):
  `{id, text, ipa}`. IPA is the tone-first tokenization used by the model
  (see `hokkien_g2p.py`).
- `bench_texts.jsonl` — 125 bench sentences: `eval000–024` = MERaLiON Hokkien card
  eval sentences; `held000–099` = held-out corpus sentences never trained on.
- `corpus_manifest.jsonl` — all 13,349 rows: `{id, voice, text, ipa, seconds, split}`
  for `hk_ref` (8,349), `hk_design_f` (2,500), `hk_design_m` (2,500).

Audio is OmniVoice-generated (not included; regenerate with `RECIPE.md` §2.3 or use the
Modal volume `paradee-tamil-data`). Design corpora use the first 2,500 `corpus_texts`
sentences with `instruct="female, young adult"` / `"male, young adult"`.
