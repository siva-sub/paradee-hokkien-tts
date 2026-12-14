# Paradee-Hokkien — learnings & post-mortems

What we learned building a Singapore Hokkien TTS student from scratch (OmniVoice
teacher → Kokoro teacher → 8 MB Paradee student), written so the next port does
not repeat our mistakes. Recipe: [RECIPE.md](RECIPE.md). Plan: [HOKKIEN_PLAN.md](HOKKIEN_PLAN.md).

## TL;DR — the ten things that mattered

1. **The teacher-generation model is not the distillation teacher.** OmniVoice
   Hokkien is a 2.7 GB diffusion-LM with no phoneme durations/F0 to dump. Paradee
   needs a Kokoro-shaped teacher. So: OmniVoice → corpus → Kokoro fine-tune
   (kikiri StyleTTS2) → *then* Paradee. The extra stage is the whole trick.
2. **Get the phonology space before the tokens.** A written tone table is not a
   token design. Ours went through three iterations (after → before → before +
   zh-init) before tones actually moved.
3. **Tone tokens must be seen before the vowel frames they colour.** The predictor
   is causal (LSTM over expanded frames). Tone token after the nucleus gave
   *byte-identical* F0 for tones 3/5/7; moving the token before the nucleus made
   them differ. Same lesson applies to any suprasegmental token.
4. **Gap-id tokens start untrained.** English Kokoro’s extra rows are placeholders;
   at fine-tune LR they barely move (cosine 1.000, distance 0.01 vs base).
   Initialise them from a trained model (`Kokoro-82M-v1.1-zh`), give distinct
   donors to distinct tones, and raise `bert_lr` to 1e-4.
5. **Kokoro checkpoints have two naming conventions.** `weight_g/weight_v`
   (legacy) vs `parametrizations.weight.original0/1` (new). A `strict=False`
   loader silently leaves most convs random → flat noise or NaN. Rename and
   assert, and always do a sanity render after conversion.
6. **The real regen trap is patch ordering, not maths.** A standard-language
   patcher re-ran before regen reverted the teacher loader; the whole corpus was
   re-rendered by the *Tamil* teacher and the student learned gibberish
   (CER 0.93). Verify what your regen actually loads; keep an idempotency marker.
7. **Early decoder explosions → NaN.** The English base with zero new data can
   output |y|≈855 on some batches; one bad batch poisons discriminator weights.
   Skip non-finite / |y_rec|>10 batches, clip grads, seed the loop. After ~260
   steps the model adapts and no skips occur.
8. **A teacher can be worse than its own student on ASR.** Our Kokoro teacher
   CER 0.430 overall, the distilled 8 MB student 0.234 — cleaner durations and
   decoder regularisation. Always bench both.
9. **ASR judging of 1–2-syllable minimal pairs is noise.** Short tone clips came
   back as English/other-language hallucinations. Use acoustic F0 dispersion +
   duration for tone gates, ASR for longer utterances.
10. **Design voices are a multi-voice cheat code.** OmniVoice voice *design*
    (`female/male, young adult`) produced intelligible Hokkien (CER 0.11–0.22)
    without another real speaker. Design → teacher → voicepack → MV rows worked.

---

## 1. Phonology and G2P

### 1.1 What had to be modelled
- 22 initials, 100 finals, 7 tones (1,2,3,4,5,7,8), nasalized vowels (`ã ẽ ĩ ɔ̃ ũ`),
  apical `ɿ`, codas `-m -n -ng -p -t -k -h`, tone sandhi.
- **Singapore ≠ Taiwan defaults**: `ing→eng` shift, no literary/vernacular split
  (one vernacular reading per character; big simplification), 我 pronounced
  differently, Malay/English loans.
- Source of truth for readings: MoE *Dictionary of Frequently-Used Taiwan Minnan*
  (`g0v/moedict-data-twblg`, CC BY-SA 4.0): 14,489 entries, 16,502 word / 4,316
  char forms after OpenCC s2t aliases. Heteronym policy that worked:
  `白 > unmarked > 俗 > 替 > 文`; take only the first `/` alternative.

### 1.2 Tone sandhi: we measured, then chose not to hand-code it
- Hand-rule temptation: the SG tone table gives citation→sandhi (1:44→22, 5:24→21,
  2:42→24, 3:21→42, 7:22→21, checked 4/8). But our G1 clips (詩死四時是 + 薛蝕,
  alone vs before 好) gave F0 contours too noisy from single tokens (octave errors
  on tones 2/3/7) to fit rules confidently.
- Decision: **emit citation tones and let the contextual predictor learn sandhi**
  (Kokoro-zh precedent). Evidence after training: non-final contours of tone 1 and
  tone 7 converge in the teacher, matching their shared 22 sandhi — so it was
  learnable from ~8 h of data without hard-coding.
- Revisit only if tone pairs in non-final carrier position fail the gate.

### 1.3 Tone-token placement — the biggest single modelling lesson
Three iterations, same data:
| iteration | token order | result |
|---|---|---|
| v1 | after nucleus (`ɕi1`) | tones 3/5/7 byte-identical predictions; no measurable tone contrasts |
| v2 | before nucleus (`ɕ1i`) + zh-init rows | tones differ; contours still weak at stage2 epoch 1 |
| v3 | before nucleus + zh-init + `bert_lr=1e-4` | tone-direction ordering visible (四 lowest onset), student/min-pair evidence |

Root cause of v1: `predictor.lstm` is causal over expanded frames; the toned
vowel’s frames are predicted before the trailing tone token exists.
Palatal initials (`tsi/tshi/si/ji`) need the tone between consonant and `i`
(`ɕ1i`, not `ɕi1`): handled in `parse_poj_parts`.

### 1.4 Known G2P limitations in the released tokenizer
Measured on the corpus (108,095 syllables) and bench (1,584 syllables):
1. **`C+ng` syllabic rhymes** (`sng` 酸, `thng` 湯, `pn̄g` 飯, `mn̂g` 門, `tn̂g` 長,
   `hng` 園, `tsng` 庄 …) are emitted as literal tokens `n g` instead of `ŋ`
   — **2.9% of corpus syllables, 41/125 bench sentences**. The published
   weights were trained with that tokenisation and still reach 0.20 held-100 CER
   (e.g. 飯 `pn̄g` → `p n g` is decoded correctly by ASR), so the model absorbed
   the spelling acoustically; the *notation* is non-canonical.
2. **Palatal `-ing` syllables** (`tsîng` 情, `tshing` 清, …) matched the `tsi`
   initial and skipped the SG `ing→eng` shift — **0.35% of syllables, 8 bench
   syllables**. Same status: training-consistent, notation wrong.

**Do not change the tokenizer for the published weights** — the model expects the
trained tokenisation. For a future retrain, fix the parser first:
- in `parse_poj_syllable` / `parse_poj_parts`: if remainder after initial is
  exactly `ng`, treat it as the syllabic velar rhyme `ŋ` (`mŋ̍`, `sŋ̍`, …); for
  `tsi/tshi/si/ji` + `ng`, emit `tɕeŋ/tɕʰeŋ/ɕeŋ` (SG shift) or `tɕiŋ/…` (TW), and
  apply SG `i→e` inside the palatal initial before the `ŋ` coda;
- add the affected forms to a regression test and re-run coverage.
The shipped `hokkien_g2p.py` is the pre-fix version *on purpose* so inference
matches training.

### 1.5 Lexicon engineering notes
- OpenCC s2t aliases + original-first lookup (converting first produced rare
  variants like 才→纔 and broke lookups).
- Moedict heteronyms: prefer 白; strip `/` alternatives; `trs` macron = tone **7**
  in Tai-lo (not 1); vertical line above = tone 8; checked syllables w/o mark = 4.
- Longest-word segmentation with SG exceptions (佗位, 怹, 囡仔, 歹勢, 食飽未,
  老君, 炒粿条, suka, kopi, angmoh, 着/著, 薛, 嗎, 濕, 湊, 為, 才/纔 …).
- Coverage gate before generation: eval-25 went 11/25 → 24/25 → 25/25 after
  OpenCC, tone-mark fixes, and exception entries. Never alias unknown characters
  — that is how distinct phonemes get silently merged.

## 2. Teacher construction (OmniVoice → Kokoro)

- **OmniVoice facts that shaped the plan:** 2.7 GB Qwen3-0.6B diffusion-LM +
  Higgs tokenizer; Hanzi input; `language="nan"`; cloning via 3–8 s ref;
  also voice design. No duration/F0 intermediates → cannot feed Paradee directly.
- **Reference voice:** the MERaLiON repo ships one 7.6 s native SG Hokkien clip;
  clone CER 0.37 raw / 0.30 excluding one 4-char ASR blow-up (card: 0.31).
- **Design probe:** `instruct="female, young adult"` / `"male, young adult"`
  produced intelligible Hokkien (CER 0.11–0.22) — enough to build extra voices.
  The design voices transfer timbre + reading style, not a real person.
- **Corpus:** 8,349 Hanzi sentences (template + SG particles + loans; Wikipedia
  attempts yielded nothing usable), 7.91 h, 42×200-row shards. QC sample-1200
  mean CER 0.2012; drop CER>0.45 → 62 dropped, 8,287 kept. Duration/outlier
  scans: 0 bad, 0 silent, peak<0.99; mel caches finite (max 3.92).
- **Kokoro fine-tune (kikiri-tts):** en base → `parametrizations` rename (89 convs)
  → zh-init gap rows → `bert_lr=1e-4` → Stage 1 (bs 4, 3 ep, 7,873 train /
  414 val) → Stage 2 (bs 4, 5 ep cfg; 3 completed; joint epoch 4 OOM on 22 GB) →
  extract voicepack from Stage-1 `first_stage.pth` + Stage-2 `epoch_2nd_00002.pth`.
  `first_stage.pth` is the right style encoder; using a stale `epoch_1st_*` from a
  different run made CER jump 0.39→0.44 in an intermediate snapshot.
- **Pairing trap:** `hokkien_extract` originally sorted `epoch_1st_*` and picked
  the last, which after a re-run belonged to the *previous* training run. Use
  `first_stage.pth` (current run) or match by mtime; verify with the check render
  and `hk_diag_tone`.
- **OOM on joint epoch:** same as Maya/Rasa180. Save every epoch, extract
  pre-joint; do not treat the OOM as failure.
- **`train_second.py` resumes only from Stage 1** (it resets `start_epoch=0`).
  For interrupted Stage-2, either re-run Stage 2 from Stage 1 (fast for 8k rows)
  or patch the resume path; Stage-1 resume via `pretrained_model=<epoch_1st_N>`
  worked (`--resume1`).
- **Guard patch** (idempotent, `hk_patch_guard` on `train_first.py`):
  `torch.manual_seed(1234)`, skip non-finite loss / `|y_rec|>10` batches, clip
  grads 5.0. Without it, NaN appeared at step 10–60 depending on batch order;
  the first explosive batch (max 855, then 23,292) happened within the first 300
  steps. After the model warms up: zero skips.
- **Data prep pitfalls:** numeric speaker ids (`0`) required by meldataset;
  `monotonic_align` must be pip-installed from the cloned repo (namespace package
  shadows otherwise); mel-cache dataloader patch needs the same `(log(1e-5+m)-(-4))/4`
  and ±5000-sample pad as `preprocess`.

## 3. Distillation (Paradee student)

- **Dump** (`scripts/15_gen_teacher_hokkien.py`): teacher intermediates
  `ids/dur/pred_dur/d/t_en/F0/N/audio`, 200 rows/shard, 8,349 rows → 42 shards.
  Note the dump writes `audio` from the teacher decoder directly; **regen is
  mandatory** for a device-canonical target.
- **Regen** (`11_regen_gpu.py`, 4×L4, ~25× RT): must load the *same* Hokkien
  teacher. We added `HK_TEACHER_CFG/MODEL/VOICE` env overrides in the HK `common.py`
  loader so design-voice shards can be re-rendered with their own teacher.
- **Patch ordering** (the most expensive bug of the project):
  `ensure_paradee_mv()` runs `patch_paradee.py` (Tamil) then `patch_paradee_mv.py`;
  our HK patch had no Tamil marker, so the Tamil patcher replaced the HK loader
  before regen. Result: whole corpus rendered by the Tamil teacher; student CER
  0.93 with decoder DTW that looked acceptable (0.474) — audio probes also looked
  voiced, so only a text-matched ASR check exposed it. Fix: marker comment in the
  HK `load_teacher`, HK patch applied last, and verify one shard's ASR CER (~0.5)
  before training the decoder. The first garbled decoder chain was deleted and
  retrained (DTW 0.474 → 0.387 after fix).
- **Spaces are tokens** (id 16): the teacher shards contain space tokens between
  syllables; bench/ONNX inference must keep them. Removing them dropped held CER
  from 0.20 to 0.88 (wrong words, sane durations).
- **Stage hyperparameters that worked** (identical to Tamil, transferred cleanly):
  text 8k bs32; decoder A 50k bs16; GAN mel×10 5k bs8; GAN mel×3 5k bs8 `--shards 8`;
  vhead v2 `--fine-stft --harm-weight 2 --mod-weight 5 --trunk dec_A_gan3` 40k bs16;
  vhead-GAN 15k bs8 from `vh2_hk_full`. Final DTW 0.4625 (vhead-GAN), 0.4466 (MV3).
- **`train_vhead.py` flags:** `--trunk` = decoder checkpoint; `--init-from` =
  previous **vhead** checkpoint (asserts missing keys are only `out_*`). Passing a
  decoder checkpoint to `--init-from` fails loudly — good.
- **Normalisation:** `normalize_shards` after GPU regen (CUDA tensors break CPU
  collate/export).
- **Student results:** single voice overall CER 0.2343; it beats its Kokoro
  teacher (0.4303) and matches OmniVoice on held-out (0.1997 vs 0.1995).

## 4. Multi-voice (MV3)

- Design voices: 2,500 sents each, 2.01/2.04 h; kikiri 2+3 epochs
  (2,375 train / 125 val); teacher check renders 3.30/2.83 s; F0 probes 261 Hz /
  153 Hz → distinct genders.
- Per-voice dump + regen (13 shards each, 2.2 h) + normalize → 68 shards
  (42 ref + 13 + 13), rows tagged `voice=0/1/2`.
- Style tables: single voice is `(1,32)` text / `(1,16)` vhead; expand by copying
  row 0 with ±0.01 jitter. 1→3 worked; no need to retrain from scratch.
- MV3 training: text 8k (DTW 0.407), vhead 30k (0.4515), vhead-GAN 10k (0.4466).
- Results: `hk_ref` 0.2220 (better than single 0.2343), `hk_design_m` 0.2402,
  `hk_design_f` 0.2828. Voice F0s: 253 / 170 / 250 Hz; female design differs in
  timbre/reading, male is clearly apart.
- Export via `export_paradee_v1_2.py --voices hk_ref,hk_design_f,hk_design_m`
  with `--config config_hokkien_final.json` (must pass the extended vocab).

## 5. Measurement and evaluation

- **Bench design:** MERaLiON card eval-25 (in-distribution, from the teacher's
  own paper) + 100 held-out corpus sentences (IDs `held*`, excluded from training);
  judge MERaLiON-3-3B-ASR (open, Hokkien-aware) → character error rate.
  Report per-split; the two splits disagree (eval25 is harder for our model).
- **Reference numbers:** OmniVoice clone 0.2889/0.1995/0.2174; Kokoro teacher
  0.5968/0.3886/0.4303; student 0.3727/0.1997/0.2343; MV3 as above.
- **Patchy ASR on short clips:** single-token tone renders returned English or
  Burmese text. For tone gates measure F0 contours directly: teacher improved
  from flat contours (tone-after) to tone-dependent onsets; student shows
  measurable dispersion but less distinct than ideal — objective CER is the main
  gate, listening remains the final judge.
- **Acoustic probe** (`scripts/07_renderer_probe.py`): F0, periodicity, HNR,
  VUV, spectral flatness. Student F0 256 Hz / periodicity 0.68 / HNR 2.0 dB;
  teachers 261/153, 253/250/170 (MV3). Use it as a sanity check after every
  conversion — it caught the 42 s saturated-duration and flat-noise failures in
  the Tamil project and the wrong-teacher regen here.
- **Chart** (`scripts/16_hk_chart.py`): same-text comparisons only, own model
  highlighted, splits shown separately.

## 6. Licensing and release

- MERaLiON-OmniVoice-Hokkien-TTS: MERaLiON-3 Public Licence (MIT terms,
  acknowledgment, retain notices, mark modifications).
- Base OmniVoice weights: **CC-BY-NC**; Kokoro-82M Apache-2.0; kikiri/StyleTTS2
  Apache-2.0/MIT; Paradee Apache-2.0; MoE dictionary data CC BY-SA 4.0.
- Because training audio came from OmniVoice outputs, we released **weights
  (student, teacher, checkpoints) under CC BY-NC 4.0**, code Apache-2.0, lexicon
  CC BY-SA 4.0, with a `NOTICE` listing every upstream and what was modified.
  For commercial use: rebuild the teacher from licensed Hokkien speech or get
  legal review; do not assume the upstream MIT code terms cover the weights.
- Publish **teacher + checkpoints + recipe + learnings together** — a student
  ONNX alone is not reusable; with the teacher, voicepacks, full kikiri
  checkpoints, student stage checkpoints, configs and corpus texts, someone can
  resume, re-extract, re-render or re-distill without guessing.

## 7. Reuse checklist for another language

- [ ] Read the target language’s phonology (inventory, tones/sandhi, orthography)
      before designing tokens.
- [ ] Pick a teacher that generates the language *and* whose licence permits
      derivative use; check whether it can produce phoneme-aligned intermediates.
- [ ] Build G2P (dictionary + exceptions + coverage gate); test distinct phonemes
      never alias; decide suprasegmental token placement from causality.
- [ ] Generate ~8k sentences (~7–9 h), ASR-QC, hold out 100 in-distribution.
- [ ] Fine-tune Kokoro (kikiri): rename weight keys, zh-init new rows, raise
      bert_lr, guards, save every epoch, extract pre-joint on OOM, verify with
      check render + tone/probe.
- [ ] Dump → regen (verify teacher identity!) → normalize → Paradee stages.
- [ ] Multi-voice: design/clone voices → per-voice teacher → expand style rows →
      mixed shards → train → export with `--voices` and the extended config.
- [ ] Bench: in-distribution + standard eval, ASR judge, probes, paired splits;
      listen before publishing.
- [ ] Publish teacher, checkpoints, recipe, learnings, licence/attribution, and
      sample audio with absolute URLs.

## 8. References

- OmniVoice: Zhu et al., Interspeech 2026, arXiv:2604.00688
- Paradee: Mahendrakar, arXiv:2610.06817; Teacher-in-the-Loop follow-up (Zenodo 2026)
- StyleTTS2: Li et al.; Kokoro: hexgrad; kikiri-tts: semidark
- MERaLiON-OmniVoice-Hokkien-TTS card; MERaLiON-3-3B-ASR card (A*STAR I²R)
- MoE *Dictionary of Frequently-Used Taiwan Minnan* via g0v/moedict-data-twblg
- Our files: `HOKKIEN_PLAN.md`, `RECIPE.md`, `scripts/hokkien_g2p.py`,
  `scripts/15_gen_teacher_hokkien.py`, `modal_support/patch_paradee_hk.py`,
  `modal_app.py`, `comparison_hokkien/`
