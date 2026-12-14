# Paradee Tamil → Singapore Hokkien: porting plan

> Target: a Paradee-like tiny student (Kokoro-shaped halves, int8 ONNX)
> speaking **Singapore Hokkien**, distilled from
> [MERaLiON/MERaLiON-OmniVoice-Hokkien-TTS](https://huggingface.co/MERaLiON/MERaLiON-OmniVoice-Hokkien-TTS).
> This plan is grounded in the Tamil post-mortems (pseudo-label failure,
> conversion prefix bug, joint-epoch OOM, mel-cache dataloader) and in
> semidark's German Qwen→Kokoro precedent ([QWEN_TO_KOKORO.md](QWEN_TO_KOKORO.md)).

## 0. TL;DR — route decision

**Chosen route (the Maya-proper pattern, transplanted):**

```
MERaLiON-OmniVoice-Hokkien-TTS (Hanzi input, cloned native voices)
  → generate SG Hokkien corpus (Hanzi texts → wavs, ASR-QC'd)
  → Hanzi→POJ→IPA+tone G2P lexicon (MoE dictionary + SG exceptions)
  → kikiri StyleTTS2 fine-tune Kokoro (Stage 1 + Stage 2) = Kokoro-Hokkien teacher
  → gen_teacher dump (real intermediates, GPU regen, fixed seeds)
  → Paradee distill (single voice first, then multi-voice expansion)
  → export int8 ONNX + probe/CER/minimal-pair gates + publish
```

**Rejected: direct Paradee distillation from OmniVoice with pseudo-labels**
(student durations from another model + extracted F0). That is exactly our
withdrawn MV4 Maya attempt — unrecognizable renders. OmniVoice also has no
phoneme alignment/duration/F0 intermediates to dump (diffusion LM over Higgs
codec tokens, Hanzi character input). The Kokoro fine-tune route makes the
teacher Kokoro-shaped, after which the *proven* Paradee recipe applies
verbatim (`gen_teacher` → GPU regen → text/dec/vhead stages → MV expansion).

## 1. Teacher anatomy: MERaLiON-OmniVoice-Hokkien-TTS

| Item | Fact |
|---|---|
| Base | [k2-fsa/OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) (Qwen3-0.6B backbone, 612M) + Higgs Audio v2 tokenizer/decoder (~200M, bundled `audio_tokenizer/`, 769 MB) |
| Fine-tune | SFT + GRPO on Singapore Hokkien conversational data (MERaLiON team, A*STAR I²R) |
| Input | **Chinese characters** (汉字, incl. colloquial chars 佗/怹/囡仔 and Malay/English loanwords in Latin script, e.g. `suka`); `language="nan"` |
| Output | 24 kHz mono WAV |
| Voice cloning | `create_voice_clone_prompt(ref_audio, ref_text)` (3–8 s ref recommended; card uses 16 kHz mono ref) |
| Speed | OmniVoice RTF ≈0.025–0.09 (batch CLI `omnivoice-infer-batch`, JSONL test lists, FlashInfer optional) |
| Size | ~2.7 GB total (1.9 GB LLM safetensors + tokenizer) |
| Eval (card) | 25-sentence SG Hokkien bench: LangID (Hokkien vs Mandarin) **24/25**, WER **0.31** (MERaLiON-3-3B-ASR) / 0.33 (Qwen3.5-Omni judge), LLM-naturalness 8.40/10, DNSMOS 3.13 — best overall vs OmniVoice-original, CosyVoice3, Qwen3-TTS (mostly Mandarin!), CosyVoice cloud |
| License | MERaLiON-3 Public Licence: MIT terms for the fine-tune (retain notices, indicate modifications, acknowledgment on use). **Underlying OmniVoice weights are CC-BY-NC** and the Higgs tokenizer carries Boson terms — a distilled student trained on its outputs inherits NC risk: release non-commercially with full acknowledgments, or treat the student as a research artifact (see §7) |

Architecture notes (OmniVoice paper, arXiv:2604.00688, Interspeech 2026):
diffusion-LM-style **non-autoregressive** discrete diffusion over multi-codebook
acoustic tokens, random-masking training, LLM initialization, 581k-hour
multilingual pretraining (600+ languages incl. `nan`). Pronunciation control
exists via inline pinyin/phoneme markers (Chinese) — usable to pin polyphonic
characters during corpus generation QC.

## 2. Native voices inventory

- **Provided reference speaker** (repo `reference_audio/reference_audio.wav`):
  7.61 s, 16 kHz mono, transcript “OK，无问题，啊，然后伊就不时有打电话我咯，啊，我我我我感觉伊本是真正好诶人啦。”
  Probe: F0 median ≈229 Hz, periodicity 0.63 (real conversational speech) —
  a female-presenting native SG Hokkien speaker. This is the voice behind the
  card's demo samples (demo_001 F0 ≈206 Hz) and its single-speaker evaluation.
  **This is our Voice #1 target for cloning.**
- **No preset speaker roster** in the MERaLiON repo (cloning-only model);
  OmniVoice voice *design* (gender/age/pitch/style attributes) is trained on
  zh/en only and "may produce unstable results for some low-resource
  languages" (upstream docs) — design-mode Hokkien voices are a POC item, not
  a foundation.
- **Additional native refs (for multi-voice later):** candidates to evaluate
  in POC — (a) design-then-clone chain (design an en/zh persona, clone it
  speaking Hokkien; timbre transfers, accent may not), (b) Taiwanese Hokkien
  readers (LibriVox) — real Hokkien but TW accent/lexicon differs from SG,
  (c) MERaLiON demo/eval speakers if more refs ship in the repo/dataset.
  Singapore Hokkien ≠ Taiwanese Hokkien in some finals/tones and much
  colloquial lexicon (loanwords: *suka, kopi, angmoh…*) — prefer SG refs.

## 2A. Phonology space in full — inventory, common consonants, mappings

Syllable canon: **(C) V (C) + tone** — every syllable is onset + rhyme
(nucleus ± coda) + lexical tone; syllabic nasals `m`, `ng` can stand alone.
Sources: Singaporean Hokkien phonology (Wikipedia, Tâi-lô based),
DiffSinger Taiwanese phonetic system (1,468-syllable inventory), Kokoro-zh
vocab precedent. SG-specific deviations flagged ★.

### Initials (22, Tâi-lô spelling → IPA)

| Class | POJ/Tâi-lô | IPA | Notes |
|---|---|---|---|
| Nasal | m, n, ng | /m n ŋ/ | ng = ŋ |
| Plosive plain | p, t, k | /p t k/ | |
| | ts, tsi | /ts ~ tɕ/ | tsi = alveolo-palatal before i (祝 tsiok) |
| | (glottal) | /ʔ/ | zero onset before vowels; inherent in checked syllables |
| Plosive aspirated | ph, th, kh | /pʰ tʰ kʰ/ | aspiration contrastive — high-frequency initials |
| | tsh, tshi | /tsʰ ~ tɕʰ/ | |
| Voiced plosive | b, d, g | /b d g/ | d mostly literary/loan strata |
| | j, ji | /dz~ʑ, dʑi~ʑi/ | ★ fricatized in fast speech |
| Fricative | s, si, h | /s, ɕi, h/ | si = palatalised s before i |
| Approximant | l, w | /l w/ | y-glide lives inside finals (ia/io/iu) |

### Finals (100 types in the DiffSinger inventory; structure below)

- **Monophthongs:** i, ir (apical /ɿ/ after ts/s-type initials — 豬 tir),
  u, e, o, oo /ɔ/, a, plus mid central er /ə~ɤ/ (鍋 — distinct from apical ir).
- **Nasalized vowels** (Tâi-lô writes vowel+`nn`): inn /ĩ/, unn /ũ/,
  enn /ẽ/, onn /ɔ̃/, ann /ã/. Tokenise as single gap-id glyphs
  (ã ẽ ĩ ũ; ɔ̃ as ɔ+combining tilde if no precomposed slot) — decide at G2
  by hole budget (Kokoro 178 slots, ~64 holes — ample).
- **Diphthongs/triphthongs:** ai, ia (→ [iɛ] before nasal/stop codas), io,
  ua, ui, au, iu, ue; iau, uai.
- **Codas:** nasal -m -n -ng; checked -p -t -k -h. Coda identity is
  contrastive (minimal-pair gate material).
- **Syllabic nasals:** m (毋 m̄), ng (酸 sng).

### Tones (SG citation → sandhied non-final; from the SG Hokkien tone table)

| No. | Name | Citation | Sandhied (non-final) | Example |
|---:|---|---:|---:|---|
| 1 | im-piânn | 44 | **22** | si 詩 |
| 5 | iông-piânn | 24 | **21** | sî 時 |
| 2 | sióng-siann | 42 | **24** | sí 死 |
| 3 | im-khì | 21 | **42** | sì 四 |
| 7 | iông-khì | 22 | **21** | sī 是 |
| 4 | im-ji̍p (checked) | ʔ32 / ʔ4 | ʔ42 / ʔ4 | sih 薛 |
| 8 | iông-ji̍p (checked) | ʔ43 | ʔ21 (ʔ4 var.) | si̍h 蝕 |

Sandhi traps for token design: tones 5 and 7 **both** sandhi to 21
(neutralised non-finally); sandhied 1 (22) equals citation 7 contour.
Checked tones only in -p/-t/-k/-h syllables. Streaming the citation tone
number as a token and letting the predictor learn sandhi from context
(bert) vs emitting surface tones is the G1 measurement decision (§3.3).

### Common consonants (frequency grounding)

Dictionary type-counts are near-uniform (~79–81 syllable types per major
initial; 100 distinct finals; 1,468 syllables total in the DiffSinger
inventory) — that measures *inventory completeness*, not speech frequency.
Running-text corpora are gated (`twmht/…` manual approval,
`lianghsun/tw-hokkien-seed-text` manual — both requested/pending upstream).
From MERaLiON's own demo/eval sentences (SG colloquial register), the
workhorse syllables are function morphemes — 我 guá, 汝 lí, 伊 i, 咱 lán,
佗 tī/to, 無 bô, 有 ū, 毋 m̄, 是 sī, 食 tsia̍h, 真 chin, 會 ē, 來 lâi,
去 khì, 共 kā, 予 hō͘, 著 tio̍h, 著 tō — i.e. everyday speech is dominated
by nasals/liquids (l m n ng), plain plosives (p t k), h/s/ts and
vowel-initial syllables; aspirates and voiced obstruents are comparatively
rarer but contrastive. At G2, re-rank initials/finals from the actual
generated corpus transcripts and confirm every top-30 final has a token.

### SG-specific variation (must encode, don't import TW rules blindly)

- ★ **ing→eng shift:** SG realises /iŋ/ codas as [ɛŋ] (southern-Zhangzhou/
  Teochew influence; TW/Amoy keep [iŋ]). G2P for SG targets /eŋ/ where
  POJ/TW would give -ing — verify against teacher audio F0/formants at G1.
- ★ **No literary/vernacular split:** SG uses vernacular readings
  everywhere (years, phone numbers) → **one reading per character**,
  a major simplification vs TW G2P polyphony.
- ★ 我 (I/me) pronunciation differs from Amoy — lexicon exception to pin
  from teacher audio (G1 measurement), not from TW dictionaries.
- SG accent base is Quanzhou-leaning (Amoy prestige) over Zhangzhou;
  individual speakers vary (Tong'an/Anxi/Nan'an/Kinmen/Jinjiang/Longhai
  substrates) — the reference speaker defines our target accent.
- Loanword strata: Malay (*suka*, *kopi*, *angmoh*), English conjunctions/
  nouns nativised, particles la/lo, Jinjiang exclamatory honn (乎).
  Loanword G2P = explicit lexicon entries with Hokkien-adapted IPA.

### Mapping summary (POJ/Tâi-lô → student tokens)

| POJ part | IPA token(s) | Kokoro vocab status |
|---|---|---|
| p t k b d g m n ng s h l w | p t k b d g m n ŋ s h l w | already present |
| ph th kh | pʰ tʰ kʰ (p+h sequences or ʰ-token) | compose from existing chars |
| ts tsh | ts, tsʰ | t+s sequences, or ʧ ʧʰ single glyphs if in vocab |
| tsi tshi si | tɕi, tɕʰi, ɕi | ʧ/ʃ glyphs + i (verify at G2) |
| j ji | dʑ~ʑ, dʑi~ʑi | ʒ/dʒ glyphs in vocab |
| vowels i e a o ɔ u ə ɿ | same IPA chars | ɿ (apical), ə(er) may need gap ids |
| nasalized ã ẽ ĩ ɔ̃ ũ | single glyphs / vowel+̃ | gap ids (plan 5 slots) |
| codas m n ŋ p t k h | same consonant tokens | present |
| tones 1 2 3 4 5 7 8 | digit tokens after rhyme | gap ids (zh precedent: tones at ids 169–173) |

## 3. Text, orthography and G2P design (the hard part)

Hokkien has three writing systems in play: **Hanzi** (colloquial characters,
variable/variable spellings), **Pe̍h-ōe-jī (POJ)** and **Tâi-lô** (Romanization
with tone diacritics). The teacher consumes Hanzi; a Kokoro student consumes
IPA tokens. So the port needs a **Hanzi → POJ → IPA+tone** chain, used both to
label training audio and as the student's runtime G2P:

1. **Hanzi→POJ lexicon.** Bootstrap from the Taiwan Ministry of Education
   *Dictionary of Frequently-Used Taiwan Minnan* (教育部臺灣閩南語常用詞辭典 —
   open data with Hanzi↔POJ↔tone entries) and seed-text corpora
   (`lianghsun/tw-hokkien-seed-text`). Add a Singapore colloquial exception
   layer: 佗 (ti2), 怹 (in1/in3), 囡仔 (gin2-a2), 歹勢 (phai2-sè3), 食飽未 scaffolding,
   Malay/English loans (`suka`→su-ka2, `kopi`, `angmoh`…) with explicit readings.
   Polyphonic chars (e.g. 行, 長, 好) disambiguated by word-level lexicon
   entries (match longest word first, never char-by-char alone).
   SG vs TW reading differences to encode in the exception layer (verify
   against teacher audio in POC).
2. **POJ→IPA+tone.** Deterministic per-syllable mapping (initials p pʰ b
   t tʰ th k kʰ kh g h ts tʃ… SG variants, finals incl. nasalized vowels
   `aⁿ`-type, apical vowels, codas -p/-t/-k/-h/-m/-n/-ng). **Tone handling:**
   emit tone-number tokens after the rhyme (Kokoro-zh precedent: tones
   `'1'..'5'` at ids 169–173 in `hexgrad/Kokoro-82M-v1.1-zh`). Hokkien needs
   tones 1,2,3,4,5,7,8 → assign gap ids in the 178-slot vocab
   programmatically (enumerate holes; anticipate ≤10 extra tokens:
   7 tones + apical/nasalized units if not decomposable).
3. **Tone sandhi — DECIDED (G1 POC, 2026-12-12): citation tones as tokens,
   predictor learns sandhi from context.** G0 results: cloned-ref voice
   CER 0.37 raw / 0.30 excl. one 4-char outlier (card: 0.31); design voices
   also intelligible (CER 0.11–0.22). G1 measurement (tone set 詩死四時是
   + checked 薛蝕, alone vs before 好, autocorr F0): tones 1/5/8 show the
   expected non-final down-shifts; 2/3/7 single-token contours are too
   noisy (octave errors) to fit rules reliably. Decision follows the
   Kokoro-zh precedent (citation tone digits in, conditioned F0 out):
   hand-written surface-tone rules fitted to noisy measurements would be
   worse than learned ones. The §6 gate includes tone minimal pairs **in
   non-final carrier position** to verify sandhi is actually learned;
   revisit surface labels only if that gate fails.
4. **Runtime input for end users:** POJ/Tâi-lô text (tone-marked) → this G2P.
   Hanzi input at runtime would need the same lexicon stack — ship POJ first,
   Hanzi→POJ as the documented front-end where lexicon coverage allows.

Coverage gate: lexicon must cover ≥98% of characters in the generated corpus
texts; uncovered chars are logged and either added manually or the sentence
is dropped from training (never silently aliased — the merger lesson).

**G2 status (2026-12-13): done.** Lexicon built from MoE Minnan dictionary
(g0v/moedict-data-twblg: 16,502 words / 4,316 chars after OpenCC s2t
aliases + SG exceptions; heteronym preference 白 > unmarked > 俗 > 替 > 文).
G2P module: `scripts/hokkien_g2p.py` (Hanzi→POJ longest-match → IPA +
citation-tone digit tokens; SG ing→eng shift; strict unknown-char failure).
Audit: eval-25 coverage **25/25**, tone quintuple (si1/2/3/5/7) + checked
pair (sih4/sih8) all distinct. Vocab additions (14 gap-id tokens: tones
1/2/3/4/5/7/8, ã ẽ ĩ ũ, ɿ, ʑ, ɡ) in `configs/hokkien_vocab_additions.json`.
Note: Moedict Tai-lo macron = tone 7 (not 1); vertical-line mark = tone 8.

## 4. Corpus plan

- **Texts (Hanzi, conversational SG Hokkien):** seed with the card's 25 eval
  sentences + 12 demos (style reference), then generate ~12k sentences:
  LLM-written SG Hokkien dialogues (Qwen3.5-Omni-class model knows Hokkien —
  MERaLiON's card uses it as their Hokkien judge) in the semidark pattern
  (categories: greetings, hawker/food, directions, medical, family, market,
  transport…), each with the Hanzi text *kept* as generation input.
  Every generated sentence is round-tripped: teacher TTS → MERaLiON-3-3B-ASR
  transcription → char-CER vs input text; keep ≤30% (this also catches
  LLM-written non-Hokkien sentences: ASR/LangID will disagree).
- **Audio:** MERaLiON teacher with cloned ref voice (Voice #1), batched CLI,
  seeds recorded. QC filters from our pipeline: duration 1.5–30 s, peak
  normalise if >0.99, reject ASR-CER outliers, keep manifest (text, wav, seed).
- **Held-out bench:** adopt MERaLiON's published 25-sentence set as Bench-A
  (direct comparability with their table) + 100 held-out corpus sentences
  never trained on (Bench-B, paired-bootstrap like our Indic-Tiny chart).

## 5. Kokoro teacher fine-tune (kikiri, adapted from Tamil recipe)

Base choice, decided by a 1-epoch Stage-1 POC bake-off (G3):
`hexgrad/Kokoro-82M` (v1.0, proven by Tamil template) vs
`hexgrad/Kokoro-82M-v1.1-zh` (tone tokens already trained in bert embeddings;
vocab includes tone digits at high ids — but its PL-BERT is zh-oriented).
Whichever wins on Stage-1 mel + duration sanity becomes the teacher base.

Settings imported from Tamil post-mortems (all in `modal_app.py` already):
symbol patch from the *updated* config (assert 0 mismatches vs vocab incl.
tone tokens), numeric speaker ids, mel-cache dataloader patch, batch 4
(bs8/16 OOM), joint-epoch OOM fallback = extract from pre-joint checkpoint,
conversion prefix normalization (`module.` strip-then-add — the double-prefix
bug), render-duration sanity check after *every* conversion (expect ~seconds
per sentence, never 10×), CPU-canonical GPU regen with fixed seeds
(Teacher-in-the-Loop lesson: never train decoder on crops of full renders
with mismatched excitation).

Schedule per voice: Stage 1 (3 ep, bs4) → Stage 2 (5 ep planned, extract
from latest saved epoch_2nd; joint epochs only if memory allows at bs2)
→ `extract_voicepack.py` (style enc from Stage 1, predictor enc from
Stage 2) → reverse-convert → verify (probe + Bench-A CER vs OmniVoice
teacher + minimal-pair gate, §6).

## 5B. Execution log (14–15 Dec 2026)

- **G3 corpus:** 8,349 dialogues/templates (G2P-filtered from 9,000+); OmniVoice clone of
  native ref voice batch-gen at 1.24 sent/s → 7.91 h audio (42 shards); MERaLiON-ASR QC
  sample-1200 mean CER 0.2012, 62 dropped (CER>0.45) → **8,287 kept**; outlier scan
  (8,349 WAVs: 0 bad/silent/wrong-sr) clean.
- **G4 teacher (kikiri Kokoro-Hokkien):** 8,287 entries, 7,873 train / 414 val; mel cache
  patched; en base + zh-init gap rows; stage1 3 ep + stage2 5 ep (OOM at joint epoch-4
  transition → extracted pre-joint `epoch_2nd_00002`); check render 3.67 s. En-route
  post-mortems: legacy `weight_g/v`→`parametrizations` rename (89 convs, else silent
  random init); early y_rec explosion → NaN (guards: y_rec bound-skip, grad clip, seed);
  tone tokens after vowel gave byte-identical F0 for tones 3/5/7 → **tone-first G2P**
  (emitted before nucleus) + zh-init donors (tone7←2, tone8←3...); `first_stage.pth`
  pairing for voicepack extraction; `--trunk` not `--init-from` for vhead.
  Teacher gates: Bench CER eval25 0.6526 / held100 0.3949 / overall 0.4464 (vs
  OmniVoice clone eval25 0.37/0.30-excl-outlier, held ≥0.31 by construction).
- **G5 student (Paradee single-voice):** dump 8,349 → 42 shards (7.91 h); GPU regen 4×L4;
  text 8k (dur_mae 0.017 fr, f0_rmse 11.5 Hz), dec_A 50k (DTW 0.387), GAN10 5k (0.419),
  GAN3 5k (0.449), vhead 40k (0.466), vhead_gan 15k (DTW 0.4625); export fp32 34.8 MB +
  int8 8.1 MB. **Student Bench CER: eval25 0.3727, held100 0.1997, overall 0.2343**
  (better than teacher on same judge). Regeneration post-mortem: the standard Tamil
  patcher's idempotency marker was absent from the HK patch → it re-clobbered
  `load_teacher` to Tamil before regen, silently rendering the whole corpus with the
  Tamil teacher (student CER 0.93 → decoded random words). Fixed with a marker comment
  in the HK patcher + forced regen; the first garbled decoder chain was deleted and
  retrained (DTW 0.474 → 0.387). Also fixed bench id path: spaces are real tokens (id 16).
- **G6 multi-voice (done):** design voices validated in G0 (CER 0.11–0.22):
  `hk_design_f` ("female, young adult", 2,500 sents, 2.01 h), `hk_design_m`
  ("male, young adult", 2,500 sents, 2.04 h). Per-voice kikiri teachers
  (2+3 ep, 2,375 train / 125 val; check renders 3.30 s / 2.83 s; F0 probe
  261 Hz vs 153 Hz → distinct genders). Per-voice dumps (13 shards,
  2.22/2.25 h) → regen with own teacher via `HK_TEACHER_*` env → normalize
  → 68-shard MV set (42 ref + 13 + 13). Style tables expanded 1→3
  (`(1,32)→(3,32)`, `(1,16)→(3,16)`); MV3 text 8k (dur_mae 0.0118,
  f0_rmse 8.8 Hz, DTW 0.407); vhead 30k (0.4515) + vhead_gan 10k (0.4466).
  Export `paradee_hk1.4mv3` int8 8.49 MB + fp32 34.8 MB with `voice` input.
  **MV3 bench (same 125 sents, MERaLiON-3-3B-ASR):** `hk_ref` 0.3630/0.1867/
  **0.2220**; `hk_design_m` 0.3890/0.2030/**0.2402**; `hk_design_f`
  0.4821/0.2330/**0.2828**. Probes: ref 253 Hz, design_f 250 Hz, design_m
  170 Hz (male distinct; design female differs in timbre/reading).
  MV training slightly improves the reference voice over single-voice
  (0.222 vs 0.234 overall).
- **G7b teacher + checkpoints + recipe publishing (done 15 Dec 2026):**
  HF repo now 94 files / 10.01 GB: `teacher/{hk_ref,hk_design_f,hk_design_m}/`
  (KModel kmodel 327 MB + voicepack + config + check), `teacher_checkpoints/`
  (kikiri `first_stage.pth` 1.72 GB + `epoch_2nd_00002.pth` 1.04 GB + config +
  train.log per voice), `student_checkpoints/{single,mv3}/` (Paradee `last.pt`
  with optimizer state + logs), `corpus/` (8,349 train texts, 125 bench,
  13,349-row manifest with IPA/voice/seconds), `RECIPE.md`,
  `HOKKIEN_LEARNINGS.md`, `HOKKIEN_PLAN.md`, `teacher/README.md`,
  checkpoint READMEs. GitHub repo updated with RECIPE + LEARNINGS + corpus +
  links; all 21 HF links and GH local links verified.
  Discovered during this pass (documented, not retrained): G2P emits `n g` for
  `C+ng` syllabic rhymes (2.9% corpus, 41/125 bench sents) instead of `ŋ`, and
  palatal `-ing` skips SG shift (0.35%); model absorbs it acoustically (held-100
  CER 0.20 unchanged); fix described in HOKKIEN_LEARNINGS §1.4 for future retrain.
- **G7 publish (done 15 Dec 2026):**
  - HF: https://huggingface.co/sivasub987/paradee-hokkien-tts (42 files,
    163 MB; CC BY-NC 4.0 weights + attribution NOTICE; 11/11 audio embed URLs
    verified HTTP 200).
  - GitHub: https://github.com/siva-sub/paradee-hokkien-tts (code, docs,
    bench, samples, HF model card; weights on HF only).
  - Bench chart: `comparison/bench_hokkien.png` + `comparison_hokkien/`.
  - Authorship: Sivasubramanian Ramanathan.

## 6. Paradee port (student)

Identical machinery to Tamil MV180/MV4180 (already scripted):
`gen_teacher`-style dump from the Kokoro-Hokkien teacher (09-style loader
with the Hokkien config/model/pack, corrected-G2P flag = surface/citation
tone IPA per §3 decision), GPU regen (4×L4), tag voices,
single-voice stages (text 8k / decA 50k / GAN10 5k / GAM3 5k / vhead 40k /
vhead_gan 15k) → MV expansion per additional cloned voice
(expand tables, 8k/30k/10k) → `export_paradee_v1_2.py`-style export
(voice input for MV) → int8.
Student vocab = 178 slots (tone tokens at gap ids); student G2P shipped as
the POJ→IPA+tone module from §3 (same code path as training labels —
no train/serve skew, the alias lesson).

**Gates at every stage** (each has burned us before):
probe F0/timbre after every conversion; duration sanity (≈0.5–1.5× teacher
lengths, never 10×); shard-count asserts before training (linker race);
minimal-pair gate at teacher *and* student (tone pairs + coda contrasts
-p/-t/-k/-h, -m/-n/-ng, nasalized vowels — build the pair list from the
lexicon's minimal sets, not ad hoc); Bench-A/B CER with paired bootstrap
vs teacher (judge: MERaLiON-3-3B-ASR — open weights, Hokkien-aware; their
card's WER protocol includes a LangID penalty we should replicate:
Mandarin-sounding output = total failure regardless of CER).

## 7. Licence / IP gates

- MERaLiON-OmniVoice-Hokkien-TTS: MIT terms incl. acknowledgment, retain
  notices, indicate modifications. **Distilled student = Derivative Work** —
  ship with MERaLiON acknowledgment + licence text.
- OmniVoice base weights: **CC-BY-NC** (non-commercial). A student trained
  *on its outputs* is commercial-risky. Mitigations, in order of preference:
  (a) release as research/non-commercial artifact with full attribution
  (matches all our Tamil releases' posture), (b) parallel real-speech teacher
  from the TW corpus (gated agreement needed, TW accent differs),
  (c) legal review before any commercial use. Higgs tokenizer terms apply to
  the teacher only (student is pure Kokoro istftnet — no Higgs components).
- Voice cloning ethics: clone only the MERaLiON-provided reference speaker
  (provided for this use) and synthetic/design personas; no impersonation of
  private individuals. Document consent basis in the model card.

## 8. Milestones & cost estimates

| Gate | Work | Exit criterion | Est. GPU |
|---|---|---|---|
| G0 | Teacher POC: load MERaLiON model on Modal, clone ref voice, gen eval-25 + judge | Bench-A WER ≈ card (≤0.4), ref timbre confirmed by ear | ~1 h |
| G1 | Sandhi measurement (F0 contours on G0 audio) + voice-design probe (design→clone Hokkien) | SG sandhi rule table or citation-tone decision; ≥1 extra design voice intelligible or ruled out | ~1 h |
| G2 | Lexicon/G2P build (MoE dict + SG exceptions), coverage audit | ≥98% char coverage on corpus texts; minimal-pair IPA audit all distinct | CPU |
| G3 | Corpus gen (~12k sents, cloned voice) + ASR QC + kikiri Stage 1 bake-off (en-base vs zh-base) | Stage-1 mel <0.35, durations sane; base chosen | ~6 h |
| G4 | Stage 2 + voicepack + reverse-convert | Teacher Bench-A CER within 5 pts of OmniVoice teacher; minimal-pair gate pass (parity with teacher originals) | ~4 h/voice |
| G5 | Paradee single-voice distill | Student Bench-A/B CER within ~2 pts of Kokoro teacher; probe sane; **ear check** (the pseudo-label lesson) | ~4 h |
| G6 | MV expansion (+design/cloned voices) | Per-voice probes + gates | ~3 h/voice |
| G7 | Publish (HF+GH, samples with verified absolute URLs, licence texts) | Card checks pass (URL HEAD 200s, params exact) | — |

## 9. References

**Papers:** OmniVoice (Zhu et al., Interspeech 2026, arXiv:2604.00688) ·
Paradee (Mahendrakar, arXiv:2610.06817) + *Teacher-in-the-Loop* follow-up
(Zenodo 2026 — decoder stage-1 target determinism) · StyleTTS2 (Li et al.) ·
Kokoro (hexgrad) · MERaLiON-3-3B-ASR card (I²R A*STAR) ·
Singapore Hokkien tone-sandhi studies (ChinaXiv/Xinghua SG analysis as
adjacent-variety evidence; verify SG Hokkien rules empirically at G1).

**Code:** [k2-fsa/OmniVoice](https://github.com/k2-fsa/OmniVoice) ·
[semidark/kikiri-tts](https://github.com/semidark/kikiri-tts) +
[semidark/StyleTTS2](https://github.com/semidark/StyleTTS2) ·
[sahilmahendrakar/paradee](https://github.com/sahilmahendrakar/paradee) ·
[lianghsun/qwen3-tts-hokkien-setup](https://github.com/lianghsun/qwen3-tts-hokkien-setup) ·
[lianghsun/cosyvoice-hokkien-setup](https://github.com/lianghsun/cosyvoice-hokkien-setup) ·
[Archivoice/diffsinger-Taiwanese-phonetic-system](https://github.com/Archivoice/diffsinger-Taiwanese-phonetic-system) ·
this repo (`modal_app.py`, `scripts/09…`, [QWEN_TO_KOKORO.md](QWEN_TO_KOKORO.md)).

**Data/models:** MERaLiON-OmniVoice-Hokkien-TTS (MIT/MERaLiON-3 terms;
OmniVoice CC-BY-NC base) · MERaLiON-3-3B-ASR (judge) ·
`twmht/tw-mandarin-hokkien-asr-corpus` (gated, TW accent) ·
`lianghsun/tw-hokkien-seed-text` · MoE Taiwan Minnan dictionary (open data).
