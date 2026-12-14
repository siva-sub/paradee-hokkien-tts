#!/usr/bin/env python3
"""Singapore Hokkien G2P: Hanzi -> POJ/Tai-lo -> IPA + tone-number tokens.

Built from the MoE Minnan dictionary (g0v/moedict-data-twblg, CC-BY-SA data
via Moedict) plus a Singapore colloquial exception layer. Design rules from
HOKKIEN_PLAN.md §2A/§3:

- one vernacular reading per character (SG has no literary/vernacular split)
- tone = separate digit token after the rhyme (Kokoro-zh precedent);
  citation tones (predictor learns sandhi from context)
- SG vowel shift: -ing finals realised /ɛŋ/ (ing/ik/ip/ih -> eng/ek/ep/eh)
- unknown characters are NEVER aliased/dropped silently in strict mode:
  g2p() returns None and records the character (the merger lesson)

Usage:
    python scripts/hokkien_g2p.py --audit
    python scripts/hokkien_g2p.py --text "你阿母煮的菜真好食"
    python scripts/hokkien_g2p.py --vocab-additions configs/hokkien_vocab_additions.json
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
import urllib.request
from pathlib import Path

_HERE = Path(__file__).resolve().parent
DATA_DIR = _HERE.parent / "data" / "hokkien"
if not DATA_DIR.exists():
    # release layout: hokkien_g2p.py next to lexicon/ (dict-twblg*.json)
    if (_HERE / "lexicon").exists():
        DATA_DIR = _HERE / "lexicon"
    elif _HERE.exists() and any(_HERE.glob("dict-twblg*.json")):
        DATA_DIR = _HERE
DICT_URLS = [
    "https://raw.githubusercontent.com/g0v/moedict-data-twblg/master/dict-twblg.json",
    "https://raw.githubusercontent.com/g0v/moedict-data-twblg/master/dict-twblg-ext.json",
]
CONFIG_URL = "https://huggingface.co/hexgrad/Kokoro-82M/resolve/main/config.json"

# Singapore colloquial exceptions: Hanzi word -> Tai-lo (tone diacritics).
# Seeded from MERaLiON demo/eval sentences; extend from teacher-audio audits.
SG_EXCEPTIONS = {
    "佗位": "tó-uī",
    "佗": "tó",
    "怹": "in",
    "囡仔": "gín-á",
    "歹勢": "phāi-sè",
    "阿母": "a-má",
    "食飽未": "tsia̍h-pá-bē",
    "食飽": "tsia̍h-pá",
    "呷": "giap",
    "讲古": "kóng-kóo",
    "老君": "ló-kun",
    "老君厝": "ló-kun-tshù",
    "炒粿条": "tshá-kué-tiâu",
    "红豆冰": "âng-tāu-ping",
    "牛车水": "gû-tshia-tsuí",
    "充电宝": "tshiong-tiān-pó",
    "suka": "su-ka",
    "kopi": "ko-pi",
    "angmoh": "âng-mô͘",
    "汝": "lí",
    "伊": "i",
    "咱": "lán",
    "毋": "m̄",
    "袂": "bē",
    "佇": "tī",
    "共": "kā",
    "予": "hō͘",
    "著": "tio̍h",
    "着": "tio̍h",
    "薛": "sih",
    "嗎": "mah",
    "濕": "sip",
    "湊": "tshàu",
    "為": "uī",
    "爲": "uī",
    "才": "tsâi",
    "纔": "tsâi",
    "无": "bô",
    "有": "ū",
    "真": "chin",
    "会": "ē",
    "來": "lâi",
    "來": "lâi",
    "去": "khì",
    "食": "tsia̍h",
    "讲": "kóng",
    "看": "khuàinn",
}

INITIALS = ["ph", "th", "kh", "tsh", "tshi", "tsi", "ts", "si", "ng",
            "p", "t", "k", "g", "b", "d", "j", "ji", "s", "h", "l", "m", "n", "w"]
INITIAL_IPA = {
    "p": "p", "ph": "pʰ", "b": "b", "t": "t", "th": "tʰ", "d": "d",
    "k": "k", "kh": "kʰ", "g": "ɡ", "h": "h", "s": "s", "si": "ɕi",
    "ts": "ts", "tsh": "tʃʰ", "tsi": "tɕi", "tshi": "tɕʰi",
    "j": "dʑ", "ji": "dʑi", "l": "l", "m": "m", "n": "n", "ng": "ŋ", "w": "w",
}
VOWELS = {"a", "e", "i", "o", "oo", "u"}
NASALIZED = {"a": "ã", "e": "ẽ", "i": "ĩ", "o": "ɔ̃", "oo": "ɔ̃", "u": "ũ"}
CODAS = ["ng", "m", "n", "p", "t", "k", "h"]
TONE_BY_MARK = {
    "̄": "7",  # macron (Tai-lo tone 7 in Moedict data; tone 1 is unmarked)
    "́": "2",  # acute
    "̀": "3",  # grave
    "̂": "5",  # circumflex
    "̇": "7",  # dot above
    "̣": "8",  # dot below (checked tone 8)
    "̍": "8",  # vertical line above (POJ tone 8 in Moedict data)
}


def _tone_of(syllable_nfd: str, base: str) -> str:
    marks = [c for c in syllable_nfd if unicodedata.combining(c)]
    for m in marks:
        if m in TONE_BY_MARK:
            return TONE_BY_MARK[m]
    # checked syllables (coda p/t/k/h) without mark = tone 4
    if base and base[-1] in "ptkh":
        return "4"
    return "1"


def parse_poj_syllable(syl: str, sg_shift_ing: bool = True):
    """POJ syllable (diacritic tone marks) -> (ipa_chars_without_tone, tone_digit)."""
    nfd = unicodedata.normalize("NFD", syl)
    # strip combining diacritics + the POJ 'o͘' (oo written o+U+0358) handling
    base = unicodedata.normalize("NFC", "".join(c for c in nfd if not unicodedata.combining(c)))
    base = base.replace("o͘", "oo").replace("O͘", "oo")
    tone = _tone_of(nfd, base)
    # initial (longest match)
    ini = ""
    for cand in INITIALS:
        if base.startswith(cand):
            ini = cand
            break
    rest = base[len(ini):]
    # syllabic nasals
    if rest == "" and ini in ("m", "ng"):
        return ("ṃ" if ini == "m" else "ŋ̩"), tone
    # nasalized vowel: rest ends nn with vowel nucleus before it
    nasalized = False
    if rest.endswith("nn") and rest[:-2] in VOWELS:
        nasalized = True
        nucleus, coda = rest[:-2], ""
    else:
        coda = ""
        for cod in ("ng", "m", "n", "p", "t", "k", "h"):
            if rest.endswith(cod) and len(rest) > len(cod):
                nucleus, coda = rest[:-len(cod)], cod
                break
        else:
            nucleus = rest
    # SG vowel shift: ing-family -> eng-family (nucleus i -> e before ŋ codas)
    if sg_shift_ing and nucleus == "i" and coda in ("ng", "k", "p", "h"):
        nucleus = "e"
    # nucleus -> IPA chars
    if nasalized:
        nuc_ipa = NASALIZED.get(nucleus, nucleus + "̃")
    elif nucleus == "ir":
        nuc_ipa = "ɿ"
    elif nucleus == "er":
        nuc_ipa = "ə"
    elif nucleus == "oo":
        nuc_ipa = "ɔ"
    else:
        nuc_ipa = nucleus  # literal vowel/diphthong letters are IPA-identical here
    coda_ipa = {"ng": "ŋ"}.get(coda, coda)
    ini_ipa = INITIAL_IPA.get(ini, ini)
    return ini_ipa + nuc_ipa + coda_ipa, tone


def parse_poj_parts(syl: str, sg_shift_ing: bool = True):
    """POJ syllable -> (initial_ipa, nucleus_ipa, coda_ipa, tone_digit).
    Syllabic nasals return nucleus='' (tone emitted after the nasal)."""
    full, tone = parse_poj_syllable(syl, sg_shift_ing)
    # recover initial by re-matching INITIAL_IPA prefixes (longest first)
    nfd = unicodedata.normalize("NFD", syl)
    base = unicodedata.normalize("NFC", "".join(c for c in nfd if not unicodedata.combining(c)))
    base = base.replace("o͘", "oo").replace("O͘", "oo")
    ini = ""
    for cand in INITIALS:
        if base.startswith(cand):
            ini = cand
            break
    ini_ipa = INITIAL_IPA.get(ini, ini)
    if base[len(ini):] == "" and ini in ("m", "ng"):
        return ini_ipa, "", "", tone
    rest_ipa = full[len(ini_ipa):]
    # split nucleus vs coda: coda is trailing consonant(s) from known set
    coda_ipa = ""
    for cod in ("ŋ", "m", "n", "p", "t", "k", "h"):
        if rest_ipa.endswith(cod) and len(rest_ipa) > len(cod):
            # nasalized-single-glyph nuclei end with combining tilde: not codas
            cand_nuc = rest_ipa[:-len(cod)]
            if cand_nuc and not cand_nuc.endswith("̃"):
                coda_ipa = cod
                rest_ipa = cand_nuc
            break
    if ini in ("si", "tsi", "tshi", "ji") and ini_ipa.endswith("i"):
        # palatal initials include the vowel i (ɕi/tɕi/...): tone goes
        # between consonant and i so it precedes the nucleus frames
        return ini_ipa[:-1], "i" + rest_ipa, coda_ipa, tone
    return ini_ipa, rest_ipa, coda_ipa, tone


def load_lexicon(data_dir: Path = DATA_DIR):
    """Download (if needed) and parse MoE Minnan dictionary JSON files.
    Returns (word_dict, char_dict): Hanzi -> list of POJ syllable strings."""
    data_dir.mkdir(parents=True, exist_ok=True)
    word_dict, char_dict = {}, {}
    for url in DICT_URLS:
        local = data_dir / url.rsplit("/", 1)[-1]
        if not local.exists():
            print(f"downloading {url} ...", flush=True)
            urllib.request.urlretrieve(url, local)
        entries = json.loads(local.read_text(encoding="utf-8"))
        for e in entries:
            title = e.get("title", "")
            if not title:
                continue
            _pref = {"白": 0, "": 1, "俗": 2, "替": 3, "文": 4}
            for het in sorted(e.get("heteronyms", []),
                              key=lambda h: _pref.get(h.get("reading") or "", 1)):
                trs = het.get("trs", "")
                if not trs:
                    continue
                # vernacular preference: skip heteronyms clearly marked literary-only
                # (reading field avoids 文白 markers in most entries; first wins otherwise)
                trs = " ".join(part.split("/")[0] for part in trs.split())
                target = char_dict if len(title) == 1 else word_dict
                target.setdefault(title, trs)
                break
    # Singapore exceptions override everything (word + components)
    for w, poj in SG_EXCEPTIONS.items():
        if len(w) == 1:
            char_dict[w] = poj
        else:
            word_dict[w] = poj
    # Simplified->Traditional key aliases via OpenCC (dictionary is Traditional;
    # MERaLiON/input texts mix Simplified). Adds lookup aliases, keeps originals.
    try:
        from opencc import OpenCC

        cc = OpenCC("s2t")
        for src, dst in ((word_dict, word_dict), (char_dict, char_dict)):
            for k in list(src.keys()):
                conv = cc.convert(k)
                if conv != k:
                    dst.setdefault(conv, src[k])
                    src.setdefault(k, src[k])
        # also map simplified forms of traditional keys
        inv = {}
        for k in list(char_dict.keys()):
            inv[cc.convert(k)] = char_dict[k]
        char_dict.update(inv)
        for k in list(word_dict.keys()):
            word_dict.setdefault(cc.convert(k), word_dict[k])
    except Exception as e:
        print(f"warning: OpenCC unavailable ({e}); simplified chars will miss")
    return word_dict, char_dict


class HokkienG2P:
    def __init__(self, word_dict=None, char_dict=None, sg_shift_ing: bool = True):
        if word_dict is None:
            word_dict, char_dict = load_lexicon()
        self.word, self.char = word_dict, char_dict
        self.sg_shift_ing = sg_shift_ing
        self.max_word = max((len(w) for w in word_dict), default=1)

    def _syllables_poj(self, text: str):
        """Greedy longest-match segmentation -> list of POJ syllables or None.
        Tries the original text first; only if some character is unknown does
        it retry on the OpenCC simplified->traditional conversion (avoids
        OpenCC introducing rare variants like 才->纔 breaking lookups)."""
        syls, unk = self._segment(text)
        if syls is not None:
            return syls, None
        try:
            from opencc import OpenCC

            if getattr(self, "_cc", None) is None:
                self._cc = OpenCC("s2t")
            conv = self._cc.convert(text)
            if conv != text:
                syls2, unk2 = self._segment(conv)
                if syls2 is not None:
                    return syls2, None
                return None, unk2
        except Exception:
            pass
        return None, unk

    def _segment(self, text: str):
        out, i, n = [], 0, len(text)
        while i < n:
            ch = text[i]
            if ch.isspace() or unicodedata.category(ch).startswith("P"):
                i += 1
                continue
            hit = None
            for L in range(min(self.max_word, n - i), 0, -1):
                w = text[i:i + L]
                if w in self.word:
                    hit = (w, self.word[w])
                    break
            if hit is None and ch in self.char:
                hit = (ch, self.char[ch])
            if hit is None and ch.isascii() and ch.isalnum():
                # Latin loanword chunk: consume alnum run as one syllable-ish unit
                j = i
                while j < n and text[j].isascii() and text[j].isalnum():
                    j += 1
                hit = (text[i:j], text[i:j])
                out.append(hit[1])
                i = j
                continue
            if hit is None:
                return None, ch
            out.extend(hit[1].replace("-", " ").split())
            i += len(hit[0])
        return out, None

    def g2p(self, text: str, strict: bool = True):
        """Hanzi text -> (ipa_string, syllables) or (None, unknown_char)."""
        syls, unknown = self._syllables_poj(text)
        if syls is None:
            return (None, unknown) if strict else ("", unknown)
        parts = []
        for s in syls:
            ini_ipa, nuc_ipa, coda_ipa, tone = parse_poj_parts(s, self.sg_shift_ing)
            # Tone token BEFORE nucleus: the predictor LSTM is causal over
            # expanded frames, so a trailing tone token arrives after the
            # vowel frames it should color (measured: tones 3/5/7 produced
            # identical F0). Tone-first lets duration/F0 prediction see it.
            if nuc_ipa:
                parts.append(ini_ipa + tone + nuc_ipa + coda_ipa)
            else:
                parts.append(ini_ipa + tone)
        return " ".join(parts), None


def vocab_additions(kokoro_config: dict):
    """Assign gap ids for IPA chars/tone digits missing from Kokoro vocab."""
    vocab = dict(kokoro_config["vocab"])
    used = set(vocab.values())
    needed = set()
    for chars in INITIAL_IPA.values():
        needed.update(chars)
    needed.update("ɿəãẽĩɔ̃ũʰʃʑŋʔ")
    needed.update("1234578")
    additions = {}
    nxt = 1
    for ch in sorted(needed):
        if ch in vocab:
            continue
        while nxt in used:
            nxt += 1
        vocab[ch] = nxt
        additions[ch] = nxt
        used.add(nxt)
        nxt += 1
    missing = [c for c in needed if c not in vocab]
    assert not missing, f"needed chars still missing from vocab: {missing}"
    return additions, vocab


EVAL25 = [
    "你阿母煮的菜真好食", "伊走了真紧", "这件代志真要紧", "我明仔载要去做工",
    "你为啥物毋来？", "按呢袂使", "囡仔佇外口咧耍", "怹已经食过饭矣",
    "我毋知影", "你佇佗位？", "找个时间共去呷杯咖啡讲古", "週末去超市買點物件，順便去公園",
    "毋通只顧做工，多飲水，較少熬夜", "你出门能顺便帮我把快递投进柜子里吗？",
    "我最近胃口袂好，想食點清淡个", "我个手机快毋着电矣，汝带充电宝无？",
    "下晡通常會落陣雨，出門記得帶雨傘，免著濕", "汝看那间店排队排恁长，味道一定好，咱袂是也去凑热闹？",
    "伊刚才突然肚痛真厉害，咱紧送佗去老君处看老君", "我头痛，老君几点来？",
    "我 suka 食炒粿条！", "阿婆，起来食药了！", "我打电话给你囡仔好无？",
    "你佗位有痛无？", "汝食飽未？",
]

MINIMAL_PAIRS = [
    ("诗", "死"), ("诗", "四"), ("诗", "時"), ("诗", "是"),
    ("死", "四"), ("时", "是"), ("薛", "蝕"),
    ("明", "賣"),  # ing-family control vs different final (sanity, not minimal)
]


def audit(g2p: HokkienG2P):
    print("=== eval25 coverage ===")
    ok = 0
    unknown_chars = {}
    for sent in EVAL25:
        ipa, unk = g2p.g2p(sent)
        if ipa is None:
            unknown_chars.setdefault(unk, []).append(sent)
            print(f"FAIL {sent}  unknown={unk}")
        else:
            ok += 1
            print(f"OK   {sent}\n     {ipa}")
    print(f"coverage: {ok}/{len(EVAL25)} sentences; unknown chars: {sorted(unknown_chars)}")
    print("\n=== tone-set readings (lexicon POJ -> IPA+tone) ===")
    for ch in "诗死四時是薛蝕明驚聰嬰猪鍋灶":
        poj = g2p.char.get(ch, "?")
        ipa, unk = g2p.g2p(ch)
        print(f"{ch}: POJ={poj} -> {ipa}")
    print("\n=== minimal pairs distinct? ===")
    for a, b in MINIMAL_PAIRS:
        ia, _ = g2p.g2p(a); ib, _ = g2p.g2p(b)
        print(f"{a} {ia}  vs  {b} {ib}  distinct={ia != ib and ia is not None}")
    print("\n=== SG shift check (ing family) ===")
    for w in ["明", "驚", "聰"]:
        print(w, g2p.g2p(w))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--text", help="single Hanzi sentence to convert")
    ap.add_argument("--vocab-additions", help="write additions JSON to this path")
    args = ap.parse_args()
    g2p = HokkienG2P()
    print(f"lexicon: {len(g2p.word)} words, {len(g2p.char)} chars")
    if args.vocab_additions:
        cfg_local = DATA_DIR / "kokoro_config.json"
        if not cfg_local.exists():
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(CONFIG_URL, cfg_local)
        cfg = json.loads(cfg_local.read_text(encoding="utf-8"))
        additions, vocab = vocab_additions(cfg)
        Path(args.vocab_additions).parent.mkdir(parents=True, exist_ok=True)
        Path(args.vocab_additions).write_text(
            json.dumps({"additions": additions, "vocab": vocab}, ensure_ascii=False, indent=1),
            encoding="utf-8")
        print(f"vocab additions ({len(additions)}): {additions}")
    if args.text:
        print(g2p.g2p(args.text))
    if args.audit or not (args.text or args.vocab_additions):
        audit(g2p)


if __name__ == "__main__":
    main()
