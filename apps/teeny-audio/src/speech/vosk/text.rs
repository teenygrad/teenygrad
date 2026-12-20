/*
 * Copyright (c) 2026 teenygrad (https://teenygrad.org).
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

//! Vosk TTS's text front end (`multistream_v1`), as `vosk-tts` 0.3.61 runs it: text to the
//! model's five id streams, and to ruBert's WordPiece tokens plus the word each phoneme belongs to.
//!
//! ```text
//! "Привет, мир!"  ->  words and punctuation  ->  phonemes per word (dictionary, else rules)
//! each phoneme: [phoneme, its punctuation, in quotes, last punctuation, last sentence punctuation]
//! ruBert: [CLS] привет , мир ! [SEP]  ->  one vector per word ([CLS] for `^`, [SEP] for `$`)
//! ```

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail};

/// Word -> stressed phonemes (`a0 b s t r a1 k`), read from the model's `dictionary`.
pub struct Dictionary {
    words: HashMap<String, String>,
}

impl Dictionary {
    /// Reads `word prob phonemes...` lines; of a word's pronunciations, the most probable (the
    /// first, on a tie) is kept.
    pub fn open(path: &Path) -> Result<Self> {
        let text =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Ok(Self::parse(&text))
    }

    pub fn parse(text: &str) -> Self {
        let mut words: HashMap<String, String> = HashMap::new();
        let mut probs: HashMap<String, f64> = HashMap::new();
        for line in text.lines() {
            let mut it = line.trim_start().splitn(3, char::is_whitespace);
            let (Some(word), Some(prob), Some(phonemes)) = (it.next(), it.next(), it.next()) else {
                continue;
            };
            let Ok(prob) = prob.parse::<f64>() else {
                continue;
            };
            if probs.get(word).copied().unwrap_or(0.0) < prob {
                words.insert(word.to_string(), phonemes.trim().to_string());
                probs.insert(word.to_string(), prob);
            }
        }
        Self { words }
    }

    pub fn get(&self, word: &str) -> Option<&str> {
        self.words.get(word).map(String::as_str)
    }

    pub fn len(&self) -> usize {
        self.words.len()
    }

    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }
}

/// `vosk_tts.g2p.convert`: a word (with `+` before stressed vowels) to phonemes by rule, for words
/// the dictionary lacks. Characters it has no rule for pass through unchanged.
pub fn rule_phonemes(word: &str) -> Vec<String> {
    const SOFT_LETTERS: &str = "яёюиье";
    const START_SYLLABLE: &str = "#ъьаяоёуюэеиы-";
    let soft_hard = |c: char| -> Option<&'static str> {
        Some(match c {
            'б' => "b",
            'в' => "v",
            'г' | 'Г' => "g",
            'д' => "d",
            'з' => "z",
            'к' => "k",
            'л' => "l",
            'м' => "m",
            'н' => "n",
            'п' => "p",
            'р' => "r",
            'с' => "s",
            'т' => "t",
            'ф' => "f",
            'х' => "h",
            _ => return None,
        })
    };
    let other = |c: char| -> Option<&'static str> {
        Some(match c {
            'ж' => "zh",
            'ц' => "c",
            'ч' => "ch",
            'ш' => "sh",
            'щ' => "sch",
            'й' => "j",
            _ => return None,
        })
    };
    let vowel = |c: char| -> Option<&'static str> {
        Some(match c {
            'а' | 'я' => "a",
            'у' | 'ю' => "u",
            'о' | 'ё' => "o",
            'э' | 'е' => "e",
            'и' => "i",
            'ы' => "y",
            _ => return None,
        })
    };

    // Stress marks: `+` makes the next character stressed.
    let mut phones: Vec<(String, u8, char)> = Vec::new(); // (phone, stress, original character)
    let mut stress = 0;
    for c in std::iter::once('#')
        .chain(word.chars())
        .chain(std::iter::once('#'))
    {
        if c == '+' {
            stress = 1;
        } else {
            phones.push((c.to_string(), stress, c));
            stress = 0;
        }
    }
    // Palatalize consonants before soft letters.
    for i in 0..phones.len().saturating_sub(1) {
        let c = phones[i].2;
        if let Some(p) = soft_hard(c) {
            let next = phones[i + 1].0.chars().next().unwrap_or(' ');
            let soft = phones[i + 1].0.chars().count() == 1 && SOFT_LETTERS.contains(next);
            phones[i] = (if soft { format!("{p}j") } else { p.to_string() }, 0, c);
        }
        if let Some(p) = other(c) {
            phones[i] = (p.to_string(), 0, c);
        }
    }
    // Vowels: a `j` before я ю е ё at a syllable start, then the vowel with its stress.
    let mut out = Vec::new();
    let mut prev = String::new();
    for (phone, stress, _) in &phones {
        let single = (phone.chars().count() == 1).then(|| phone.chars().next().unwrap());
        let prev_single = (prev.chars().count() == 1).then(|| prev.chars().next().unwrap());
        if prev_single.is_some_and(|p| START_SYLLABLE.contains(p))
            && single.is_some_and(|c| "яюеё".contains(c))
        {
            out.push("j".to_string());
        }
        match single.and_then(vowel) {
            Some(v) => out.push(format!("{v}{stress}")),
            None => out.push(phone.clone()),
        }
        prev = phone.clone();
    }
    out.retain(|p| !matches!(p.as_str(), "#" | "+" | "-" | "ь" | "ъ"));
    out
}

/// One piece of the text: a word, or the separators between words.
#[derive(Debug, PartialEq)]
enum Piece<'a> {
    Word(&'a str),
    Space,
    Quote,
    Punct(&'a str),
}

/// `re.split("(\.\.\.|- |[ ,.?!;:\"()])", text)`, keeping the separators.
fn pieces(text: &str) -> Vec<Piece<'_>> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut i = 0;
    let bytes = text.as_bytes();
    while i < text.len() {
        let rest = &text[i..];
        let sep = if rest.starts_with("...") {
            3
        } else if rest.starts_with("- ") {
            2
        } else if matches!(
            bytes[i],
            b' ' | b',' | b'.' | b'?' | b'!' | b';' | b':' | b'"' | b'(' | b')'
        ) {
            1
        } else {
            0
        };
        if sep == 0 {
            i += rest.chars().next().map_or(1, char::len_utf8);
            continue;
        }
        if start < i {
            out.push(Piece::Word(&text[start..i]));
        }
        out.push(match &text[i..i + sep] {
            " " => Piece::Space,
            "\"" => Piece::Quote,
            p => Piece::Punct(p),
        });
        i += sep;
        start = i;
    }
    if start < text.len() {
        out.push(Piece::Word(&text[start..]));
    }
    out
}

/// What the model and ruBert take for one text.
#[derive(Debug, Clone, PartialEq)]
pub struct Encoded {
    /// Per phoneme: phoneme, its punctuation, in quotes (0/1), last punctuation, last sentence
    /// punctuation; the model's `input` transposed (`[T, 5]`).
    pub ids: Vec<[i64; 5]>,
    /// ruBert's input: `[CLS]` WordPiece ids `[SEP]`.
    pub bert_tokens: Vec<u32>,
    /// The tokens that stand for a word (not `##` continuations or leading punctuation): their
    /// positions in `bert_tokens`. `[CLS]` and `[SEP]` are words 0 and last.
    pub word_tokens: Vec<usize>,
    /// Per phoneme, its word: an index into `word_tokens`.
    pub phoneme_word: Vec<usize>,
}

/// Vosk's front end: the phoneme map from `config.json`, the dictionary and ruBert's vocabulary.
pub struct TextFrontEnd {
    ids: HashMap<String, i64>,
    dictionary: Dictionary,
    wordpiece: WordPiece,
}

impl TextFrontEnd {
    pub fn new(
        phoneme_id_map: HashMap<String, i64>,
        dictionary: Dictionary,
        wordpiece: WordPiece,
    ) -> Self {
        Self {
            ids: phoneme_id_map,
            dictionary,
            wordpiece,
        }
    }

    /// Reads `<name>.json`, `<name>.dictionary` and `<name>.bert-vocab.txt` from `dir`, as
    /// `vosk-convert.py` writes them.
    pub fn open(dir: &Path, name: &str) -> Result<Self> {
        let config: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join(format!("{name}.json")))
                .context("reading the Vosk config")?,
        )?;
        if config["model_type"] != "multistream_v1" {
            bail!(
                "{name}: model_type {}; this front end is multistream_v1",
                config["model_type"]
            );
        }
        let ids = config["phoneme_id_map"]
            .as_object()
            .context("the config has no phoneme_id_map")?
            .iter()
            .map(|(k, v)| {
                Ok((
                    k.clone(),
                    v.as_i64().context("a phoneme id is not an integer")?,
                ))
            })
            .collect::<Result<_>>()?;
        Ok(Self::new(
            ids,
            Dictionary::open(&dir.join(format!("{name}.dictionary")))?,
            WordPiece::open(&dir.join(format!("{name}.bert-vocab.txt")))?,
        ))
    }

    fn id(&self, phoneme: &str) -> Result<i64> {
        self.ids.get(phoneme).copied().with_context(|| {
            format!("no phoneme `{phoneme}` in this voice (Vosk speaks Russian only)")
        })
    }

    /// `Synth.synth_audio`'s front end for `multistream_v1`.
    pub fn encode(&self, text: &str) -> Result<Encoded> {
        let text = text.trim().replace('—', "-");
        let (bert_tokens, word_tokens) = self.bert_words(&text);
        let text = text.replace(" -", "- ").to_lowercase();

        // (phoneme, punctuation after it, in quotes, word index)
        let mut phonemes: Vec<(String, Vec<String>, i64, usize)> = vec![("^".into(), vec![], 0, 0)];
        let mut in_quote = 0;
        let mut punct: Vec<String> = Vec::new();
        let mut word = 1;
        for piece in pieces(&text) {
            match piece {
                Piece::Quote => in_quote = 1 - in_quote,
                Piece::Punct("- ") | Piece::Punct("-") => punct.push("-".into()),
                Piece::Punct(p) => punct.push(p.into()),
                Piece::Space => {
                    phonemes.push((" ".into(), std::mem::take(&mut punct), in_quote, word))
                }
                Piece::Word(w) => {
                    let phones = match self.dictionary.get(w) {
                        Some(p) => p.split_whitespace().map(str::to_string).collect(),
                        None => rule_phonemes(w),
                    };
                    for p in phones {
                        phonemes.push((p, vec![], in_quote, word));
                    }
                    punct.clear();
                    word += 1;
                }
            }
        }
        phonemes.push((" ".into(), std::mem::take(&mut punct), in_quote, word));
        phonemes.push(("$".into(), vec![], 0, word));

        // Backwards: each phoneme learns the punctuation that follows it.
        let mut last_punct = " ".to_string();
        let mut last_sentence = " ".to_string();
        let mut ids = Vec::with_capacity(phonemes.len());
        let mut phoneme_word = Vec::with_capacity(phonemes.len());
        for (p, punct, quote, word) in phonemes.iter().rev() {
            for mark in ["...", ".", "!", "?", "-"] {
                if punct.iter().any(|x| x == mark) {
                    last_sentence = mark.to_string();
                    break;
                }
            }
            let cur = match punct.first() {
                Some(first) => {
                    last_punct = first.clone();
                    first.as_str()
                }
                None => "_",
            };
            ids.push([
                self.id(p)?,
                self.id(cur)?,
                *quote,
                self.id(&last_punct)?,
                self.id(&last_sentence)?,
            ]);
            if *word >= word_tokens.len() {
                bail!(
                    "phoneme `{p}` belongs to word {word}, but ruBert found only {} words",
                    word_tokens.len()
                );
            }
            phoneme_word.push(*word);
        }
        ids.reverse();
        phoneme_word.reverse();
        Ok(Encoded {
            ids,
            bert_tokens,
            word_tokens,
            phoneme_word,
        })
    }

    /// `Synth.get_word_bert(text, nopunc=True)`'s selection: ruBert's tokens, and which stand for
    /// a word (not a `##` piece, not starting with `-,.?!;:"`).
    fn bert_words(&self, text: &str) -> (Vec<u32>, Vec<usize>) {
        let tokens = self.wordpiece.encode(&text.replace('+', ""));
        let words = tokens
            .iter()
            .enumerate()
            .filter(|(_, t)| {
                let s = self.wordpiece.token(**t);
                !s.starts_with('#') && !s.starts_with(['-', ',', '.', '?', '!', ';', ':', '"'])
            })
            .map(|(i, _)| i)
            .collect();
        (tokens, words)
    }
}

/// BERT's WordPiece tokenizer as `tokenizers.BertWordPieceTokenizer(vocab, lowercase=False)` sets it
/// up: clean the text, split at whitespace and punctuation, greedy longest-match pieces with `##`.
pub struct WordPiece {
    vocab: HashMap<String, u32>,
    tokens: Vec<String>,
    unk: u32,
    cls: u32,
    sep: u32,
}

/// The longest word WordPiece splits; longer ones are `[UNK]`.
const MAX_WORD_CHARS: usize = 100;

impl WordPiece {
    pub fn open(path: &Path) -> Result<Self> {
        let text =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::parse(&text)
    }

    pub fn parse(vocab_txt: &str) -> Result<Self> {
        let tokens: Vec<String> = vocab_txt
            .lines()
            .map(|l| l.trim_end_matches('\r').to_string())
            .collect();
        let vocab: HashMap<String, u32> = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        let get = |t: &str| {
            vocab
                .get(t)
                .copied()
                .with_context(|| format!("the BERT vocabulary has no {t}"))
        };
        Ok(Self {
            unk: get("[UNK]")?,
            cls: get("[CLS]")?,
            sep: get("[SEP]")?,
            vocab,
            tokens,
        })
    }

    pub fn token(&self, id: u32) -> &str {
        &self.tokens[id as usize]
    }

    /// `[CLS]` pieces `[SEP]`.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = vec![self.cls];
        for word in pre_tokenize(&clean(text)) {
            self.pieces(&word, &mut out);
        }
        out.push(self.sep);
        out
    }

    fn pieces(&self, word: &str, out: &mut Vec<u32>) {
        let chars: Vec<char> = word.chars().collect();
        if chars.len() > MAX_WORD_CHARS {
            out.push(self.unk);
            return;
        }
        let mut found = Vec::new();
        let mut start = 0;
        while start < chars.len() {
            let mut end = chars.len();
            let mut hit = None;
            while start < end {
                let piece: String = chars[start..end].iter().collect();
                let piece = if start > 0 {
                    format!("##{piece}")
                } else {
                    piece
                };
                if let Some(&id) = self.vocab.get(&piece) {
                    hit = Some(id);
                    break;
                }
                end -= 1;
            }
            let Some(id) = hit else {
                out.push(self.unk);
                return;
            };
            found.push(id);
            start = end;
        }
        out.extend(found);
    }
}

/// BertNormalizer's `clean_text` and `handle_chinese_chars` (no lowercasing, no accent stripping).
fn clean(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if c == '\0' || c == '\u{fffd}' || is_control(c) {
            continue;
        }
        if is_bert_whitespace(c) {
            out.push(' ');
        } else if is_cjk(c) {
            out.push(' ');
            out.push(c);
            out.push(' ');
        } else {
            out.push(c);
        }
    }
    out
}

/// BertPreTokenizer: split at whitespace, and every punctuation character on its own.
fn pre_tokenize(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for c in text.chars() {
        if c.is_whitespace() {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
        } else if is_punctuation(c) {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            out.push(c.to_string());
        } else {
            cur.push(c);
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn is_bert_whitespace(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r') || (c.is_whitespace() && !c.is_control())
}

fn is_control(c: char) -> bool {
    !matches!(c, '\t' | '\n' | '\r') && c.is_control()
}

fn is_cjk(c: char) -> bool {
    matches!(c as u32,
        0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x20000..=0x2A6DF | 0x2A700..=0x2B73F
        | 0x2B740..=0x2B81F | 0x2B820..=0x2CEAF | 0xF900..=0xFAFF | 0x2F800..=0x2FA1F)
}

/// BERT's punctuation: ASCII symbols, and Unicode's punctuation (category P), here by the blocks
/// that hold it outside ASCII (Latin-1, General Punctuation, CJK and full-width forms).
fn is_punctuation(c: char) -> bool {
    c.is_ascii_punctuation()
        || matches!(c as u32,
            0x00A1 | 0x00A7 | 0x00AB | 0x00B6 | 0x00B7 | 0x00BB | 0x00BF | 0x037E | 0x0387
            | 0x055A..=0x055F | 0x0589 | 0x058A | 0x05BE | 0x05C0 | 0x05C3 | 0x05C6 | 0x05F3 | 0x05F4
            | 0x2010..=0x2027 | 0x2030..=0x2043 | 0x2045..=0x2051 | 0x2053..=0x205E
            | 0x207D | 0x207E | 0x208D | 0x208E | 0x2308..=0x230B | 0x2329 | 0x232A
            | 0x2768..=0x2775 | 0x27C5 | 0x27C6 | 0x27E6..=0x27EF | 0x2983..=0x2998
            | 0x29D8..=0x29DB | 0x29FC | 0x29FD | 0x2E00..=0x2E4F
            | 0x3001..=0x3003 | 0x3008..=0x3011 | 0x3014..=0x301F | 0x3030 | 0x303D | 0x30A0 | 0x30FB
            | 0xFE10..=0xFE19 | 0xFE30..=0xFE52 | 0xFE54..=0xFE61 | 0xFE63 | 0xFE68 | 0xFE6A | 0xFE6B
            | 0xFF01..=0xFF03 | 0xFF05..=0xFF0A | 0xFF0C..=0xFF0F | 0xFF1A | 0xFF1B | 0xFF1F | 0xFF20
            | 0xFF3B..=0xFF3D | 0xFF3F | 0xFF5B | 0xFF5D | 0xFF5F..=0xFF65)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rules_match_the_examples_in_vosk_g2p() {
        // From the comment at the top of vosk_tts/g2p.py.
        assert_eq!(
            rule_phonemes("абстракцион+истов").join(" "),
            "a0 b s t r a0 k c i0 o0 nj i1 s t o0 v"
        );
        assert_eq!(
            rule_phonemes("абстр+акцию").join(" "),
            "a0 b s t r a1 k c i0 j u0"
        );
        assert_eq!(
            rule_phonemes("абстр+акция").join(" "),
            "a0 b s t r a1 k c i0 j a0"
        );
    }

    #[test]
    fn test_dictionary_keeps_the_most_probable_and_the_first_on_a_tie() {
        let d = Dictionary::parse("кот 1 k o1 t\nкот 2 k o0 t\nпёс 1 pj o1 s\nпёс 1 p o1 s\n");
        assert_eq!(d.get("кот"), Some("k o0 t"));
        assert_eq!(d.get("пёс"), Some("pj o1 s"));
    }

    #[test]
    fn test_pieces_split_like_the_python_pattern() {
        let p = pieces("ну... да- нет \"кое-что\"");
        assert_eq!(
            p,
            vec![
                Piece::Word("ну"),
                Piece::Punct("..."),
                Piece::Space,
                Piece::Word("да"),
                Piece::Punct("- "),
                Piece::Word("нет"),
                Piece::Space,
                Piece::Quote,
                Piece::Word("кое-что"),
                Piece::Quote,
            ]
        );
    }

    #[test]
    fn test_wordpiece_splits_greedily_and_marks_continuations() {
        let wp = WordPiece::parse("[PAD]\n[UNK]\n[CLS]\n[SEP]\nпри\n##вет\n,\n!\n").unwrap();
        assert_eq!(wp.encode("привет, привет!"), vec![2, 4, 5, 6, 4, 5, 7, 3]);
        assert_eq!(wp.encode("мир"), vec![2, 1, 3]);
    }
}
