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

//! Text the Vosk front end can read: it knows Cyrillic words and the punctuation
//! `! ' ( ) , - . : ; ? "` (and `+` as a stress mark), and fails on anything else, as vosk-tts does.
//! So, before it:
//!
//! - numbers become Russian words (cardinals, nominative: `2026` -> `две тысячи двадцать шесть`;
//!   `1.5` -> `один точка пять`), `%` -> `процентов`;
//! - Latin letters are transliterated (`config` -> `конфиг`, roughly as a Russian reader would);
//! - dashes, ellipses and quotes map to the ones the model knows; `&` -> `и`, `#`/`№` -> `номер`;
//! - any other symbol becomes a space.
//!
//! Case agreement (`3 альбома` stays `три альбома`, but `в 2026 году` reads `две тысячи двадцать
//! шесть`, not the ordinal) is beyond this.

const ONES: [&str; 20] = [
    "ноль",
    "один",
    "два",
    "три",
    "четыре",
    "пять",
    "шесть",
    "семь",
    "восемь",
    "девять",
    "десять",
    "одиннадцать",
    "двенадцать",
    "тринадцать",
    "четырнадцать",
    "пятнадцать",
    "шестнадцать",
    "семнадцать",
    "восемнадцать",
    "девятнадцать",
];
const TENS: [&str; 10] = [
    "",
    "",
    "двадцать",
    "тридцать",
    "сорок",
    "пятьдесят",
    "шестьдесят",
    "семьдесят",
    "восемьдесят",
    "девяносто",
];
const HUNDREDS: [&str; 10] = [
    "",
    "сто",
    "двести",
    "триста",
    "четыреста",
    "пятьсот",
    "шестьсот",
    "семьсот",
    "восемьсот",
    "девятьсот",
];

/// 1..999 as words; `feminine` for thousands (`одна`, `две`).
fn triple(n: u64, feminine: bool, out: &mut Vec<&'static str>) {
    let (h, rest) = (n / 100, n % 100);
    if h > 0 {
        out.push(HUNDREDS[h as usize]);
    }
    if rest >= 20 {
        out.push(TENS[(rest / 10) as usize]);
        if rest % 10 > 0 {
            out.push(unit(rest % 10, feminine));
        }
    } else if rest > 0 {
        out.push(unit(rest, feminine));
    }
}

fn unit(n: u64, feminine: bool) -> &'static str {
    match (n, feminine) {
        (1, true) => "одна",
        (2, true) => "две",
        _ => ONES[n as usize],
    }
}

/// The form of a noun after `n`: one, few (2-4), many.
fn plural(n: u64, forms: [&'static str; 3]) -> &'static str {
    let (last, last2) = (n % 10, n % 100);
    if (11..=14).contains(&last2) {
        forms[2]
    } else if last == 1 {
        forms[0]
    } else if (2..=4).contains(&last) {
        forms[1]
    } else {
        forms[2]
    }
}

/// A whole number as Russian words (nominative). Past 10^12, digit by digit.
pub fn number_words(n: u64) -> String {
    if n == 0 {
        return ONES[0].to_string();
    }
    if n >= 1_000_000_000_000 {
        return n
            .to_string()
            .chars()
            .map(|c| ONES[c.to_digit(10).unwrap() as usize])
            .collect::<Vec<_>>()
            .join(" ");
    }
    let mut out = Vec::new();
    let scales: [(u64, bool, [&str; 3]); 3] = [
        (
            1_000_000_000,
            false,
            ["миллиард", "миллиарда", "миллиардов"],
        ),
        (1_000_000, false, ["миллион", "миллиона", "миллионов"]),
        (1_000, true, ["тысяча", "тысячи", "тысяч"]),
    ];
    let mut rest = n;
    for (scale, feminine, forms) in scales {
        let k = rest / scale;
        if k > 0 {
            triple(k, feminine, &mut out);
            out.push(plural(k, forms));
        }
        rest %= scale;
    }
    triple(rest, false, &mut out);
    out.join(" ")
}

/// A digit string as words: whole numbers up to 10^12; leading zeros read digit by digit.
fn digits_words(digits: &str) -> String {
    if digits.len() > 1 && digits.starts_with('0') {
        return digits
            .chars()
            .map(|c| ONES[c.to_digit(10).unwrap() as usize])
            .collect::<Vec<_>>()
            .join(" ");
    }
    match digits.parse::<u64>() {
        Ok(n) => number_words(n),
        Err(_) => digits
            .chars()
            .map(|c| ONES[c.to_digit(10).unwrap() as usize])
            .collect::<Vec<_>>()
            .join(" "),
    }
}

/// Latin to Cyrillic, letter groups first: roughly how a Russian reader says an English word.
fn transliterate(word: &str) -> String {
    const GROUPS: [(&str, &str); 16] = [
        ("sch", "ш"),
        ("tch", "ч"),
        ("sh", "ш"),
        ("ch", "ч"),
        ("zh", "ж"),
        ("kh", "х"),
        ("th", "т"),
        ("ph", "ф"),
        ("ck", "к"),
        ("qu", "кв"),
        ("oo", "у"),
        ("ee", "и"),
        ("ya", "я"),
        ("yu", "ю"),
        ("yo", "йо"),
        ("ou", "ау"),
    ];
    let lower = word.to_lowercase();
    let chars: Vec<char> = lower.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    'next: while i < chars.len() {
        let rest: String = chars[i..].iter().collect();
        for (latin, cyr) in GROUPS {
            if rest.starts_with(latin) {
                out.push_str(cyr);
                i += latin.chars().count();
                continue 'next;
            }
        }
        let c = chars[i];
        let next = chars.get(i + 1).copied();
        let s = match c {
            'a' => "а",
            'b' => "б",
            'c' => {
                if matches!(next, Some('e' | 'i' | 'y')) {
                    "с"
                } else {
                    "к"
                }
            }
            'd' => "д",
            'e' => {
                if i == 0 {
                    "э"
                } else if i + 1 == chars.len() && chars.len() > 2 {
                    "" // a silent final e: "time" -> "тим"
                } else {
                    "е"
                }
            }
            'f' => "ф",
            'g' => "г",
            'h' => "х",
            'i' => "и",
            'j' => "дж",
            'k' => "к",
            'l' => "л",
            'm' => "м",
            'n' => "н",
            'o' => "о",
            'p' => "п",
            'q' => "к",
            'r' => "р",
            's' => "с",
            't' => "т",
            'u' => "у",
            'v' => "в",
            'w' => "в",
            'x' => "кс",
            'y' => {
                if i == 0 {
                    "й"
                } else {
                    "и"
                }
            }
            'z' => "з",
            _ => "",
        };
        out.push_str(s);
        i += 1;
    }
    out
}

fn is_latin(c: char) -> bool {
    c.is_ascii_alphabetic()
}

/// Makes `text` readable for the Vosk front end (see the module docs).
pub fn normalize(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len() * 2);
    let mut i = 0;
    let space = |out: &mut String| {
        if !out.ends_with(' ') && !out.is_empty() {
            out.push(' ');
        }
    };
    while i < chars.len() {
        let c = chars[i];
        if c.is_ascii_digit() {
            let start = i;
            while i < chars.len() && chars[i].is_ascii_digit() {
                i += 1;
            }
            let whole: String = chars[start..i].iter().collect();
            space(&mut out);
            out.push_str(&digits_words(&whole));
            // A decimal point or comma between digits: "1.5" -> "один точка пять".
            if i + 1 < chars.len() && matches!(chars[i], '.' | ',') && chars[i + 1].is_ascii_digit()
            {
                let sep = if chars[i] == '.' {
                    "точка"
                } else {
                    "запятая"
                };
                i += 1;
                let start = i;
                while i < chars.len() && chars[i].is_ascii_digit() {
                    i += 1;
                }
                let frac: String = chars[start..i].iter().collect();
                out.push(' ');
                out.push_str(sep);
                out.push(' ');
                out.push_str(&digits_words(&frac));
            }
            out.push(' ');
            continue;
        }
        if is_latin(c) {
            let start = i;
            while i < chars.len() && is_latin(chars[i]) {
                i += 1;
            }
            let word: String = chars[start..i].iter().collect();
            out.push_str(&transliterate(&word));
            continue;
        }
        let mapped: Option<&str> = match c {
            'а'..='я' | 'А'..='Я' | 'ё' | 'Ё' => None,
            ' ' | '!' | '\'' | '(' | ')' | ',' | '-' | '.' | ':' | ';' | '?' | '"' | '+' => None,
            '—' | '–' | '‒' | '―' => Some("-"),
            '…' => Some("..."),
            '«' | '»' | '“' | '”' | '„' => Some("\""),
            '‘' | '’' => Some("'"),
            '%' => Some(" процентов "),
            '&' => Some(" и "),
            '#' | '№' => Some(" номер "),
            '\n' | '\t' | '\r' => Some(" "),
            _ => Some(" "),
        };
        match mapped {
            None => out.push(c),
            Some(s) => out.push_str(s),
        }
        i += 1;
    }
    // Collapse runs of spaces, and drop a space before punctuation.
    let mut clean = String::with_capacity(out.len());
    for c in out.chars() {
        if c == ' ' && (clean.ends_with(' ') || clean.is_empty()) {
            continue;
        }
        if matches!(c, ',' | '.' | '!' | '?' | ':' | ';' | ')') && clean.ends_with(' ') {
            clean.pop();
        }
        clean.push(c);
    }
    clean.trim().to_string()
}

/// Splits normalized text into sentences (after `.`, `!`, `?` and a space), and sentences longer
/// than `max_chars` at commas, then spaces, so each fits the compiled graphs.
pub fn sentences(text: &str, max_chars: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = text.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        cur.push(c);
        let end = matches!(c, '.' | '!' | '?') && chars.get(i + 1).is_none_or(|n| *n == ' ');
        if end {
            push_split(&mut out, cur.trim(), max_chars);
            cur.clear();
        }
    }
    push_split(&mut out, cur.trim(), max_chars);
    out
}

fn push_split(out: &mut Vec<String>, s: &str, max_chars: usize) {
    if s.is_empty() || !s.chars().any(|c| c.is_alphabetic()) {
        return;
    }
    if s.chars().count() <= max_chars {
        out.push(s.to_string());
        return;
    }
    // At the comma nearest the middle, else the space.
    let chars: Vec<char> = s.chars().collect();
    let mid = chars.len() / 2;
    let cut = [',', ' ']
        .iter()
        .find_map(|sep| {
            (0..chars.len())
                .filter(|&i| chars[i] == *sep)
                .min_by_key(|&i| i.abs_diff(mid))
        })
        .unwrap_or(mid);
    let (a, b): (String, String) = (
        chars[..=cut].iter().collect(),
        chars[cut + 1..].iter().collect(),
    );
    push_split(out, a.trim(), max_chars);
    push_split(out, b.trim(), max_chars);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_numbers_read_as_words() {
        assert_eq!(number_words(0), "ноль");
        assert_eq!(number_words(21), "двадцать один");
        assert_eq!(number_words(2026), "две тысячи двадцать шесть");
        assert_eq!(number_words(1001), "одна тысяча один");
        assert_eq!(number_words(11_000), "одиннадцать тысяч");
        assert_eq!(number_words(8880), "восемь тысяч восемьсот восемьдесят");
        assert_eq!(
            number_words(3_400_512),
            "три миллиона четыреста тысяч пятьсот двенадцать"
        );
    }

    #[test]
    fn test_text_normalizes() {
        assert_eq!(
            normalize("В 2026 году вышло 3 альбома."),
            "В две тысячи двадцать шесть году вышло три альбома."
        );
        assert_eq!(
            normalize("Версия 1.5, порт 8880."),
            "Версия один точка пять, порт восемь тысяч восемьсот восемьдесят."
        );
        assert_eq!(
            normalize("Файл config — 50%."),
            "Файл конфиг - пятьдесят процентов."
        );
        assert_eq!(normalize("«Да» & #1…"), "\"Да\" и номер один...");
    }

    #[test]
    fn test_long_sentences_split() {
        let s = sentences(
            "Первое. Второе предложение, длинное, очень длинное! Третье?",
            20,
        );
        assert!(s.iter().all(|x| x.chars().count() <= 20), "{s:?}");
        assert_eq!(s[0], "Первое.");
        assert_eq!(s.last().unwrap(), "Третье?");
    }
}
