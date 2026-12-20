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

//! [`EspeakNg`]: text to phonemes through libespeak-ng, as Piper's `espeakbridge` does it.
//!
//! ```text
//! for each clause espeak-ng finds:
//!     phonemes = espeak_TextToPhonemesWithTerminator(IPA), "(lang)" flags removed
//!              + the clause's punctuation (. ? ! , : ;), and a space after , : ;
//!     split into NFD codepoints; a sentence ends where espeak-ng says it does
//! ```
//!
//! espeak-ng keeps one global state, so every call holds one process-wide lock. Needs the
//! `espeak` feature and a libespeak-ng with `espeak_TextToPhonemesWithTerminator`: espeak-ng's
//! master branch, as Piper builds it. Releases up to 1.52.0 (and so distribution packages) lack it.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::{Context, Result, bail};
use unicode_normalization::UnicodeNormalization;

use super::speech::Phonemizer;

#[link(name = "espeak-ng")]
unsafe extern "C" {
    fn espeak_Initialize(
        output: c_int,
        buflength: c_int,
        path: *const c_char,
        options: c_int,
    ) -> c_int;
    fn espeak_SetVoiceByName(name: *const c_char) -> c_int;
    fn espeak_TextToPhonemesWithTerminator(
        textptr: *mut *const c_void,
        textmode: c_int,
        phonememode: c_int,
        terminator: *mut c_int,
    ) -> *const c_char;
}

const AUDIO_OUTPUT_SYNCHRONOUS: c_int = 2;
const ESPEAK_CHARS_AUTO: c_int = 0;
const ESPEAK_PHONEMES_IPA: c_int = 0x02;
const EE_OK: c_int = 0;

const INTONATION_COMMA: c_int = 0x0000_1000;
const INTONATION_QUESTION: c_int = 0x0000_2000;
const INTONATION_EXCLAMATION: c_int = 0x0000_3000;
const TYPE_CLAUSE: c_int = 0x0004_0000;
const TYPE_SENTENCE: c_int = 0x0008_0000;

/// The clause's punctuation, as Piper keeps it.
fn terminator_str(t: c_int) -> &'static str {
    match t & 0x000F_FFFF {
        x if x == 40 | TYPE_SENTENCE => ".",
        x if x == 40 | INTONATION_QUESTION | TYPE_SENTENCE => "?",
        x if x == 45 | INTONATION_EXCLAMATION | TYPE_SENTENCE => "!",
        x if x == 20 | INTONATION_COMMA | TYPE_CLAUSE => ",",
        x if x == 30 | TYPE_CLAUSE => ":",
        x if x == 30 | INTONATION_COMMA | TYPE_CLAUSE => ";",
        _ => "",
    }
}

/// The data directory espeak-ng was initialised with, once per process.
static ESPEAK: Mutex<Option<PathBuf>> = Mutex::new(None);

/// libespeak-ng as a [`Phonemizer`].
pub struct EspeakNg {
    data_dir: Option<PathBuf>,
}

impl EspeakNg {
    /// `data_dir` is an `espeak-ng-data` directory (Piper ships its own); `None` uses the
    /// library's. espeak-ng can hold one per process: a second, different one is refused.
    pub fn new(data_dir: Option<&Path>) -> Result<Self> {
        let me = Self {
            data_dir: data_dir.map(Path::to_path_buf),
        };
        drop(me.lock()?);
        Ok(me)
    }

    /// Takes the process-wide lock, initialising espeak-ng on first use.
    fn lock(&self) -> Result<std::sync::MutexGuard<'static, Option<PathBuf>>> {
        let mut state = ESPEAK
            .lock()
            .map_err(|_| anyhow::anyhow!("espeak-ng's lock is poisoned"))?;
        let want = self.data_dir.clone().unwrap_or_default();
        match &*state {
            Some(dir) if *dir == want => {}
            Some(dir) => bail!("espeak-ng is already initialised with {}", dir.display()),
            None => {
                // espeak-ng appends `espeak-ng-data` to the path it is given.
                let parent = self.data_dir.as_ref().map(|d| {
                    CString::new(
                        d.parent()
                            .unwrap_or(Path::new("/"))
                            .to_string_lossy()
                            .as_bytes(),
                    )
                });
                let parent = parent.transpose().context("the data directory's path")?;
                let ptr = parent.as_ref().map_or(std::ptr::null(), |p| p.as_ptr());
                // SAFETY: a valid C string or null; called once, under the lock.
                let rate = unsafe { espeak_Initialize(AUDIO_OUTPUT_SYNCHRONOUS, 0, ptr, 0) };
                if rate < 0 {
                    bail!("espeak-ng failed to initialise (data: {:?})", self.data_dir);
                }
                *state = Some(want);
            }
        }
        Ok(state)
    }
}

impl Phonemizer for EspeakNg {
    fn phonemize(&self, espeak_voice: &str, text: &str) -> Result<Vec<Vec<String>>> {
        let _guard = self.lock()?;
        let voice = CString::new(espeak_voice)?;
        // SAFETY: valid C string, under the lock.
        if unsafe { espeak_SetVoiceByName(voice.as_ptr()) } != EE_OK {
            bail!("espeak-ng has no voice {espeak_voice}");
        }
        let text = CString::new(text.replace('\0', " "))?;
        let mut ptr: *const c_void = text.as_ptr().cast();
        let mut sentences = Vec::new();
        let mut sentence: Vec<String> = Vec::new();
        while !ptr.is_null() {
            let mut terminator: c_int = 0;
            // SAFETY: `ptr` points into `text`, which outlives the loop; espeak-ng advances it
            // and sets it to null after the last clause. The result lives until the next call.
            let phonemes = unsafe {
                let p = espeak_TextToPhonemesWithTerminator(
                    &mut ptr,
                    ESPEAK_CHARS_AUTO,
                    ESPEAK_PHONEMES_IPA,
                    &mut terminator,
                );
                if p.is_null() {
                    String::new()
                } else {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                }
            };
            let mut clause = strip_language_flags(&phonemes);
            let t = terminator_str(terminator);
            clause.push_str(t);
            if matches!(t, "," | ":" | ";") {
                clause.push(' ');
            }
            sentence.extend(clause.nfd().map(String::from));
            if terminator & TYPE_SENTENCE == TYPE_SENTENCE {
                sentences.push(std::mem::take(&mut sentence));
            }
        }
        if !sentence.is_empty() {
            sentences.push(sentence);
        }
        Ok(sentences)
    }
}

/// Removes `(en)`-style language switches, as Piper's `\([^)]+\)` does.
fn strip_language_flags(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(open) = rest.find('(') {
        match rest[open + 1..].find(')') {
            Some(len) if len > 0 => {
                out.push_str(&rest[..open]);
                rest = &rest[open + 1 + len + 1..];
            }
            _ => {
                out.push_str(&rest[..=open]);
                rest = &rest[open + 1..];
            }
        }
    }
    out.push_str(rest);
    out
}
