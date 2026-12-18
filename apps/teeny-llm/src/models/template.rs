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

//! A Hugging Face model folder's chat template (`chat_template.jinja`) and special tokens
//! (`special_tokens_map.json`), rendered with minijinja the way `apply_chat_template`
//! renders them with Jinja2.
//!
//! What Hugging Face's renderer has that minijinja lacks is added here, once for every
//! model:
//!
//! - Python's string and list methods (`.strip()`, `.startswith()`, ...), through
//!   minijinja-contrib's `pycompat`.
//! - `raise_exception(msg)`, which templates call to refuse a conversation.
//! - `{% generation %}` ... `{% endgeneration %}`, which marks the assistant's spans for a
//!   trainer's loss mask and renders nothing. minijinja has no such statement, so the
//!   markers are removed.

use std::path::Path;

use minijinja::{Environment, Error, ErrorKind};
use serde::Serialize;
use serde_json::Value;

/// The `{% generation %}` markers, in every whitespace-control form.
const GENERATION_MARKERS: [&str; 8] = [
    "{%- generation -%}",
    "{% generation %}",
    "{%- generation %}",
    "{% generation -%}",
    "{%- endgeneration -%}",
    "{% endgeneration %}",
    "{%- endgeneration %}",
    "{% endgeneration -%}",
];

/// A model folder's chat template, ready to render, and its special tokens.
pub(crate) struct ChatTemplate {
    env: Environment<'static>,
    special: Value,
}

impl ChatTemplate {
    /// Reads `chat_template.jinja` and `special_tokens_map.json` from `dir`.
    pub(crate) fn load(dir: &Path) -> anyhow::Result<Self> {
        let mut template = std::fs::read_to_string(dir.join("chat_template.jinja"))
            .map_err(|e| anyhow::anyhow!("reading {}/chat_template.jinja: {e}", dir.display()))?;
        for marker in GENERATION_MARKERS {
            template = template.replace(marker, "");
        }
        let special: Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("special_tokens_map.json")).map_err(|e| {
                anyhow::anyhow!("reading {}/special_tokens_map.json: {e}", dir.display())
            })?,
        )
        .map_err(|e| anyhow::anyhow!("parsing {}/special_tokens_map.json: {e}", dir.display()))?;

        let mut env = Environment::new();
        minijinja_contrib::add_to_environment(&mut env);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", |msg: String| -> Result<(), Error> {
            Err(Error::new(ErrorKind::InvalidOperation, msg))
        });
        env.add_template_owned("chat", template)?;
        Ok(Self { env, special })
    }

    /// The text of special token `name` (`bos_token`, `eos_token`, ...), which the map
    /// gives either as a string or as an object with its `content`.
    pub(crate) fn special_token(&self, name: &str) -> anyhow::Result<String> {
        match &self.special[name] {
            Value::String(s) => Ok(s.clone()),
            v => v["content"]
                .as_str()
                .map(str::to_owned)
                .ok_or_else(|| anyhow::anyhow!("special_tokens_map.json has no {name}")),
        }
    }

    /// Renders the template with `context` (minijinja's `context!`, or anything
    /// serializable).
    pub(crate) fn render(&self, context: impl Serialize) -> anyhow::Result<String> {
        Ok(self.env.get_template("chat")?.render(context)?)
    }
}

#[cfg(test)]
mod tests {
    use minijinja::context;

    use super::*;

    /// A model folder holding `template` and `special`, removed when dropped.
    struct Folder(std::path::PathBuf);

    impl Folder {
        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn folder(template: &str, special: &str) -> Folder {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "teeny-llm-template-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).expect("a temporary folder");
        std::fs::write(dir.join("chat_template.jinja"), template).expect("writing");
        std::fs::write(dir.join("special_tokens_map.json"), special).expect("writing");
        Folder(dir)
    }

    #[test]
    fn test_generation_markers_render_as_nothing() {
        let dir = folder(
            "{% for m in messages %}{%- generation -%}{{ m }}{% endgeneration %};{% endfor %}",
            "{}",
        );
        let t = ChatTemplate::load(dir.path()).expect("loading");
        let out = t
            .render(context! { messages => ["a", "b"] })
            .expect("rendering");
        assert_eq!(out, "a;b;");
    }

    #[test]
    fn test_python_methods_and_raise_exception_are_available() {
        let dir = folder(
            "{% if x.startswith('no') %}{{ raise_exception('refused: ' ~ x) }}{% endif %}{{ x.strip() }}",
            "{}",
        );
        let t = ChatTemplate::load(dir.path()).expect("loading");
        assert_eq!(t.render(context! { x => " hi " }).expect("rendering"), "hi");
        let err = t.render(context! { x => "nope" }).expect_err("raised");
        assert!(format!("{err:#}").contains("refused: nope"), "{err:#}");
    }

    #[test]
    fn test_special_tokens_are_read_as_strings_or_objects() {
        let dir = folder(
            "",
            r#"{"bos_token": "<bos>", "eos_token": {"content": "<eos>", "lstrip": false}}"#,
        );
        let t = ChatTemplate::load(dir.path()).expect("loading");
        assert_eq!(t.special_token("bos_token").expect("bos"), "<bos>");
        assert_eq!(t.special_token("eos_token").expect("eos"), "<eos>");
        let err = t.special_token("pad_token").expect_err("no pad");
        assert!(err.to_string().contains("pad_token"), "{err}");
    }
}
