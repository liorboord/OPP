# Languages: the method's words

The words OPP's rules need in a language are in `opp/languages/<code>/language.json`, shipped with the package. The method's
code (the modules in `opp/`) holds no words of any language. The language in use is `opp.settings.LANGUAGE` (the paper's:
`en_US`), loaded by `opp/language.py`.

Only the method's words are here. An agent's domain (its prompt, prefix catalog and test lines) is not part of the method:
the paper's is in the repository's `languages/en_US/domains/booking/`, read by the implementations.

```
opp/languages/                 the method's words, in the package
  en_US/language.json
languages/                     the domains, at the repository root
  en_US/domains/booking/       the paper's agent: prompt, prefix catalog, smoke-call lines
```

## `language.json`

| Key | Used by | What |
|---|---|---|
| `unit.interjections` | `opp/segmentation.py` | Words that, at the start of a response, merge into the chunk after them ("Oh, I see.") |
| `unit.hesitations` | `opp/segmentation.py` | Hesitation sounds, flagged when a response starts with one |
| `unit.acknowledgment_words` | `opp/segmentation.py` | Words that start a acknowledgment pair ("Okay, got it."); never a vocative |
| `unit.contractions` | `opp/segmentation.py` | Long form → canonical form, applied in order before matching ("i am" → "i'm") |
| `unit.short_acknowledgments` | `opp/segmentation.py` | The second half of a acknowledgment pair, kept in the same unit |
| `unit.never_vocative` | `opp/segmentation.py` | Capitalised words followed by a comma that are not a name ("Certainly,") |
| `unit.discourse_markers` | `opp/segmentation.py` | Markers skipped at the start, like a vocative ("By the way,") |
| `unit.families` | `opp/segmentation.py` | Response families: name and regex on the canonical text, first match wins; also not vocatives |
| `select.greeting_words`, `select.greeting_start` | `opp/clip_selection.py` | A greeting never gets a first-word clip |
| `clips.hesitations` | `opp/clip_rendering.py` | Hesitation sounds as a recognizer writes them, when checking a first-word clip |
| `clips.hum` | `opp/clip_rendering.py` | A hum, however a recognizer spells it ("hmm", "mmm"), read as one word |
| `clips.spellings` | `opp/clip_rendering.py` | Words a recognizer spells two ways, read as one ("OK" = "okay") |

The `en_US` values are the paper's, moved out of the code unchanged.

## Adding a language

1. Copy `en_US/language.json` to `opp/languages/<code>/language.json` and replace each list with the language's own.
2. Add a domain in that language under `languages/<code>/domains/<name>/` at the repository root: its prompt and a prefix
   catalog (see `languages/en_US/domains/booking/`). Clips belong to an implementation and are recorded in its voice.
3. Set `opp.settings.LANGUAGE = '<code>'`.

An implementation's own texts in a language (its prompts to the model and the recognizer) are in its own
`<implementation>/languages/<code>.json`: `opp_minicpmo/languages/en_US.json` (voice-clone instruction, clip-rendering
prompt and request, Whisper's language and hesitation prompt) and `opp_stepaudio2/languages/en_US.json` (the feasibility
check's system prompt). A new language needs one of these per implementation too.

**Not yet language-neutral.** The rules read words with Latin-script patterns (`[a-z0-9']`), so a language written in
another script needs those patterns changed too.
