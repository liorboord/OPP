# Domain: booking

The paper's agent: a hotel and restaurant booking agent on a phone call. Hotel and restaurant are the two SpokenWOZ domains of
the paper's test run; the agent covers both.

| File | What |
|---|---|
| `catalog.json` | The prefix catalog, version `2026-11-24.1`, frozen before the test data were examined: 125 response prefixes that can play on an exact match, 14 first words with 40 hesitation forms in rotation order, and 8 guard phrases. Texts only. |
| `prompt.txt` | The agent's system prompt, verbatim. |
| `response_rule.txt` | The rule appended to it, verbatim. |
| `caller_lines.txt` | Seven caller lines for the smoke call, written for it (not from SpokenWOZ). |

**Clips belong to an implementation, not to the domain.** Each implementation records its own clips of these texts, in its own
voice: `opp_minicpmo/clips.json` for MiniCPM-o 4.5.

**Where the texts come from.** The prefixes were collected during development from three sources: frequent response prefixes
in four human conversation datasets (DailyDialog, EmpatheticDialogues, Topical-Chat and Switchboard), MiniCPM-o's own
responses in development calls, and common phrases added by hand. Another model can use them, but its own responses may open
differently, so its share of turns with an exact match may be lower.
