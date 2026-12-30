---
name: cinematic-scriptwriter
description: Write, critique or repair spoken-word scripts for vertical short videos (TikTok, Reels, Shorts) in cinematic-short-engine, for account_01_psychology or account_02_storytelling. Use for any request about a script, hook, voiceover, on-screen text, retention, loop, or a failed 04_script stage.
---

# Cinematic Scriptwriter

Scripts are English only. `config/writing_gate.yaml` and `config/accounts/*.yaml` are the source of truth; if this skill disagrees with them, they win. Never edit them to make a draft pass.

## Profiles

| Profile | Spoken words | Use | Accepted by the engine |
|---|---|---|---|
| `engine` (default) | psychology 130-250, storytelling 130-260 | pipeline runs (about 50-105 s of narration) | yes |
| `test` | 12-20 (about 5-8 s) | hook experiments | no |
| `short` | 70-150 (about 30-60 s) | manual publishing drafts | no |

`run-pipeline` publishes at the narration length by default (60-120 s accepted, never retimed) and takes no duration flag for that. `--duration 5-8` (workflow value `5`, `6`, `7` or `8`) builds a test clip from the same script; it never shortens the script. Never feed a `test` or `short` draft to the engine, and say the engine has no 30-60 s profile if asked for one.

## Workflow

1. **Lock one account** from the request. If unclear, ask. Read only that account's section in `references/account-playbooks.md`. One run, one account, one file.
2. **Define** one idea, one viewer feeling, one unanswered question.
3. **Pick a framework** (`references/hooks-and-frameworks.md`). It shapes rhetoric only; the beat field names never change.
4. **Build a three-layer hook**: visual (first frame), verbal (first spoken sentence, at most 11 words and about 2.8 s), on-screen text (at most 7 words, adds tension instead of repeating the voice). Pair one stop-scroll trigger with one retention trigger. Draft 3, keep 1.
5. **Open loops**: open one main loop in the first 3 s. Close it in the last third. A second small loop is allowed mid-script.
6. **Re-hook** at 5-7 s (about words 13-18): a new question, contrast or detail that was not in the hook.
7. **Write the beats** within budget. Spoken fields hold only words the voice says: no brackets, camera terms, scene labels or speaker names. No greetings or self-introduction.
8. **Seamless loop**: the last sentence must lead naturally back into the first.
9. **Drop-off critique**: for each beat ask why a viewer would leave here (slow setup, repeated idea, early payoff, abstract wording, no new information). Rewrite the weakest beat.
10. **Emit JSON** per `references/output-contract.md`, then run the checker.

```bash
python .agents/skills/cinematic-scriptwriter/scripts/check_script.py script.json --account account_01_psychology
```

Fix every reported issue and rerun, at most 2 repair rounds. If it still fails, report the issues; do not claim success.

## Ten-point checklist

1. One account; no vocabulary or structure from the other.
2. First spoken sentence is at most 11 words.
3. No greeting, intro or request to like or follow.
4. Verbal, visual and text hooks do different jobs.
5. New pull at 5-7 s.
6. Main loop is opened and paid off.
7. Every beat adds new information.
8. No unsupported authority claims ("studies show"), diagnosis or certainty about the viewer.
9. Ending loops back to the opening.
10. Checker exits 0.
