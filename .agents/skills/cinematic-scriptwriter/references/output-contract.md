# Output contract

One flat JSON object, no Markdown fence. Spoken fields stay at the top level because the engine reads them there. Extra keys are kept in `script.json` but the current pipeline ignores them: it builds its 3 shot prompts and subtitles from the first, middle and last spoken fields. The voice stage reads the spoken fields in order, strips labels, markdown, bracketed directions and inline vocal tags, and sends the remaining words as the whole narration: any text outside the spoken fields (`title`, `on_screen_text`, `visual_prompts`, scores) never reaches the voice.

The cross-account scan reads **every** string, including `visual_prompts` and `self_review`, so never quote the other account's banned terms anywhere.

## Engine profile

Required by the gate:

- psychology: `hook, curiosity, psychological_mechanism, realization, final_line, title, hook_family, visual_metaphor`
- storytelling: `cold_open, question, journey, discovery, emotional_turn, payoff, after_image, title, world, hero_shot`

Required by this skill:

- `account`: the locked account id
- `on_screen_text`: list of short lines
- `visual_prompts`: list of `{beat, visual_prompt}`
- `self_review`: `{framework, triggers, weakest_beat, fix_applied}`

Timing is not stored as fact; the checker prints an estimate per beat at 2.5 words per second. Real timing comes from the voice file.

See `examples/` for one passing file per account.

Run it offline; no `--duration` means a publish run at the narration length (60-120 s, never retimed):

```bash
python -m engine.cli run-pipeline --account account_01_psychology \
  --script-mode file --script-file script.json --json
```

Use a new `--run-id` or `--no-resume` when the script changes.

## Test and short profiles

Keys: `account, hook, body, closing, on_screen_text, visual_prompts, self_review`. Check with `--profile test` or `--profile short`. These files are not engine input.
