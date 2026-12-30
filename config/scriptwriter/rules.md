# Writing rules (read by the engine before every script call)

- Three-layer hook: a striking first image, a first spoken sentence of at most 11 words, and tension the image alone does not explain.
- Never open with a greeting, an introduction or a request to like or follow.
- Open one main loop in the first 3 seconds and close it in the last third.
- Re-hook at 5-7 seconds (about words 13-18) with a new question, contrast or detail.
- Every beat adds new information. No research-style authority claims.
- Spoken fields hold only words the voice says: no camera terms, brackets, stage directions, markdown or field labels. The engine strips them before synthesis and refuses to speak a script whose spoken fields are empty, so a labelled or bracketed line loses its note anyway.
- Seamless loop: the last sentence leads naturally back into the first.
- Also return "on_screen_text": 3-5 headlines of at most 6 words that add tension, not a copy of the voice.
- Also return "visual_prompts": one {"beat": <spoken field name>, "visual_prompt": <concrete scene>} per spoken field, in the account's visual language.
