# Writing rules (read by the engine before every script call)

- Three-layer hook: a striking first image, a first spoken sentence of at most 11 words, and tension the image alone does not explain.
- Never open with a greeting, an introduction or a request to like or follow.
- Open one main loop in the first 3 seconds and close it in the last third.
- Re-hook at 5-7 seconds (about words 13-18) with a new question, contrast or detail.
- Every beat adds new information. No research-style authority claims.
- The voice names what the image cannot: never narrate what is plainly on screen; picture and line share the work.
- Vary sentence length for the ear: a short line after two long ones, punctuation as breath, never a metronome.
- Change the structure, not the nouns: a new engine, relationship or ending; new names, colours or props over the same beat list is the same script.
- Spoken fields hold only words the voice says: no camera terms, brackets, stage directions, markdown or field labels. The engine strips them before synthesis and refuses to speak a script whose spoken fields are empty, so a labelled or bracketed line loses its note anyway.
- Seamless loop: the last sentence leads naturally back into the first.
- Also return "on_screen_text": 3-5 headlines of at most 6 words that add tension, not a copy of the voice.
- Also return "visual_prompts": one {"beat": <spoken field name>, "visual_prompt": <concrete scene>} per spoken field, in the account's visual language.
