Install into existing extensions/forge-ai-prompt, overwriting files. Disable or remove old tagger_prompt extension before restarting. Rename models/taggers_prompt_models to models/ai_prompt (do not overwrite existing files). If custom Tagger models directory is configured, update it manually. Existing AI Prompt encoder directory is unchanged. Native clipboard fallback works only on local Windows Forge; remote browsers use browser clipboard. No GitHub changes.

UI update: AI Prompt, Tagger Prompt and Image Generation Enhancement are now independent collapsible sections. Generation settings remain inside AI Prompt.
Ten additional system-prompt templates are included in presets/. Existing user_presets/ and saved encoder settings remain unchanged when updating over the existing extension.
