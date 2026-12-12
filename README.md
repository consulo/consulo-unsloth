# Unsloth

[Unsloth Studio](https://unsloth.ai/docs/basics/unsloth-studio) as an AI provider for Consulo.

Chats run in the AI Chat tool window against the models of an Unsloth Studio, through its API. Every AI account of
Unsloth names a Studio - `http://localhost:8888` when left empty - and holds an API key, made in Settings > API of
Studio. The models are the ones Studio tells: answers stream, tools of the IDE are offered to the models which support
them, images go to vision models, and thinking models show their reasoning, with the effort levels Studio tells for the
loaded model.

Studio serves the model it has loaded. To chat with another model, load it in Studio, or turn on "Switch model by
request" in Settings > API of Studio.

The chats are kept in Studio, so a chat started in the IDE shows in Studio, and a chat of Studio opens - and goes on -
in the IDE. The chats of a project of the IDE are the ones of the project of Studio with the same name, made with the
first chat when there is none. Renaming or deleting a chat in the IDE renames or deletes it in Studio too.
