"""The chat protocol. MODEL: the checkpoint's chat template copied here as chat_template.jinja (unchanged but for one
leading comment line naming its license; the license file beside it, NOTICE lists it). Common: render.py (the template
run as Hugging Face runs it, client text marked; its markers are server/chat_model.py's), tokens.py (rendered spans →
ids, client text never an added token), stream.py (the detokeniser, tool-call events). The tool-call grammar and
argument typing of the model's official tool parser: server/chat_model.py."""
