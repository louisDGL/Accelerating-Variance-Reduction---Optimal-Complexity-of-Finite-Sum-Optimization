"""Renders paper/adam/notes/v2_sampling.md from work/note_template.md, the table files of work/out/ and the text
pieces of work/pieces/ (a few seconds; reads files only).    python3 work/render_note.py <repository root>"""
import os, re, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__))
repo = sys.argv[1]
t = open(os.path.join(here, "note_template.md")).read()
def piece(name):
    p = os.path.join(here, "pieces", name + ".md")
    if os.path.exists(p):
        return open(p).read().rstrip("\n")
    p = os.path.join(here, "out", name + ".md")
    if os.path.exists(p):
        return open(p).read().rstrip("\n")
    return f"(missing: {name})"
out = re.sub(r"\{([A-Za-z0-9_]+)\}", lambda m: piece(m.group(1)), t)
open(os.path.join(repo, "paper", "adam", "notes", "v2_sampling.md"), "w").write(out)
print("missing:", re.findall(r"\(missing: (\w+)\)", out))
