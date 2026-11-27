"""Existing local diagnostic paths for clickable log messages; no network links."""
import json
from pathlib import Path
import re


def report_links(message):
    candidates = []
    # JSON-quoted paths may contain escaped Windows separators or spaces.
    for match in re.finditer(r'"(?:[^"\\]|\\.)*"',message):
        try:candidates.append((match.start()+1,match.end()-1,json.loads(match.group())))
        except ValueError:pass
    # Normal status lines use a full path through the end of the line.
    for match in re.finditer(r'(?:[A-Za-z]:[\\/]|(?<![A-Za-z0-9])/(?!/))[^\r\n<>"|]*',message):
        text = match.group().rstrip(' ,;).')
        candidates.append((match.start(),match.start()+len(text),text))
    accepted = []
    for start,end,text in sorted(candidates):
        try:
            path = Path(text).expanduser()
            if not path.is_absolute() or not path.is_file():continue
            if path.suffix.lower() not in ('.html','.htm','.json','.log','.txt','.csv','.md'):continue
            if any(start < b and end > a for a,b,_ in accepted):continue
            accepted.append((start,end,path.resolve()))
        except (OSError,ValueError):pass
    return accepted
