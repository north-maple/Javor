import re, pathlib, sys
root = pathlib.Path('.').resolve()
for md in ['README.md', 'docs/test_record.md']:
    p = root / md
    text = p.read_text(encoding='utf-8')
    print(md, 'chars', len(text), 'lines', text.count('\n')+1)
    print('  placeholder §:', text.count('§'))
    print('  fences:', text.count('\x60\x60\x60'))
    links = re.findall(r'\]\(([^)]+)\)', text)
    missing = []
    for link in links:
        if link.startswith(('http://','https://','#')):
            continue
        target = (p.parent / link.split('#')[0]).resolve()
        if not target.exists():
            missing.append(link)
    print('  links', len(links), 'missing', missing)
    # headings
    print('  headings:', [l for l in text.splitlines() if l.startswith('## ')][:20])
