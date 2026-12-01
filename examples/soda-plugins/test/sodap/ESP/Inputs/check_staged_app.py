"""The staged bare-metal application must be self-contained apart from the ESP and C library headers:
every quoted include of a staged file resolves inside the staged directory, and the generated Makefile's
header prerequisites exist. usage: check_staged_app.py <esp-app directory> [expected file ...]"""
import re,sys
from pathlib import Path
d=Path(sys.argv[1]); missing=[]
for f in sorted(d.iterdir()):
    if f.suffix in ('.c','.cpp','.h'):
        for inc in re.findall(r'^\s*#\s*include\s*"([^"]+)"',f.read_text(errors='replace'),re.M):
            if not (d/inc).is_file(): missing.append(f'{f.name} includes "{inc}"')
for name in sys.argv[2:]:
    if not (d/name).is_file(): missing.append(f'expected {name}')
if missing: print('MISSING',*missing,sep='\n  '); sys.exit(1)
print('staged application is self-contained:',' '.join(sorted(x.name for x in d.iterdir())))
