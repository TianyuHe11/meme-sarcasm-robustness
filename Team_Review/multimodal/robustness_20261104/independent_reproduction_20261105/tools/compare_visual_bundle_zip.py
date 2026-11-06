"""Compare the image group's original visual handoff ZIP with assets/image_visual_handoff in the handoff (read-only)."""
import hashlib, sys, zipfile
from pathlib import Path
zpath, bundle = Path(sys.argv[1]), Path(sys.argv[2])
h = hashlib.sha256()
with zpath.open('rb') as fh:
    for chunk in iter(lambda: fh.read(1 << 20), b''):
        h.update(chunk)
print('zip:', zpath.name, 'sha256:', h.hexdigest())
with zipfile.ZipFile(zpath) as z:
    members = [i for i in z.infolist() if not i.is_dir()]
    for m in members:  # names stored as UTF-8 bytes without the UTF-8 flag are decoded by zipfile as cp437
        if not m.flag_bits & 0x800:
            try:
                m.filename = m.filename.encode('cp437').decode('utf-8')
            except UnicodeError:
                pass
    prefixes = {m.filename.split('/')[0] for m in members}
    print('members:', len(members), 'top-level prefixes:', sorted(prefixes))
    same = differ = missing = 0
    for m in members:
        rel = m.filename.split('/', 1)[1] if len(prefixes) == 1 and '/' in m.filename else m.filename
        target = bundle / rel
        if not target.is_file():
            missing += 1
            print('  only in original zip:', rel)
            continue
        if hashlib.sha256(z.read(m)).hexdigest() == hashlib.sha256(target.read_bytes()).hexdigest():
            same += 1
        else:
            differ += 1
            print('  DIFFERENT content:', rel)
    zip_rel = {(m.filename.split('/', 1)[1] if len(prefixes) == 1 and '/' in m.filename else m.filename) for m in members}
    extra = sorted(p.relative_to(bundle).as_posix() for p in bundle.rglob('*') if p.is_file() and p.relative_to(bundle).as_posix() not in zip_rel)
print(f'identical={same} different={differ} only_in_original_zip={missing}')
print('only in handoff assets/image_visual_handoff:', extra)
