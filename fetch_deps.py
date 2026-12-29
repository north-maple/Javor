
import os, re, sys, zipfile, urllib.request, urllib.parse, time, io
from pip._vendor.packaging.version import Version, InvalidVersion
from pip._vendor.packaging.requirements import Requirement
from pip._vendor.packaging.specifiers import SpecifierSet
from pip._vendor.packaging.utils import canonicalize_name

MIRROR = "https://mirrors.ustc.edu.cn/pypi/web/simple/"
DEST = "_wheels"
os.makedirs(DEST, exist_ok=True)
PYVER = "3.12"

def log(*a):
    print(*a, flush=True)

def fetch(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": "dsh-fetch/1.0"})
    return urllib.request.urlopen(req, timeout=timeout).read()

def wheel_ok(fn):
    if not fn.endswith(".whl"):
        return False
    if "win_amd64" in fn and "cp312" in fn:
        return True
    if "none-any.whl" in fn:
        return True
    return False

def index_candidates(pkg):
    url = MIRROR + pkg + "/"
    html = fetch(url).decode("utf-8", "replace")
    cands = []
    for m in re.finditer(r'<a href="([^"]+)"([^>]*)>([^<]+)</a>', html):
        href, attrs, text = m.group(1), m.group(2), m.group(3)
        fn = text.strip()
        if not wheel_ok(fn):
            continue
        rp = re.search(r'data-requires-python="([^"]*)"', attrs)
        rp = rp.group(1).replace("&gt;", ">").replace("&lt;", "<").replace("&amp;", "&") if rp else ""
        parts = fn[:-4].split("-")
        if len(parts) < 2:
            continue
        try:
            ver = Version(parts[1])
        except InvalidVersion:
            continue
        if ver.is_prerelease:
            continue
        if rp:
            try:
                if not SpecifierSet(rp).contains(PYVER):
                    continue
            except Exception:
                pass
        cands.append((ver, fn, urllib.parse.urljoin(url, href.split("#")[0]), rp))
    cands.sort(key=lambda x: x[0], reverse=True)
    return cands

def get_wheel(pkg, spec=None):
    cands = index_candidates(pkg)
    if spec:
        try:
            ss = SpecifierSet(spec)
            cands = [x for x in cands if ss.contains(x[0], prereleases=False)]
        except Exception:
            pass
    if not cands:
        return None, "no compatible wheel"
    ver, fn, url, rp = cands[0]
    path = os.path.join(DEST, fn)
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        t = time.time()
        data = fetch(url, timeout=300)
        if len(data) < 1000:
            return None, "download too small"
        with open(path + ".part", "wb") as f:
            f.write(data)
        os.replace(path + ".part", path)
        log(f"  downloaded {fn} {len(data)/1e6:.1f}MB in {time.time()-t:.1f}s")
    return path, None

def wheel_metadata(path):
    deps = []
    with zipfile.ZipFile(path) as z:
        name = None
        for n in z.namelist():
            if n.endswith(".dist-info/METADATA"):
                name = n
                break
        if not name:
            return deps
        meta = z.read(name).decode("utf-8", "replace")
    for line in meta.splitlines():
        if line.startswith("Requires-Dist:"):
            val = line.split(":", 1)[1].strip()
            try:
                r = Requirement(val)
            except Exception:
                continue
            if r.marker is not None:
                try:
                    if not r.marker.evaluate({"extra": ""}):
                        continue
                except Exception:
                    continue
            if r.marker is not None and "extra" in str(r.marker):
                continue
            deps.append((canonicalize_name(r.name), str(r.specifier) or None))
    return deps

def main(roots):
    queue = [(r, None) for r in roots]
    seen = {}
    failed = []
    while queue:
        pkg, spec = queue.pop(0)
        if pkg in seen:
            continue
        log(f"[{len(seen)+1}] {pkg} {spec or ''}")
        try:
            path, err = get_wheel(pkg, spec)
        except Exception as e:
            failed.append((pkg, str(e)))
            log("  FAIL", e)
            continue
        if not path:
            failed.append((pkg, err))
            log("  FAIL", err)
            continue
        seen[pkg] = path
        for d, ds in wheel_metadata(path):
            if d not in seen:
                queue.append((d, ds))
    log("DONE", len(seen), "packages,", len(failed), "failed")
    for f in failed:
        log("FAILED:", f)

if __name__ == "__main__":
    main(sys.argv[1:] or ["gymnasium", "pygame", "numpy", "stable-baselines3", "pillow", "matplotlib", "torch"])
