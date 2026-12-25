"""Verify offline branding and the trace importer in both distributions."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import zipfile


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    distribution = Path(sys.argv[1] if len(sys.argv) > 1 else "dist").resolve()
    names = [f"vectory-{name}.{extension}" for name in ("logomark", "logo-dark", "logo-white") for extension in ("svg", "png")]
    expected = {name: hashlib.sha256((root / "components/assets" / name).read_bytes()).hexdigest() for name in names}
    wheels = list(distribution.glob("*.whl"))
    sources = list(distribution.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sources) != 1:
        raise RuntimeError("Expected one wheel and one source distribution")
    importer = "components/otel_traces.py"
    trace_cli = "vectory_cli/trace_import.py"
    modules = {name: (root / name).read_bytes() for name in (importer, trace_cli)}
    with tarfile.open(sources[0], "r:gz") as archive:
        for name, content in modules.items():
            found = [m for m in archive.getmembers() if m.name.partition("/")[2] == name]
            if len(found) != 1 or not found[0].isfile() or archive.extractfile(found[0]).read() != content:
                raise RuntimeError("Trace module missing or changed in source distribution: " + name)
        for name, digest in expected.items():
            matches = [member for member in archive.getmembers() if member.name.endswith("/components/assets/" + name)]
            if not matches or any(not member.isfile() or hashlib.sha256(archive.extractfile(member).read()).hexdigest() != digest for member in matches):
                raise RuntimeError("Source distribution artwork missing or changed: " + name)
    with tempfile.TemporaryDirectory(prefix="vectory-wheel-branding-") as directory:
        unpacked = Path(directory)
        with zipfile.ZipFile(wheels[0]) as archive:
            # Only wheel files from this build are extracted, after canonical path checks.
            for member in archive.infolist():
                path = Path(member.filename)
                if path.is_absolute() or ".." in path.parts:
                    raise RuntimeError("Unsafe wheel member")
            for name, content in {**modules, "vectory_cli/streamlit_app/" + importer: modules[importer]}.items():
                if archive.namelist().count(name) != 1 or archive.read(name) != content:
                    raise RuntimeError("Trace module missing or changed in wheel: " + name)
            archive.extractall(unpacked)
        code = '''
import base64, hashlib, json, pathlib, sys
sys.path.insert(0, sys.argv[1])
import components
from components.branding import _asset, brand_icon, brand_wordmark, brand_image_html
assert pathlib.Path(components.__file__).resolve().is_relative_to(pathlib.Path(sys.argv[1]).resolve())
expected = json.loads(sys.argv[2])
for name, digest in expected.items():
    assert hashlib.sha256(_asset(name)).hexdigest() == digest, name
for image in (brand_icon(), brand_wordmark(light=False), brand_wordmark(light=True)):
    image.load()
    assert image.width > 0 and image.height > 0
for light, mark, name in [(False, False, "vectory-logo-white.svg"), (True, False, "vectory-logo-dark.svg"), (False, True, "vectory-logomark.svg")]:
    html = brand_image_html(light=light, mark=mark)
    encoded = html.split("base64,", 1)[1].split('"', 1)[0]
    assert hashlib.sha256(base64.b64decode(encoded, validate=True)).hexdigest() == expected[name]
'''
        for location in [unpacked, unpacked / "vectory_cli/streamlit_app"]:
            subprocess.run([sys.executable, "-I", "-c", code, str(location), json.dumps(expected)], check=True)
    print("Branding verified: six unchanged assets in sdist, wheel package, and bundled Streamlit runtime; PNG and SVG helpers load offline.")


if __name__ == "__main__":
    main()
