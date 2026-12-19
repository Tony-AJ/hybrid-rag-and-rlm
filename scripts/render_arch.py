"""Render arch_image/arch.svg to arch_image/arch.png (1920x1080) with Playwright's Chromium.

    python scripts/render_arch.py

Needs Node with the `playwright` package (local or global) and a Chromium
(`npx playwright install chromium`), as scripts/e2e_smoke.py does.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SVG = ROOT / "arch_image" / "arch.svg"
PNG = ROOT / "arch_image" / "arch.png"

JS = """
const { chromium } = require('playwright');
(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
  await page.goto(process.argv[1]);
  await page.screenshot({ path: process.argv[2] });
  await browser.close();
})();
"""


def main() -> int:
    npm = "npm.cmd" if os.name == "nt" else "npm"
    npm_root = subprocess.run([npm, "root", "-g"], text=True, capture_output=True).stdout.strip()
    roots = (
        str(ROOT / "Frontend" / "node_modules"),
        npm_root,
        os.path.join(npm_root, "@playwright", "cli", "node_modules"),
    )
    node_path = os.pathsep.join(p for p in roots if p and Path(p).is_dir())
    res = subprocess.run(
        ["node", "-e", JS, SVG.as_uri(), str(PNG)],
        env={**os.environ, "NODE_PATH": node_path},
        text=True,
        capture_output=True,
    )
    if res.returncode != 0:
        print(res.stderr[-800:], file=sys.stderr)
        return 1
    print(f"wrote {PNG.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
