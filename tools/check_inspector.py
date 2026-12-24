"""Exercise the actual replay in headless Chrome without changing published files."""

import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECK = """
setTimeout(() => {
  const check = (ok, msg) => { if (!ok) {document.body.dataset.failed=msg; throw Error(msg);} };
  const verify = () => {
    check($('selectedObs').textContent === '#21 → #23', 'selection lost');
    check($('obs').value === '7', 'wrong option');
    check($('weights').textContent.includes(frames[70].rows[2].weights[7].toFixed(5)),
          'wrong weight');
  };
  const el = document.querySelector('#lanes canvas');
  const {target:[x,y]} = hitTargets.find(t => t.j === 7);
  const rect = el.getBoundingClientRect();
  el.dispatchEvent(new MouseEvent('click', {clientX:rect.left+x, clientY:rect.top+y}));
  setTimeout(() => {
    check($('inspect').open, 'inspector closed');
    verify();
    $('speed').lastElementChild.click();
    verify();
    $('language').click();
    verify();
    check($('weights').textContent.includes('標準 GraphSLAM'), 'missing translation');
    $('obs').value = '0';
    $('obs').dispatchEvent(new Event('change'));
    $('camera').firstElementChild.click();
    check($('obs').value === '0', 'correct match lost');
    $('reset').click();
    const values = Array.from($('weights').querySelectorAll(':scope > div:not(:first-child) span'));
    check(values.length === 6 && values.every(v => v.textContent === '—'), 'stale weights');
    document.body.dataset.verified = 'yes';
  }, 150);
}, 150);
"""


def main():
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        raise SystemExit("Install Chrome or Chromium to check the observation inspector.")
    with tempfile.TemporaryDirectory() as folder:
        site = Path(folder) / "site"
        (site / "data").mkdir(parents=True)
        for file in ("index.html", "styles.css", "replay.js", "data/burst.js"):
            shutil.copyfile(ROOT / "docs" / file, site / file)
        with (site / "replay.js").open("a") as script:
            script.write(CHECK)
        page = subprocess.run(
            [
                chrome,
                "--headless",
                "--disable-gpu",
                "--no-first-run",
                f"--user-data-dir={folder}/profile",
                "--window-size=1440,960",
                "--virtual-time-budget=2500",
                "--dump-dom",
                (site / "index.html").as_uri(),
            ],
            capture_output=True,
            text=True,
            timeout=45,
            check=True,
        )
        if 'data-verified="yes"' not in page.stdout:
            state = page.stdout.partition("<body")[2].split(">", 1)[0]
            raise SystemExit(f"Inspector regression check failed {state}\n{page.stderr[-1200:]}")
        print("Observation selection, weights, language, speed and reset verified")


if __name__ == "__main__":
    main()
