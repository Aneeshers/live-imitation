"""Re-render the paper's static figures in Inter for the website, as SVG with text converted to outlines.

Imports Live-Imitation-Learning-v2/figures/make_figures.py unchanged and only redirects its output here,
so nothing is written into the paper repo. Run: python3 tools/render_figures_inter.py
"""
import importlib.util
import sys
from pathlib import Path

SITE = Path(__file__).resolve().parents[1]
PAPER_FIGS = SITE.parent / "Live-Imitation-Learning-v2" / "figures"
OUT = SITE / "assets" / "figures"

spec = importlib.util.spec_from_file_location("make_figures", PAPER_FIGS / "make_figures.py")
mf = importlib.util.module_from_spec(spec)
sys.modules["make_figures"] = mf
spec.loader.exec_module(mf)

from matplotlib import font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

for f in (SITE / "tools" / "fonts").glob("Inter-*.ttf"):
    fm.fontManager.addfont(str(f))
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Inter", "Helvetica Neue", "Arial"],
                     "svg.fonttype": "path", "mathtext.fontset": "custom", "mathtext.rm": "Inter",
                     "mathtext.it": "Inter:italic", "mathtext.bf": "Inter:semibold"})


def save(fig, name):
    mf.time_ticks(fig)
    fig.savefig(OUT / f"{name}.svg")
    plt.close(fig)
    print("saved", name)


mf.save = save
for fn in (mf.fig_why_live, mf.fig_pretraining_row, mf.fig_more_tasks, mf.fig_results):
    fn()
