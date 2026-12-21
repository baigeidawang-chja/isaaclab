"""Figure 3 export after review: require a recorded hold exit. Never used by the trainer."""
import shutil

import plot_cobra_r7 as chart
from cobra_r7_config import PACK, ROOT, digest, read, space


def hold_panel():
    # The initial example had no stop at all; retain this draft outside the paper bundle.
    assert read(ROOT/"nomination.json")["model"] is None
    space(8*1024*1024, "close")
    draft = ROOT/"figure3_preflight"
    draft.mkdir()
    for name in ("03_axles.png", "03_axles.pdf", "source_03_axles.csv"):
        src = PACK/name
        before = digest(src)
        shutil.move(src, draft/name)
        assert digest(draft/name) == before

    cars, save = chart.cars, chart.save

    def eligible(tag):
        rows = cars(tag)
        usable = {r["um"] for r in rows if r["road"] == "L" and chart.cell(r) == "nominal"
                  and r["safe"] and r["first_break"] is not None and r["split_packets"] > 0}
        if tag == "DY":
            return rows
        return [r for r in rows if r["um"] in usable]

    def caption(fig, name, rows):
        fig.texts[-1].set_text("Largest paired command difference among C08 protected stops with a hold exit "
                               "and axle split. 50 ms response display; exits scored at 0.5 ms.")
        return save(fig, name, rows)

    chart.cars = eligible
    chart.save = caption
    chart.signals(["C08"])


if __name__ == "__main__":
    hold_panel()
