"""Validate the archive and regenerate the figures from the repository root."""
from pathlib import Path
import csv
import hashlib
import numpy as np
import matplotlib.pyplot as plt
from analyze import autocorrelation, square_score, geometry

DATA = Path("data")
OUT = Path("figures")


def check():
    for line in (DATA / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        assert hashlib.sha256((DATA/name).read_bytes()).hexdigest() == digest, name
    maps = np.load(DATA/"maps.npz")
    with (DATA/"units.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r["id"]) for r in rows] == list(range(128))
    assert sum(bool(r['iid_G60']) for r in rows) == 117
    assert not any(float(r['iid_G60'] or 'nan') > .6 for r in rows)
    assert (maps['iid'].mean((1, 2)) > 1e-4).sum() == 123
    stable = []
    for i, row in enumerate(rows):
        axes = []
        for group in ("iid", "hold"):
            m = maps[group][i]
            if m.mean() <= 1e-4:
                axes.append((np.nan, np.nan))
                continue
            s = autocorrelation(m)
            score = square_score(s)
            assert abs(score - float(row[group+"_G90"])) < 1e-5, (group, i, score, row[group+"_G90"])
            axes.append(geometry(s) if score > .6 else (np.nan, np.nan))
        (p, a), (q, b) = axes
        match = abs(np.log(p/q)) <= np.log(1.1) and abs((a-b+45)%90-45) <= 10
        assert match == (row['stable_square_geometry'] == 'True')
        stable.append(match)
    print("Square geometry reproduced on both samples:", sum(stable))
    return maps["iid"]


def plots(m):
    OUT.mkdir(exist_ok=True)
    fig, axs = plt.subplots(8, 16, figsize=(16, 9.4))
    fig.subplots_adjust(left=.02, right=.98, top=.89, bottom=.025, wspace=.08, hspace=.28)
    fig.text(.02,.955,'Spatial responses after 2 million updates',weight='bold',size=20)
    fig.text(.02,.918,'Seed 2   /   2.2 m square   /   Unit IDs 0–127   /   Each map uses its own range from low (purple) to high (yellow)',size=12)
    for i, (ax, unit) in enumerate(zip(axs.flat, m)):
        ax.imshow(unit, origin='lower', interpolation='nearest', cmap='viridis')
        ax.set_title(str(i), fontsize=9, pad=2)
        ax.axis('off')
    fig.savefig(OUT/'ratemaps.png',dpi=160)
    plt.close(fig)
    loss = np.genfromtxt(DATA/'loss.csv', delimiter=',', names=True)
    stats = np.genfromtxt(DATA/'checkpoints.csv', delimiter=',', names=True)
    fig, (a,b) = plt.subplots(1,2, figsize=(10,3.6), layout='constrained')
    for ax in (a,b):
        ax.spines[['top','right']].set_visible(False)
        ax.set_xlabel('Optimizer updates (millions)')
        ax.grid(axis='y',alpha=.18)
    a.plot(loss['step']/1e6,loss['loss'],color='#146780',lw=1)
    a.set_ylabel('Training loss')
    b.plot(stats['step']/1e6,stats['stable_square_geometry'],'o-',color='#176f80',label='Repeatable square geometry')
    b.plot(stats['step']/1e6,stats['iid_hex'],'o-',color='#b85020',label='G60 > 0.6')
    b.set_ylabel('Units out of 128')
    b.set_ylim(-5,130)
    b.legend(frameon=False,fontsize=9)
    fig.savefig(OUT/'training.png',dpi=180)


if __name__ == "__main__":
    plots(check())
