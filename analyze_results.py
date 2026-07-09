#!/usr/bin/env python3
"""
analyze_results.py

Analizza il CSV prodotto da proton_tracker.cpp
(colonne: id,x0_um,y0_um,phase0_fs,KE0_MeV,status,z_final_um,steps,KE_final_MeV,gain_MeV)

Uso:
    python3 analyze_results.py output.csv [cartella_output_grafici]
"""
import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "output.csv"
    outdir = sys.argv[2] if len(sys.argv) > 2 else "."
    os.makedirs(outdir, exist_ok=True)

    df = pd.read_csv(csv_path)
    n_tot = len(df)
    survived = df[df["status"] == "ok"]
    lost = df[df["status"] == "lost"]
    n_ok = len(survived)

    # ---------------------------------------------------------------- report
    print("=" * 60)
    print(f"File analizzato : {csv_path}")
    print(f"Particelle totali : {n_tot}")
    print(f"Sopravvissute     : {n_ok}  ({100*n_ok/n_tot:.1f}%)")
    print(f"Perse             : {len(lost)}  ({100*len(lost)/n_tot:.1f}%)")
    print("-" * 60)
    if n_ok > 0:
        print(f"KE0 media [MeV]        : {survived['KE0_MeV'].mean():.4f}"
              f"  (rms {survived['KE0_MeV'].std():.4f})")
        print(f"KE finale media [MeV]  : {survived['KE_final_MeV'].mean():.4f}"
              f"  (rms {survived['KE_final_MeV'].std():.4f})")
        print(f"Guadagno medio [MeV]   : {survived['gain_MeV'].mean():.4e}"
              f"  (rms {survived['gain_MeV'].std():.4e})")
        print(f"Guadagno max/min [MeV] : {survived['gain_MeV'].max():.4e} / "
              f"{survived['gain_MeV'].min():.4e}")
    print("=" * 60)

    # ------------------------------------------------------------- grafici
    print("Generazione grafici in corso...", flush=True)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))

    # 1) Spettro energia iniziale vs finale
    ax = axes[0, 0]
    bins = 40
    ax.hist(df["KE0_MeV"], bins=bins, alpha=0.5, label="iniziale")
    if n_ok:
        ax.hist(survived["KE_final_MeV"], bins=bins, alpha=0.5, label="finale (sopravvissute)")
    ax.set_xlabel("Energia cinetica [MeV]")
    ax.set_ylabel("N particelle")
    ax.set_title("Spettro energetico")
    ax.legend()

    # 2) Guadagno energetico vs fase iniziale del bunch (curva di accettanza)
    ax = axes[0, 1]
    if n_ok:
        sc = ax.scatter(survived["phase0_fs"], survived["gain_MeV"]*1e3,
                         c=survived["KE0_MeV"], cmap="viridis", s=8)
        plt.colorbar(sc, ax=ax, label="KE0 [MeV]")
    ax.set_xlabel("Fase iniziale nel bunch [fs]")
    ax.set_ylabel("Guadagno energia [keV]")
    ax.set_title("Guadagno vs fase (curva di accettanza)")
    ax.axhline(0, color="k", lw=0.5)

    # 3) Distribuzione trasversale iniziale: sopravvissute vs perse
    ax = axes[0, 2]
    ax.scatter(survived["x0_um"], survived["y0_um"], s=6, alpha=0.6, label="sopravvissute")
    if len(lost):
        ax.scatter(lost["x0_um"], lost["y0_um"], s=6, alpha=0.6, color="r", label="perse")
    ax.set_xlabel("x0 [um]")
    ax.set_ylabel("y0 [um]")
    ax.set_title("Distribuzione trasversale iniziale")
    ax.legend()
    ax.set_aspect("equal", adjustable="datalim")

    # 4) Istogramma del guadagno energetico
    ax = axes[1, 0]
    if n_ok:
        ax.hist(survived["gain_MeV"]*1e3, bins=bins, color="tab:green")
    ax.set_xlabel("Guadagno energia [keV]")
    ax.set_ylabel("N particelle")
    ax.set_title("Istogramma guadagno energetico")

    # 5) z finale raggiunto (indica dove si perdono le particelle)
    ax = axes[1, 1]
    ax.hist(df["z_final_um"], bins=bins, color="tab:orange")
    ax.set_xlabel("z finale [um]")
    ax.set_ylabel("N particelle")
    ax.set_title("Punto di arresto / uscita lungo z")

    # 6) Spazio delle fasi longitudinale: fase iniziale vs energia finale
    ax = axes[1, 2]
    if n_ok:
        sc2 = ax.scatter(survived["phase0_fs"], survived["KE_final_MeV"],
                          c=survived["gain_MeV"]*1e3, cmap="coolwarm", s=8)
        plt.colorbar(sc2, ax=ax, label="Guadagno [keV]")
    ax.set_xlabel("Fase iniziale nel bunch [fs]")
    ax.set_ylabel("Energia finale [MeV]")
    ax.set_title("Spazio delle fasi longitudinale")

    print("Grafici pronti, salvataggio in corso (puo' richiedere qualche secondo "
          "in piu' al primo avvio per la cache dei font di matplotlib)...", flush=True)
    fig.tight_layout()
    outpath = os.path.join(outdir, "analysis_summary.png")
    fig.savefig(outpath, dpi=150)
    print(f"Grafici salvati in: {outpath}", flush=True)
    print("Apertura finestra grafici (chiudi la finestra per terminare lo script)...", flush=True)
    plt.show()
    plt.close(fig)

if __name__ == "__main__":
    main()