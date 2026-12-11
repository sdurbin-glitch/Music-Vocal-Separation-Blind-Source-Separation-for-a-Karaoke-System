"""Export paired results only when every requested method and track is present."""
import argparse
import csv
import json
from statistics import median
from data.paths import ICA_LOG, RESULTS
from methods.supervised_nmf.final_nmf import SOURCES, parse_ica
from .quantitative import PILOT, SPLIT, checkpoint, csv_file


def comparison(pilot=False):
    songs=PILOT if pilot else SPLIT["test"]
    methods = ("ICA", "unsupervised", "supervised")
    ica=parse_ica(ICA_LOG,songs)
    previous={}
    output = RESULTS / "pilot" if pilot else RESULTS
    if pilot:
        with (output / "comparison.csv").open() as f:
            previous={(r["song"],r["source"]):r for r in csv.DictReader(f)}
    rows=[]
    for song in songs:
        for method in methods:
            if method=="ICA":
                records=[dict(song=song,source=src,method=method,**{k:ica[song,k][i] for k in ("SDR","SIR","SAR")})
                         for i,src in enumerate(SOURCES)]
            elif pilot and method=="supervised":
                records=[]
                for src in SOURCES:
                    p=previous[song,src]
                    records.append(dict(song=song,source=src,method=method,
                                        **{k:float(p["nmf_"+k]) for k in ("SDR","SIR","SAR")},
                                        SI_SDR=float(p["nmf_si_sdr"]),mixture_SI_SDR=float(p["mixture_si_sdr"]),
                                        valid_windows=int(p["valid_sdr_windows"]),total_windows=int(p["total_windows"])))
            else:
                records=json.loads(checkpoint(method,song).read_text())["scores"]
            if [(r["song"],r["method"],r["source"]) for r in records] != [(song,method,s) for s in SOURCES]:
                raise ValueError(f"Incomplete record: {method}/{song}")
            for i,r in enumerate(records):
                row={k:r[k] for k in ("song","method","source","SDR","SIR","SAR")}
                for k in ("SI_SDR","mixture_SI_SDR","valid_windows","total_windows"):
                    row[k]=r.get(k,"")
                row["SDR_minus_ICA"]=r["SDR"]-ica[song,"SDR"][i]
                rows.append(row)
    summary=[]
    for method in methods:
        for src in SOURCES:
            g=[r for r in rows if r["method"]==method and r["source"]==src]
            summary.append(dict(method=method,source=src,songs=len(g),
                                **{k:median(r[k] for r in g) for k in ("SDR","SIR","SAR","SDR_minus_ICA")},
                                SDR_wins_vs_ICA=sum(r["SDR_minus_ICA"]>0 for r in g) if method!="ICA" else ""))
    scope="pilot3" if pilot else "test50"
    csv_file(output/(scope+"_tracks.csv"),rows)
    csv_file(output/(scope+"_summary.csv"),summary)
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot",action="store_true")
    for row in comparison(p.parse_args().pilot):
        print(row)
