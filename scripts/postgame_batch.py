#!/usr/bin/env python3
"""Daily idempotent research batch for all available HENACHEL pick snapshots."""
from __future__ import annotations
import argparse,csv,datetime,pathlib,re
from postgame_pick_diagnostics import collect
from postgame_longitudinal import build
START=datetime.date(2026,10,3)
HISTORICAL_END=datetime.date(2026,10,16)
PAT=re.compile(r"^(20\d\d-\d\d-\d\d)(?:-(canonical))?\.csv$")
def needs_retry(source, result):
    """Retry unresolved rows and newly appended pregame identities, even if old."""
    def rows(path):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))
    def identity(row):
        return (row.get("archive_group"), row.get("market"),
                row.get("bet_id") or (row.get("id_match"), row.get("id_joueur"),
                                      row.get("player"), row.get("team")))
    previous = rows(result)
    if {identity(x) for x in rows(source)} != {identity(x) for x in previous}:
        return True
    return any(x.get("status") not in {"SETTLED", "ABSENT_CONFIRMED"} for x in previous)

def run(inp,out,summary,cutoff,max_age_days=45,refresh_historical=False):
    files=sorted(inp.glob("*.csv"))
    selected=[];skipped=[]
    for path in files:
        m=PAT.fullmatch(path.name)
        if not m:
            skipped.append(path.name+": invalid filename");continue
        d=datetime.date.fromisoformat(m.group(1))
        if d<START or d>cutoff:
            skipped.append(path.name+": out of date");continue
        result=out/(str(d)+("-canonical" if m.group(2) else "")+"-picks.csv")
        # Archive older pre-17 Oct observations only once on first backfill; avoid
        # re-fetching settled historical games at every daily scheduled run.
        # A manual --refresh-historical can recheck late NHL corrections.
        retry = result.exists() and needs_retry(path, result)
        if d<=HISTORICAL_END and result.exists() and not refresh_historical and not retry:
            skipped.append(path.name+": historical result already archived");continue
        if result.exists() and (cutoff-d).days>max_age_days and not retry and not (refresh_historical and d<=HISTORICAL_END):
            skipped.append(path.name+": frozen older audit");continue
        selected.append((d,path,m.group(2) or ""))
    if not selected and not list(out.glob("????-??-??*-picks.csv")):
        print("No source snapshots/results yet: no claims, no empty artifact");return None
    for d,path,source in selected:
        collect(str(d),path,out,source)
    result=build(out,summary,cutoff)
    print(f"DAILY_AUDIT: processed={len(selected)} archived dates={len(result['archive_dates'])}")
    return result
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input-dir",type=pathlib.Path,default=pathlib.Path("docs/postgame/input"))
    p.add_argument("--results-dir",type=pathlib.Path,default=pathlib.Path("docs/postgame/results"))
    p.add_argument("--longitudinal-dir",type=pathlib.Path,default=pathlib.Path("docs/postgame/longitudinal"))
    p.add_argument("--as-of",type=datetime.date.fromisoformat,default=datetime.datetime.now(datetime.timezone.utc).date()-datetime.timedelta(days=1))
    p.add_argument("--refresh-historical",action="store_true",help="Explicit manual replay of early October; immutable prior evidence stays in revisions/")
    a=p.parse_args();run(a.input_dir,a.results_dir,a.longitudinal_dir,a.as_of,refresh_historical=a.refresh_historical)
if __name__=="__main__":main()
