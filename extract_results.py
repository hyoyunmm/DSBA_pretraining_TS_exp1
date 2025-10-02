#!/usr/bin/env python3
# results.py — collect ONLY VanillaLSTM_*_L<seq>_P* and write CSVs (test + val_best [+ latest])

# 실행:
# python extract_results.py --root saved_model --model VanillaTransformer --seq 336 --out summaries


import os, re, json, csv, argparse
from glob import glob

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root",  default="saved_model")
    ap.add_argument("--model", default="VanillaLSTM")
    ap.add_argument("--seq",   type=int, default=336)  # L=336만 수집
    ap.add_argument("--out",   default="summaries")    # 출력 디렉터리
    ap.add_argument("--include-latest", action="store_true")
    return ap.parse_args()

def read_json(p):
    try:
        with open(p, "r") as f:
            return json.load(f)
    except Exception:
        return None

def find_test_json(exp_dir, model, dataset):
    # A) saved_model/<model>/<exp>/<dataset>/version*/<model>_<dataset>_test_results.json
    cand = glob(os.path.join(exp_dir, dataset, "version*", f"{model}_{dataset}_test_results.json"))
    if cand:
        version = os.path.basename(os.path.dirname(cand[0]))
        return cand[0], version
    # B) saved_model/<model>/<exp>/<model>_<dataset>_test_results.json
    p = os.path.join(exp_dir, f"{model}_{dataset}_test_results.json")
    if os.path.isfile(p):
        return p, "noversion"
    return None, None

def find_aux_json(exp_dir, dataset, fname):
    """
    forecasting_best_results.json / forecasting_latest_results.json 위치 찾기
    A) <exp>/<dataset>/version*/fname
    B) <exp>/fname
    C) (드물게) <exp>/<dataset>/fname
    """
    # A) dataset/version* 경로
    cand = glob(os.path.join(exp_dir, dataset, "version*", fname))
    if cand:
        version = os.path.basename(os.path.dirname(cand[0]))
        return cand[0], version
    # C) dataset 바로 아래
    p = os.path.join(exp_dir, dataset, fname)
    if os.path.isfile(p):
        return p, "noversion"
    # B) exp 바로 아래
    p = os.path.join(exp_dir, fname)
    if os.path.isfile(p):
        return p, "noversion"
    return None, None

def main():
    args = parse_args()
    base = os.path.join(args.root, args.model)

    # exp 폴더: VanillaLSTM_*_L{seq}_P* 만 (forecasting_* 자동 제외)
    exp_dirs = [d for d in glob(os.path.join(base, f"{args.model}_*_L{args.seq}_P*"))
                if os.path.isdir(d)]

    rows_test, rows_val, rows_latest = [], [], []
    pat = re.compile(rf"^{re.escape(args.model)}_(?P<ds>[A-Za-z0-9]+)_L{args.seq}_P(?P<P>\d+)(?:_S(?P<seed>\d+))?$")

    for exp_dir in sorted(exp_dirs):
        exp_name = os.path.basename(exp_dir)
        m = pat.match(exp_name)
        if not m:
            continue
        dataset = m.group("ds")
        pred_len = int(m.group("P"))
        seed = int(m.group("seed")) if m.group("seed") else None

        # TEST
        test_path, version = find_test_json(exp_dir, args.model, dataset)
        if test_path:
            met = read_json(test_path) or {}
            row = {
                "model": args.model, "dataset": dataset, "exp_name": exp_name,
                "version": version, "seq_len": args.seq, "pred_len": pred_len,
                "path": os.path.dirname(test_path), "source": os.path.basename(test_path)
            }
            for k, v in met.items():
                if isinstance(v, (int, float)):
                    row[k] = v
            rows_test.append(row)

        # VAL (best)
        best_path, vbest = find_aux_json(exp_dir, dataset, "forecasting_best_results.json")
        if best_path:
            met = read_json(best_path) or {}
            row = {
                "model": args.model, "dataset": dataset, "exp_name": exp_name,
                "version": vbest or version or "noversion",
                "seq_len": args.seq, "pred_len": pred_len,
                "path": os.path.dirname(best_path), "source": "forecasting_best_results.json"
            }
            for k, v in met.items():
                if isinstance(v, (int, float)):
                    row[k] = v
            rows_val.append(row)

        # LATEST (optional)
        if args.include_latest:
            latest_path, vlat = find_aux_json(exp_dir, dataset, "forecasting_latest_results.json")
            if latest_path:
                met = read_json(latest_path) or {}
                row = {
                    "model": args.model, "dataset": dataset, "exp_name": exp_name,
                    "version": vlat or version or "noversion",
                    "seq_len": args.seq, "pred_len": pred_len,
                    "path": os.path.dirname(latest_path), "source": "forecasting_latest_results.json"
                }
                for k, v in met.items():
                    if isinstance(v, (int, float)):
                        row[k] = v
                rows_latest.append(row)

    # 출력 디렉터리
    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)

    def write_csv(name, rows):
        if not rows: return
        keys = ["model","dataset","exp_name","version","seq_len","pred_len","path","source"]
        metric_keys = sorted({k for r in rows for k in r.keys() if k not in keys})
        header = keys + metric_keys
        out_path = os.path.join(out_dir, name)
        with open(out_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=header)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in header})
        print(f"[OK] wrote {len(rows)} rows -> {out_path}")

    write_csv(f"{args.model}_L{args.seq}_test.csv", rows_test)
    write_csv(f"{args.model}_L{args.seq}_valbest.csv", rows_val)
    if args.include_latest:
        write_csv(f"{args.model}_L{args.seq}_latest.csv", rows_latest)

if __name__ == "__main__":
    main()
