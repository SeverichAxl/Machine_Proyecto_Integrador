"""Análisis de errores del mejor modelo manual (ya elegido en validación) sobre test, por segmentos."""
import json
import joblib, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from .common import load_config, load_splits, load_movies, path

def main():
    cfg = load_config(); train, _, test = load_splits(cfg); movies = load_movies(cfg).set_index("movieId")
    models, res, fig = path(cfg, "models"), path(cfg, "results"), path(cfg, "figures")
    name = json.loads((res / "best_config.json").read_text())["best_manual"]
    d = test.copy(); d["pred"] = joblib.load(models / f"{name}_best.joblib").predict(test); d["err"] = d.pred - d.rating; d["abs"] = d.err.abs(); d["sq"] = d.err ** 2
    uc, mc = train.userId.value_counts(), train.movieId.value_counts()
    d["user_activity"] = pd.qcut(d.userId.map(uc).fillna(0), 4, duplicates="drop").astype(str)
    d["movie_popularity"] = pd.qcut(d.movieId.map(mc).fillna(0), 4, duplicates="drop").astype(str)
    yr = movies.title.str.extract(r"\((\d{4})\)\s*$")[0].astype(float)
    decade = (d.movieId.map(yr) // 10 * 10).astype("Int64")
    d["decade"] = decade.astype(str).where(decade.notna(), "unknown")
    out = {}
    def seg(col, frame):
        g = frame.groupby(col).agg(n=("err", "size"), bias=("err", "mean"), mae=("abs", "mean"), mse=("sq", "mean")); g["rmse"] = np.sqrt(g.pop("mse")); return g.round(4)
    for col in ("rating", "user_activity", "movie_popularity", "decade"):
        out[col] = seg(col, d); out[col].to_csv(res / f"errors_by_{col}.csv")
    g = d.assign(genre=d.movieId.map(movies.genres).str.split("|")).explode("genre"); out["genre"] = seg("genre", g); out["genre"].to_csv(res / "errors_by_genre.csv")
    d["cold_movie"] = ~d.movieId.isin(mc.index); out["cold_movie"] = seg("cold_movie", d); out["cold_movie"].to_csv(res / "errors_cold_movie.csv")
    cluster_file = res / "cluster_assignments.csv"
    if cluster_file.exists():
        ca = pd.read_csv(cluster_file)[["movieId", "cluster"]]
        d = d.merge(ca, on="movieId", how="left")
        d["cluster"] = d["cluster"].fillna(-1).astype(int).astype(str)
        out["cluster"] = seg("cluster", d); out["cluster"].to_csv(res / "errors_by_cluster.csv")
        _, axc = plt.subplots(figsize=(8, 3.6))
        out["cluster"]["rmse"].plot.bar(ax=axc, color="#4c78a8"); axc.set_title("RMSE por cluster de películas")
        plt.tight_layout(); plt.savefig(fig / "error_by_cluster.png", dpi=130); plt.close()
    _, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    out["rating"]["bias"].plot.bar(ax=ax[0], color="#0f9f8f"); ax[0].set_title(f"Sesgo (pred - real) por rating real · {name}")
    out["movie_popularity"]["rmse"].plot.bar(ax=ax[1], color="#f5a00f"); ax[1].set_title("RMSE por cuartil de popularidad")
    plt.tight_layout(); plt.savefig(fig / "error_segments.png", dpi=130); plt.close()
    for k, v in out.items(): print(f"\n== {k} ==\n{v.to_string()}")

    # Comparativa por segmento Parte I vs mejor modelo Parte II (si existe)
    p2_cfg_path = res / "part2_best_config.json"
    if p2_cfg_path.exists():
        p2_name = json.loads(p2_cfg_path.read_text(encoding="utf-8")).get("best_part2")
        p2_file = models / f"{p2_name}_best.joblib" if p2_name else None
        if p2_file and p2_file.exists():
            d2 = d.copy()
            d2["pred"] = joblib.load(p2_file).predict(test)
            d2["err"] = d2.pred - d2.rating; d2["abs"] = d2.err.abs(); d2["sq"] = d2.err ** 2
            comp_rows = []
            for seg_name in ("user_activity", "movie_popularity", "cold_movie"):
                s1 = seg(seg_name, d)[["n", "rmse", "mae"]].rename(columns={"rmse": f"rmse_{name}", "mae": f"mae_{name}"})
                s2 = seg(seg_name, d2)[["rmse", "mae"]].rename(columns={"rmse": f"rmse_{p2_name}", "mae": f"mae_{p2_name}"})
                joined = s1.join(s2)
                joined["delta_rmse"] = (joined[f"rmse_{p2_name}"] - joined[f"rmse_{name}"]).round(4)
                joined.insert(0, "segment_type", seg_name)
                joined.insert(1, "segment", joined.index.astype(str))
                comp_rows.append(joined.reset_index(drop=True))
            comp_df = pd.concat(comp_rows, ignore_index=True)
            comp_df.to_csv(res / "error_comparison_part1_vs_part2.csv", index=False)
            pop_sub = comp_df[comp_df.segment_type == "movie_popularity"]
            if not pop_sub.empty:
                _, axp = plt.subplots(figsize=(8, 3.8))
                x = np.arange(len(pop_sub))
                axp.bar(x - 0.18, pop_sub[f"rmse_{name}"], width=0.35, label=f"Parte I ({name})", color="#4c78a8")
                axp.bar(x + 0.18, pop_sub[f"rmse_{p2_name}"], width=0.35, label=f"Parte II ({p2_name})", color="#0f9f8f")
                axp.set_xticks(x); axp.set_xticklabels(pop_sub["segment"], rotation=15, ha="right")
                axp.set_ylabel("RMSE"); axp.set_title("Comparativa RMSE por popularidad · Parte I vs Parte II")
                axp.legend(); plt.tight_layout()
                plt.savefig(fig / "error_comparison_part1_vs_part2.png", dpi=130); plt.close()
            print(f"\n== Comparativa Parte I ({name}) vs Parte II ({p2_name}) ==\n{comp_df.to_string(index=False)}")

if __name__ == "__main__":
    main()
