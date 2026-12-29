# Section 7 : position of the 6 hand-made cut sets (QCUT13 and QCUT13b) with respect to the sweep of k.
# Run from QCUT16 with "%run -i QCUT16_sweep_hand.py", after the sweep cell (needs `sweep`, `lev_pts`, `base`).
HAND_SWEEP_DIRS = {"QCUT13": ("data_QCUT13", "s"), "QCUT13b": ("data_QCUT13b", "D")}     # origin : (folder, marker)
HAND_SWEEP_FILES = {"loose": ("cuts_loose_finaldecision.json", "tab:green"),             # level : (file, color)
                    "standard": ("cuts_finaldecision.json", "tab:orange"),
                    "tight": ("cuts_tight_finaldecision.json", "tab:red")}

hand_rows = []
for origin, (folder, marker) in HAND_SWEEP_DIRS.items():
    for level, (fname, color) in HAND_SWEEP_FILES.items():
        path = os.path.join(folder, fname)
        if not os.path.exists(path):
            print("missing file :", path)
            continue
        mk = pass_mask(ev.df, ParameterCutTools.load_cuts_json(path), FILTER_COL)
        r = ev.metrics(mk, "B").query("filter == 'all'").iloc[0]     # protocol B, as the stars
        hand_rows.append(dict(origin=origin, level=level, marker=marker, color=color,
                              frac_spec=r["frac_spec"], frac_trip=r["frac_trip"],
                              ratio_repdiff_ram=r["repdiff_ram_sigma_mad"] / base["repdiff_ram"],
                              ratio_repdiff_rum=r["repdiff_rum_sigma_mad"] / base["repdiff_rum"]))
hand_pts = pd.DataFrame(hand_rows)

fig, ax = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
for a, col, ttl in zip(ax, ("ratio_repdiff_ram", "ratio_repdiff_rum"), ("spectrogram (ram)", "spectrum (rum)")):
    for proto, ls in (("B", "-"), ("A", "--")):
        s = sweep[sweep["protocol"] == proto]
        a.plot(s["frac_spec"], s[col], ls, color="grey", marker="o", ms=3, label=f"auto sweep, protocol {proto}")
    for name, (fs, rr, ru) in lev_pts.items():
        a.plot(fs, rr if col.endswith("ram") else ru, "*", ms=16, color=LEVEL_COLORS[name], label=f"auto-{name}")
    for _, h in hand_pts.iterrows():
        a.plot(h["frac_spec"], h[col], h["marker"], ms=9, color=h["color"], mec="k",
               label=f"hand-{h['level']} ({h['origin']})")
    a.axhline(1, color="k", lw=0.8)
    a.grid()
    a.set_xlabel("fraction of spectra kept")
    a.set_ylabel("sigma(with cuts) / sigma(no cut)")
    a.set_title(f"repeatdiff {ttl}")
fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=4, fontsize=8)
fig.suptitle(f"{tag} - {TARGETTYPE} - {DT_TXT} - automatic and hand-made cuts")
plt.savefig(f"{pathfigs}/{prefix}_sweep_k_hand{figtype}")
plt.show()

hand_pts.drop(columns=["marker", "color"]).to_csv(f"{pathdata}/{prefix}_{TARGETTYPE}_sweep_k_hand.csv", index=False)
display(hand_pts.drop(columns=["marker", "color"]))
