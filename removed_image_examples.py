# %% [markdown]
# # Examples of the images Step 1 removed (and why)
# Makes removed_image_examples.png: real pictures for every cleaning rule in Step 1,
# with the measurement that triggered the rule. Reads data/image_inventory.csv only.
#   python removed_image_examples.py

# %%
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd
from PIL import Image

import config

OUT_PNG = os.path.join(config.PROJECT_DIR, "removed_image_examples.png")

inv = pd.read_csv(os.path.join(config.DATA_DIR, "image_inventory.csv"), dtype={"camera_id": str},
                  parse_dates=["timestamp"])
inv = inv.sort_values(["camera_id", "timestamp"]).reset_index(drop=True)


def image_file(row):
    if os.path.exists(row["file_path"]):
        return row["file_path"]
    return os.path.join(config.DATASET_DIR, row["camera_id"], row["file_name"])


def label(row):
    return f"cam {row['camera_id']} · {row['timestamp']:%a %d %b %H:%M}"


def previous_of(row):
    same = inv[(inv["camera_id"] == row["camera_id"]) & (inv["timestamp"] < row["timestamp"])]
    return same.iloc[-1] if len(same) else None


# ---- pick examples -------------------------------------------------------------
rows = []

# 1. Blank: contrast (pixel standard deviation) below 8
blank = inv[inv["is_blank"]].drop_duplicates("camera_id").head(4)
rows.append(("1. BLANK - removed\ncontrast < 8 (one flat colour)",
             [(r, f"{label(r)}\ncontrast {r['contrast']:.1f}, brightness {r['brightness']:.0f}") for _, r in blank.iterrows()]))

# 2. Placeholder: exactly the same pixels in 3+ different cameras ("camera offline" graphic)
ph = inv[inv["is_placeholder"]]
top_md5 = ph["pixel_md5"].value_counts().index[0]
same_graphic = ph[ph["pixel_md5"] == top_md5].drop_duplicates("camera_id").head(4)
n_cams = ph.loc[ph["pixel_md5"] == top_md5, "camera_id"].nunique()
rows.append((f"2. PLACEHOLDER - removed\nexact same pixels in {n_cams}\ncameras ({len(ph):,} pictures)",
             [(r, f"{label(r)}\npixels MD5 {r['pixel_md5'][:12]}...") for _, r in same_graphic.iterrows()]))

# 2b. Restored by the fix: the first version of rule 2 matched a 9x8 hash instead of exact pixels,
#     which removed real road pictures. Shown from the backup made before the fix.
BACKUP_INVENTORY = os.path.join(config.DATA_DIR, "_backup_before_placeholder_fix", "image_inventory.csv")
if os.path.exists(BACKUP_INVENTORY):
    old = pd.read_csv(BACKUP_INVENTORY, usecols=["file_name", "is_usable", "dhash"])
    restored_names = set(old.loc[~old["is_usable"], "file_name"]) & set(inv.loc[inv["is_usable"], "file_name"])
    restored = inv[inv["file_name"].isin(restored_names)].drop_duplicates("camera_id").head(4)
    rows.append((f"2b. RESTORED by the fix\n{len(restored_names):,} real road pictures the\nold 9x8-hash rule removed\n"
                 f"(same hash in 3+ cameras)",
                 [(r, f"{label(r)}\nhash {r['dhash']} - now kept") for _, r in restored.iterrows()]))

# 3. Frozen: exactly the same pixels as the previous picture of the same camera
frozen = inv[inv["is_frozen"] & ~inv["is_blank"] & ~inv["is_placeholder"]]
pairs = []
for camera_id in frozen["camera_id"].value_counts().index[:2]:
    r = frozen[frozen["camera_id"] == camera_id].iloc[0]
    p = previous_of(r)
    pairs.append((p, f"{label(p)}\nkept (previous picture)"))
    pairs.append((r, f"{label(r)}\nREMOVED: pixels identical (MD5)"))
rows.append(("3. FROZEN FEED - removed\nidentical to the previous\npicture (the camera's own\nclock stopped too)", pairs))

# 4. Looks the same but NOT identical: kept (the reason the frozen rule needs an exact match)
similar = inv[(inv["hash_distance_to_previous"] == 0) & ~inv["is_frozen"] & inv["is_usable"]
              & (inv["contrast"] > 20)]
pairs = []
for camera_id in similar["camera_id"].value_counts().index[:2]:
    r = similar[similar["camera_id"] == camera_id].iloc[0]
    p = previous_of(r)
    pairs.append((p, f"{label(p)}\nkept"))
    pairs.append((r, f"{label(r)}\nKEPT: looks the same, pixels differ"))
rows.append(("4. NOT removed\nsame-looking hash, but a live camera", pairs))

# 5. Dark: kept, only flagged
dark = inv[inv["is_dark"] & inv["is_usable"]].sort_values("brightness").drop_duplicates("camera_id")
dark = pd.concat([dark.head(2), dark.tail(2)])
rows.append(("5. DARK - kept, flagged\nbrightness < 60",
             [(r, f"{label(r)}\nbrightness {r['brightness']:.0f}") for _, r in dark.iterrows()]))

# ---- draw ----------------------------------------------------------------------
n_rows, n_cols = len(rows), 4
figure, axes = plt.subplots(n_rows, n_cols + 1, figsize=(19, 3.3 * n_rows),
                            gridspec_kw={"width_ratios": [1.15] + [1] * n_cols})
for row_number, (title, cells) in enumerate(rows):
    title_axis = axes[row_number, 0]
    title_axis.axis("off")
    title_axis.text(0.0, 0.5, title, fontsize=13, fontweight="bold", va="center", ha="left")
    for column in range(n_cols):
        axis = axes[row_number, column + 1]
        axis.axis("off")
        if column < len(cells):
            record, caption = cells[column]
            axis.imshow(Image.open(image_file(record)).convert("RGB"))
            axis.set_title(caption, fontsize=9)
            edge = "#d62728" if (not record["is_usable"]) else "#2ca02c"
            # A frame drawn on top, so white pictures are visible and removed/kept is obvious
            axis.add_patch(Rectangle((0, 0), 1, 1, transform=axis.transAxes, fill=False,
                                     edgecolor=edge, linewidth=5, clip_on=False))
removed = int((~inv["is_usable"]).sum())
figure.suptitle(f"Step 1 cleaning: {removed:,} of {len(inv):,} pictures removed "
                f"({removed / len(inv):.1%}); red frame = removed, green = kept", fontsize=15, fontweight="bold")
figure.tight_layout()
figure.savefig(OUT_PNG, dpi=110)
print("Saved", OUT_PNG)
